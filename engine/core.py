"""Bounded, event-loop-owned queue. No web or database dependencies."""

import asyncio
import hashlib
import os
from collections import Counter, OrderedDict, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from time import perf_counter as clock
from time import time
from uuid import uuid4

import numpy as np
import psutil
from opentelemetry import trace

from engine.inputs import decode, prepare, stack
from engine.runtime import MIB, THREADS, Sessions, session_key
from engine.schedule import Config, ordered, select


class Failure(Exception):
    def __init__(self, status, message):
        self.status = status
        super().__init__(message)


@dataclass(eq=False)
class Request:
    uid: str
    tenant: str
    model: dict
    values: np.ndarray
    priority: int
    arrived: float
    deadline: float
    queued: float
    future: asyncio.Future
    preference: str

    @property
    def group(self):
        return (
            self.model["id"],
            self.model["version"],
            self.model["checksum"],
            (len(self.values) + 15) // 16 if self.model.get("tokenizer") else self.values.shape,
            self.values.dtype,
        )


def cache_key(tenant, m, values):
    return hashlib.sha256(
        str((tenant, m["id"], m["version"], m["checksum"], values.shape)).encode() + values.tobytes()
    ).digest()


class Engine:
    def __init__(self, cfg=None, predictor=None, observe=None):
        self.config = cfg or Config()
        self.sessions = Sessions()
        self.predictor = predictor
        self.observe = observe
        self.pending: list[Request] = []
        self.active: dict[str, dict] = {}
        self.wake = asyncio.Event()
        self.closed = False
        self.tasks: list[asyncio.Task] = []
        self.pool = ThreadPoolExecutor(max_workers=8, thread_name_prefix="inference")
        self.last = ""
        self.streak = 0
        self.events: deque = deque(maxlen=int(os.getenv("TRACE_LIMIT", "2000")))
        self.decisions: deque = deque(maxlen=300)
        self.totals: Counter = Counter()
        self.recent: dict[tuple, float] = {}
        self.cache: OrderedDict = OrderedDict()
        self.cpu = 0.0
        self.available = psutil.virtual_memory().available
        self.tracer = trace.get_tracer("modelserve")

    def start(self):
        self.configure(self.config)

    def configure(self, cfg):
        if cfg.workers * THREADS > max(2, os.cpu_count() or 1):
            raise Failure(422, "Worker count would oversubscribe CPU threads")
        self.config = cfg
        while len(self.tasks) < cfg.workers:
            self.tasks.append(asyncio.create_task(self.worker(len(self.tasks))))
        self.wake.set()

    async def close(self):
        self.closed = True
        self.wake.set()
        await asyncio.gather(*self.tasks)
        self.pool.shutdown()
        self.sessions.close()

    def estimate(self, m, n, ml=True):
        key = (m["checksum"], n)
        if self.predictor and not m.get("tokenizer") and m.get("trusted"):
            cost = self.predictor.estimate(m, n, ml)
            if cost:
                return max(cost[0], self.recent.get(key, 0)), cost[1]
        if key in self.recent:
            return self.recent[key] * 1.3, "rolling mean × 1.3"
        return max(0.1, m["warm_ms"] * 0.6), "warm-up fallback"

    async def submit(
        self,
        m,
        value,
        tenant="local",
        budget_ms=None,
        priority=0,
        cache=False,
        preference="explicit",
        arrival=None,
    ):
        start = arrival or clock()
        deadline = start + (budget_ms or self.config.budget_ms) / 1000
        meta = dict(
            request_id=uuid4().hex,
            tenant=tenant,
            model_id=m["id"],
            version=m["version"],
            variant=m["architecture"] + " " + m["precision"],
            provider=m["provider"],
            preference=preference,
            policy=self.config.policy,
            cached=False,
        )
        self.totals["incoming"] += 1
        item = None
        status = "failed"
        try:
            if self.closed or len(self.pending) >= self.config.capacity:
                raise Failure(503, "Queue full or closing. Retry later.")
            if sum(r.tenant == tenant for r in self.pending) >= self.config.quota:
                raise Failure(429, "Tenant queue limit reached")
            try:
                with self.tracer.start_as_current_span("preprocess"):
                    values = (
                        await asyncio.to_thread(prepare, m, value)
                        if m["task"] == "image" and isinstance(value, str)
                        else prepare(m, value)
                    )
            except Exception as exc:
                raise Failure(422, "Invalid input. " + str(exc)[:140]) from exc
            queued = clock()
            meta.update(preprocess_ms=(queued - start) * 1000)
            key = cache_key(tenant, m, values) if cache else None
            if cache and key in self.cache and self.cache[key][0] > queued:
                self.totals["hits"] += 1
                meta.update(
                    cached=True,
                    batch_size=0,
                    worker="cache",
                    queue_ms=0,
                    execution_ms=0,
                    postprocess_ms=0,
                )
                prediction = self.cache[key][1]
            else:
                if cache:
                    self.totals["misses"] += 1
                if (
                    self.closed
                    or len(self.pending) >= self.config.capacity
                    or sum(r.tenant == tenant for r in self.pending) >= self.config.quota
                ):
                    raise Failure(503, "Queue capacity exhausted")
                item = Request(
                    meta["request_id"],
                    tenant,
                    m,
                    values,
                    priority,
                    start,
                    deadline,
                    queued,
                    asyncio.get_running_loop().create_future(),
                    preference,
                )
                self.pending.append(item)
                self.totals["accepted"] += 1
                self.totals["peak_queue"] = max(len(self.pending), self.totals["peak_queue"])
                self.wake.set()
                with self.tracer.start_as_current_span("queued_and_executed"):
                    row, timing = await asyncio.wait_for(item.future, max(0, deadline - clock()) + 0.05)
                meta.update(timing)
                then = clock()
                with self.tracer.start_as_current_span("postprocess"):
                    prediction = decode(m, row)
                meta.update(postprocess_ms=(clock() - then) * 1000)
                if cache:
                    self.cache[key] = (clock() + 30, prediction)
                    if len(self.cache) > 128:
                        self.cache.popitem(last=False)
            status = "success"
        except asyncio.CancelledError:
            status = "cancelled"
            raise
        except TimeoutError as exc:
            status = "timeout"
            raise Failure(504, "Response timeout") from exc
        except Failure as exc:
            status = "timeout" if exc.status == 504 else "rejected" if exc.status != 500 else "failed"
            raise
        finally:
            if item and item in self.pending:
                self.pending.remove(item)
                self.wake.set()
            end = clock()
            meta.update(
                latency_ms=(end - start) * 1000,
                status=status,
                at=time(),
                on_time=end <= deadline,
                budget_ms=(deadline - start) * 1000,
            )
            self.totals[status] += 1
            if status == "success" and meta["on_time"]:
                self.totals["good"] += 1
            self.events.appendleft(meta)
            if self.observe:
                self.observe(meta)
        return {"prediction": prediction, **{k: v for k, v in meta.items() if k != "tenant"}}

    def pick(self):
        now = clock()
        for r in list(self.pending):
            if r.future.done() or r.deadline <= now:
                self.pending.remove(r)
                if not r.future.done():
                    r.future.set_exception(Failure(504, "Queue deadline expired"))
        cfg = self.config
        sequence = ordered(self.pending, now, cfg.policy, self.last, self.streak)
        if not sequence:
            return None, None
        groups: dict[tuple, list] = {}
        for r in sequence:
            groups.setdefault(r.group, []).append(r)
        waits = []
        for group in groups.values():
            head = group[0]
            m = head.model
            loaded = session_key(m) in self.sessions.entries
            try:
                decision, wait = select(
                    group,
                    cfg,
                    now,
                    self.available,
                    0 if loaded else m["load_ms"] + m["warm_ms"],
                    self.estimate,
                    self.cpu > 90,
                )
            except MemoryError as exc:
                self.pending.remove(head)
                head.future.set_exception(Failure(503, str(exc)))
                return None, 0
            if wait > 0:
                waits.append(wait)
                continue
            batch = group[: decision["batch_size"]]
            for r in batch:
                self.pending.remove(r)
            self.streak = self.streak + 1 if self.last == head.tenant else 1
            self.last = head.tenant
            dispatch = clock()
            decision.update(
                model_id=m["id"],
                version=m["version"],
                policy=cfg.policy,
                scheduling_ms=1000 * (dispatch - now),
                dispatch=dispatch,
                variant=m["architecture"] + " " + m["precision"],
                preference=head.preference,
                provider=m["provider"],
                cold=not loaded,
            )
            return (batch, decision), 0
        return None, min(waits)

    def run(self, batch):
        m = batch[0].model
        start = clock()
        with self.sessions.acquire(m, self.config.memory_mb * MIB) as session:
            feed = {m["input"]: stack([r.values for r in batch])}
            ready = clock()
            result = session.run(None, feed)[0]
            end = clock()
            if result.shape != (len(batch), m["outputs"]) or not np.isfinite(result).all():
                raise ValueError("Invalid output")
            return result, 1000 * (end - ready), 1000 * (ready - start)

    async def worker(self, index):
        worker = f"worker-{index + 1}"
        while True:
            if self.closed and not self.pending:
                return
            self.wake.clear()
            picked, wait = self.pick() if index < self.config.workers else (None, None)
            if picked is None:
                if wait == 0:
                    continue
                try:
                    await asyncio.wait_for(self.wake.wait(), wait)
                except TimeoutError:
                    pass
                continue
            batch, d = picked
            d["worker"] = worker
            self.active[worker] = d
            try:
                with self.tracer.start_as_current_span(
                    "batch.execute", attributes={"batch.size": len(batch)}
                ):
                    result, cost, setup = await asyncio.get_running_loop().run_in_executor(
                        self.pool, self.run, batch
                    )
                key = (batch[0].model["checksum"], len(batch))
                self.recent[key] = 0.8 * self.recent.get(key, cost) + 0.2 * cost
                d.update(execution_ms=cost, setup_ms=setup, at=time())
                self.decisions.appendleft(d)
                self.totals["batches"] += 1
                for r, row in zip(batch, result, strict=True):
                    if not r.future.done():
                        r.future.set_result(
                            (
                                row,
                                dict(
                                    worker=worker,
                                    batch_size=len(batch),
                                    policy=d["policy"],
                                    execution_ms=cost,
                                    setup_ms=setup,
                                    queue_ms=(d["dispatch"] - r.queued) * 1000,
                                    scheduling_ms=d["scheduling_ms"],
                                    predicted_ms=d["predicted_ms"],
                                ),
                            )
                        )
            except Exception as exc:
                for r in batch:
                    if not r.future.done():
                        r.future.set_exception(
                            Failure(
                                503 if isinstance(exc, MemoryError) else 500, "Runtime execution failed"
                            )
                        )
            finally:
                self.active.pop(worker)
                self.wake.set()
