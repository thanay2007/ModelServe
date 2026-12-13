import asyncio
import json
import logging
import os
from collections import Counter, deque
from time import perf_counter, time

import numpy as np
import psutil
from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from prometheus_client import Counter as Metric
from prometheus_client import Gauge, Histogram

from ml.profiling import hardware
from engine.runtime import DEVICE

requests = Metric("inference_requests", "Inference outcomes", ["status"])
latency = Histogram(
    "inference_seconds",
    "Successful request latency",
    buckets=[0.001, 0.002, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 5],
)
depth = Gauge("inference_queue", "Pending requests")
busy = Gauge("inference_workers_busy", "Workers in use")
provider = TracerProvider()
if os.getenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT"):
    provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
trace.set_tracer_provider(provider)
log = logging.getLogger("uvicorn.error")


def record(meta):
    requests.labels(meta["status"]).inc()
    if meta["status"] == "success":
        latency.observe(meta["latency_ms"] / 1000)
    else:
        log.warning(json.dumps({k: meta[k] for k in ("request_id", "model_id", "status", "latency_ms")}))


def gpu():
    try:
        import pynvml as nv

        nv.nvmlInit()
        dev = nv.nvmlDeviceGetHandleByIndex(DEVICE)
        mem = nv.nvmlDeviceGetMemoryInfo(dev)
        return dict(
            name=nv.nvmlDeviceGetName(dev),
            used=mem.used,
            total=mem.total,
            util=nv.nvmlDeviceGetUtilizationRates(dev).gpu,
        )
    except Exception:
        return None


class Monitor:
    def __init__(self, e):
        self.e = e
        self.history: deque = deque(maxlen=900)
        self.host = hardware()
        self.latest = {}
        self.previous: Counter = Counter()
        self.then = time()

    def queues(self):
        groups: dict[str, list] = {}
        for r in self.e.pending:
            groups.setdefault(f"{r.model['id']} v{r.model['version']}", []).append(r)
        now = perf_counter()
        return [
            dict(
                model=k,
                depth=len(g),
                oldest_ms=(now - min(r.queued for r in g)) * 1000,
                deadline_ms=(min(r.deadline for r in g) - now) * 1000,
            )
            for k, g in groups.items()
        ]

    def workers(self):
        return [
            dict(
                id=f"worker-{i + 1}",
                active=self.e.active.get(f"worker-{i + 1}"),
                ready=bool(self.e.tasks and not self.e.tasks[0].done()),
                provider=self.e.active.get(f"worker-{i + 1}", {}).get(
                    "provider", "CPU" if self.e.config.placement == "cpu" else self.host["provider"]
                ),
            )
            for i in range(self.e.config.workers)
        ]

    def sample(self):
        e = self.e
        now = time()
        duration = max(now - self.then, 0.001)
        current = e.totals.copy()
        diff = current - self.previous
        delays = [r["latency_ms"] for r in e.events if r["status"] == "success" and r["at"] >= self.then]
        p50, p95, p99 = np.percentile(delays, [50, 95, 99]) if delays else (None, None, None)
        mem = psutil.virtual_memory()
        e.available = mem.available
        e.cpu = psutil.cpu_percent()
        device = gpu()
        e.gpu_free = device["total"] - device["used"] if device else None
        point = dict(
            at=now,
            rps=diff["success"] / duration,
            goodput=diff["good"] / duration,
            p50=p50,
            p95=p95,
            p99=p99,
            cpu=e.cpu,
            memory=mem.percent,
            rss=psutil.Process().memory_info().rss,
            queue=len(e.pending),
            busy=len(e.active),
            rejected=diff["rejected"],
        )
        self.history.append(point)
        depth.set(point["queue"])
        busy.set(point["busy"])
        self.then = now
        self.previous = current
        self.latest = dict(
            **point,
            totals=dict(current),
            gpu=device,
            prediction_mae_ms=np.mean([abs(d["predicted_ms"] - d["execution_ms"]) for d in e.decisions])
            if e.decisions
            else None,
            estimate_sources=dict(Counter(d["source"] for d in e.decisions)),
            workers=self.workers(),
            queues=self.queues(),
            config=e.config.model_dump(),
            loaded=list(e.sessions.entries),
            evictions=e.sessions.evictions,
            batches=dict(Counter(r["batch_size"] for r in e.decisions)),
            hardware=self.host,
        )

    async def loop(self):
        while True:
            await asyncio.sleep(1)
            self.sample()
