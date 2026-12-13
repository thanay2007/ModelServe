"""Open-loop trace replay. Generator overload is recorded separately."""

import asyncio
from functools import lru_cache
import random
from collections import Counter
from time import perf_counter
from typing import Literal

import numpy as np
import psutil
from pydantic import BaseModel, Field

from engine.core import Engine, Failure
from engine.schedule import Policy


class Scenario(BaseModel):
    model: str = "digit-cnn"
    policies: list[Policy] = Field(
        default=["fifo", "static", "adaptive", "ml"], min_length=1, max_length=5
    )
    rate: int = Field(100, ge=1, le=1000)
    duration: int = Field(3, ge=1, le=30)
    repetitions: int = Field(1, ge=1, le=5)
    budget_ms: int = Field(100, ge=1, le=5000)
    pattern: Literal[
        "steady", "bursts", "poisson", "variable", "mixed deadlines", "mixed models", "cold"
    ] = "bursts"
    concurrency: int = Field(128, ge=1, le=512)
    seed: int = 42
    trace: list[float] | None = Field(None, max_length=10000)
    dataset: Literal["sample", "digits", "text lengths"] = "sample"
    preference: Literal["explicit", "fastest", "quality", "auto"] = "explicit"
    minimum_quality: float | None = Field(None, ge=0, le=1)


@lru_cache(maxsize=1)
def held_out_digits():
    from sklearn.datasets import load_digits
    from sklearn.model_selection import train_test_split

    data = load_digits()
    _, x, _, y = train_test_split(
        data.images[:, None] / 16, data.target, test_size=0.2, random_state=42, stratify=data.target
    )
    return x, y


def arrivals(cfg, rep):
    if cfg.trace is not None:
        if not cfg.trace or not all(0 <= t < cfg.duration for t in cfg.trace):
            raise ValueError("Invalid arrival trace")
        return sorted(cfg.trace)
    rng = random.Random(cfg.seed + rep)
    if cfg.pattern == "poisson":
        t = 0.0
        out = []
        while (t := t + rng.expovariate(cfg.rate)) < cfg.duration:
            out.append(t)
        return out
    if cfg.pattern == "bursts":
        return [i // 8 * 8 / cfg.rate for i in range(cfg.duration * cfg.rate)]
    if cfg.pattern == "variable":
        return [
            (i / (cfg.duration * cfg.rate)) ** 2 * cfg.duration for i in range(cfg.duration * cfg.rate)
        ]
    return [i / cfg.rate for i in range(cfg.duration * cfg.rate)]


def summarize(rows, elapsed, policy, repeat):
    success = [r for r in rows if r["status"] == "success"]
    delays = [r["latency_ms"] for r in success]
    n = len(rows)
    good = sum(r["on_time"] for r in success)
    scored = [r["correct"] for r in success if "correct" in r]
    counts = Counter(r["status"] for r in rows)
    return dict(
        policy=policy,
        repeat=repeat,
        offered=n,
        elapsed=elapsed,
        success=len(success),
        accuracy=float(np.mean(scored)) if scored else None,
        variants=dict(Counter(r["selected"] for r in success)),
        providers=dict(Counter(r["provider"] for r in success)),
        throughput=len(success) / elapsed,
        goodput=good / elapsed,
        violations=len(success) - good,
        rejected=counts["rejected"],
        timeouts=counts["timeout"],
        dropped=counts["generator limited"],
        errors=counts["failed"],
        p50=np.median(delays) if delays else None,
        p95=np.percentile(delays, 95) if delays else None,
        p99=np.percentile(delays, 99) if len(delays) >= 100 else None,
        miss_rate=1 - good / n if n else None,
        issue_lag_p95=np.percentile([r["issued_ms"] - r["scheduled_ms"] for r in rows], 95)
        if n
        else None,
        mean_queue_ms=np.mean([r["queue_ms"] for r in success]) if success else None,
        max_queue=max((r["depth"] for r in rows), default=0),
        mean_cpu=np.mean([r["cpu"] for r in rows]) if n else None,
        peak_rss=max((r["rss"] for r in rows), default=None),
        mean_scheduling_ms=np.mean([r["scheduling_ms"] for r in success]) if success else None,
        prediction_mae_ms=np.mean([abs(r["predicted_ms"] - r["execution_ms"]) for r in success])
        if success
        else None,
        batches=dict(Counter(r["batch_size"] for r in success)),
    )


async def replay(engine, models, cfg, rep, rows):
    inflight: set[asyncio.Task] = set()
    times = arrivals(cfg, rep)
    if cfg.dataset == "digits":
        images, labels = held_out_digits()
    start = perf_counter()

    async def issue(row, m, budget, index):
        try:
            value = m["sample"]
            if cfg.dataset == "digits":
                value = images[index % len(images)]
            elif cfg.dataset == "text lengths":
                value = "great movie " * (1 + index % 32)
            result = await engine.submit(
                m,
                value,
                tenant="bench",
                budget_ms=budget,
                preference=cfg.preference,
                candidates=models if cfg.preference != "explicit" else None,
            )
            row.update(
                selected=result["model_id"], provider=result["provider"], setup_ms=result["setup_ms"]
            )
            if cfg.dataset == "digits":
                row["correct"] = result["prediction"]["scores"][0]["label"] == str(
                    labels[index % len(labels)]
                )
            row.update(
                {
                    k: result[k]
                    for k in [
                        "status",
                        "batch_size",
                        "queue_ms",
                        "execution_ms",
                        "scheduling_ms",
                        "predicted_ms",
                    ]
                }
            )
        except Failure as exc:
            row["status"] = (
                "timeout" if exc.status == 504 else "rejected" if exc.status in (429, 503) else "failed"
            )
        finally:
            row["completed_ms"] = (perf_counter() - start) * 1000
            row["latency_ms"] = row["completed_ms"] - row["issued_ms"]
            row["on_time"] = row["latency_ms"] <= budget

    try:
        rss = psutil.Process().memory_info().rss
        cpu = psutil.cpu_percent()
        for i, t in enumerate(times):
            await asyncio.sleep(max(0, start + t - perf_counter()))
            if i % 32 == 0:
                cpu = psutil.cpu_percent()
                rss = psutil.Process().memory_info().rss
            m = models[i % len(models)] if cfg.pattern == "mixed models" else models[0]
            budget = (
                cfg.budget_ms
                if cfg.pattern != "mixed deadlines" or i % 2
                else max(1, cfg.budget_ms // 10)
            )
            row = dict(
                policy=engine.config.policy,
                repeat=rep,
                model=m["id"],
                scheduled_ms=t * 1000,
                issued_ms=(perf_counter() - start) * 1000,
                budget_ms=budget,
                depth=len(engine.pending),
                cpu=cpu,
                rss=rss,
            )
            rows.append(row)
            if len(inflight) >= cfg.concurrency:
                row["status"] = "generator limited"
            else:
                task = asyncio.create_task(issue(row, m, budget, i))
                inflight.add(task)
                task.add_done_callback(inflight.discard)
        await asyncio.gather(*inflight)
        return summarize(rows, max(cfg.duration, perf_counter() - start), engine.config.policy, rep)
    finally:
        for task in inflight:
            task.cancel()
        await asyncio.gather(*inflight, return_exceptions=True)


async def compare(cfg, models, config, predictor, job):
    for rep in range(cfg.repetitions):
        for policy in cfg.policies:
            engine = Engine(config.model_copy(update={"policy": policy}), predictor)
            engine.start()
            rows: list[dict] = []
            try:
                if cfg.pattern != "cold":
                    for m in models:
                        await engine.submit(m, m["sample"], budget_ms=5000)
                job["current"] = policy
                summary = await replay(engine, models, cfg, rep, rows)
                job["results"].append(summary)
            finally:
                job["raw"].extend(rows)
                await engine.close()
