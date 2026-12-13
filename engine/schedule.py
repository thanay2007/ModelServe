"""Pure scheduling decisions. All durations in milliseconds, clocks monotonic."""

import math
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from engine.runtime import MIB, footprint

Policy = Literal["fifo", "edf", "static", "adaptive", "ml"]


class Config(BaseModel):
    model_config = ConfigDict(extra="forbid")
    policy: Policy = "adaptive"
    batch: int = Field(8, ge=1, le=32)
    delay_ms: float = Field(4, ge=0, le=50)
    capacity: int = Field(256, ge=1, le=1024)
    quota: int = Field(96, ge=1, le=512)
    budget_ms: int = Field(150, ge=1, le=10000)
    memory_mb: int = Field(1024, ge=32, le=4096)
    workers: int = Field(2, ge=1, le=8)


def ordered(pending, now, policy, last, streak):
    if policy in ("fifo", "static"):
        return list(pending)

    def rank(r):
        if now - r.arrived >= 0.1:
            return (0, 0, r.arrived)
        penalized = int(r.tenant == last and streak >= 3)
        return (1, penalized, r.deadline if policy == "edf" else r.deadline - r.priority * 0.002)

    return sorted(pending, key=rank)


def select(group, cfg, now, available, load_ms, estimate, pressure=False):
    head = group[0]
    m = head.model
    cap = min(m["max_batch"], cfg.batch)
    if cfg.policy in ("fifo", "edf"):
        cap = 1
    if pressure and cfg.policy in ("adaptive", "ml"):
        cap = max(1, cap // 2)
    limit = min(cap, len(group))
    sizes = sorted({1, limit, *[n for n in (2, 4, 8, 16, 32) if n < limit]})
    choices = []
    for n in sizes:
        memory = footprint(m) + n * (math.prod(m["shape"]) + m["outputs"]) * 8
        if memory > min(available, cfg.memory_mb * MIB):
            continue
        cost, source = estimate(m, n, cfg.policy == "ml")
        slack = (min(r.deadline for r in group[:n]) - now) * 1000 - cost - load_ms - 0.25
        choices.append(
            dict(
                batch_size=n,
                predicted_ms=cost,
                source=source,
                slack_ms=slack,
                memory=memory,
                load_estimate_ms=load_ms,
            )
        )
    if not choices:
        raise MemoryError("Insufficient worker memory")
    feasible = [c for c in choices if c["slack_ms"] >= 0]
    if cfg.policy == "ml" and feasible:
        best = max(feasible, key=lambda c: c["batch_size"] / c["predicted_ms"])
    else:
        best = (feasible or choices[:1])[-1]
    age = 1000 * (now - min(r.arrived for r in group))
    delay = cfg.delay_ms
    if cfg.policy in ("adaptive", "ml") and len(group) == 1:
        delay = min(delay, 1)
    wait = min(delay - age, best["slack_ms"])
    if limit >= cap or best["batch_size"] < limit or not feasible:
        wait = 0
    reason = (
        "Deadline pressure"
        if not feasible or best["slack_ms"] <= 0
        else (
            "Individual dispatch"
            if cap == 1
            else "Best estimated throughput"
            if cfg.policy == "ml"
            else "Batch full"
            if limit == cap
            else "Wait limit reached"
        )
    )
    return best | dict(feasible=len(feasible), reason=reason), max(0, wait / 1000)
