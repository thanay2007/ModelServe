"""Reproducible mixed-deadline and saturated queue experiments."""

import asyncio
import json
from pathlib import Path

from backend.app.catalog import bundled
from benchmarks.load import Scenario, compare
from engine.schedule import Config
from ml.predictor import Predictor
from ml.profiling import hardware, write_csv


async def main():
    models = list(bundled())
    policy_set = ["fifo", "edf", "static", "adaptive", "ml"]
    predictor = Predictor()
    dest = Path("experiments")
    reports = []
    raw = []
    for name, config, workload in [
        (
            "mixed",
            Config(),
            Scenario(
                pattern="mixed deadlines",
                rate=100,
                duration=2,
                repetitions=2,
                budget_ms=50,
                policies=policy_set,
            ),
        ),
        (
            "overload",
            Config(capacity=4, workers=1),
            Scenario(
                rate=160,
                duration=2,
                repetitions=2,
                budget_ms=75,
                policies=policy_set,
                trace=[i / 4 for i in range(8) for _ in range(40)],
            ),
        ),
    ]:
        job = dict(
            scenario=name,
            hardware=hardware(),
            settings=config.model_dump(),
            config=workload.model_dump(),
            results=[],
            raw=[],
        )
        await compare(workload, models, config, predictor, job)
        rows = job.pop("raw")
        raw.extend(dict(scenario=name, **r) for r in rows)
        reports.append(job)
        print(
            name,
            [
                (
                    p,
                    sum(r["rejected"] for r in job["results"] if r["policy"] == p),
                    sum(r["success"] for r in job["results"] if r["policy"] == p),
                )
                for p in policy_set
            ],
        )
    keys = sorted(set().union(*(r.keys() for r in raw)))
    write_csv(dest / "stress.csv", [{k: r.get(k) for k in keys} for r in raw])
    (dest / "stress.json").write_text(json.dumps(reports, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
