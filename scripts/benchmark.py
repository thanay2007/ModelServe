import asyncio
import json
from pathlib import Path

from backend.app.catalog import bundled
from benchmarks.load import Scenario, compare
from engine.schedule import Config
from ml.predictor import Predictor
from ml.profiling import hardware, write_csv


async def main():
    dest = Path("experiments")
    models = list(bundled())
    cfg = Scenario(
        rate=160,
        duration=3,
        repetitions=3,
        policies=["fifo", "edf", "static", "adaptive", "ml"],
        budget_ms=15,
    )
    job = dict(
        config=cfg.model_dump(), hardware=hardware(), settings=Config().model_dump(), results=[], raw=[]
    )
    await compare(cfg, models[:1], Config(), Predictor(), job)
    save(job, dest)


def save(job, dest):
    rows = job.pop("raw")
    keys = sorted(set().union(*(r.keys() for r in rows)))
    write_csv(dest / "requests.csv", [{k: r.get(k) for k in keys} for r in rows])
    (dest / "benchmark.json").write_text(json.dumps(job, indent=2))
    import matplotlib.pyplot as plt
    import numpy as np

    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
    names = ["FIFO", "EDF", "Static", "Adaptive", "ML"]
    for ax, metric, label in zip(
        axs, ["p95", "goodput"], ["p95 latency (ms)", "On-time predictions / s"]
    ):
        data = np.array(
            [
                [(r[metric] or 0) for r in job["results"] if r["policy"] == p]
                for p in job["config"]["policies"]
            ]
        )
        ax.bar(
            names,
            data.mean(axis=1),
            yerr=data.std(axis=1),
            color=["#3654de", "#6781f7", "#9e68f7", "#0ca89b", "#05747d"],
            capsize=3,
        )
        ax.spines[["right", "top"]].set_visible(False)
        ax.set_title(label, loc="left", weight="bold")
    fig.suptitle(
        "Digit CNN   /   160 requests per second   /   15 ms budget   /   mean ± SD over 3 runs"
    )
    fig.savefig(dest / "comparison.png", dpi=180)


if __name__ == "__main__":
    asyncio.run(main())
