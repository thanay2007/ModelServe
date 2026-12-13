"""Repeatable batch, model, placement and ablation studies on the local runtime."""

import asyncio
import gzip
import json
import os
from pathlib import Path

from backend.app.catalog import bundled, eligible
from benchmarks.load import Scenario, compare
from engine.runtime import PROVIDER
from engine.schedule import Config
from ml.predictor import Predictor
from ml.profiling import hardware


def trials():
    if PROVIDER == "CUDA":
        for mode in ["cpu", "preferred", "auto"]:
            yield mode, Config(placement=mode), {"policies": ["adaptive"]}
        return
    for model in ["digit-cnn", "digit-mlp", "iris"]:
        for rate in [64, 256, 768]:
            for cap in [1, 4, 8, 16]:
                yield "sweep", Config(batch=cap), dict(model=model, rate=rate, policies=["adaptive"])
    for workers in [1, 2, 4]:
        yield "cold", Config(workers=workers), dict(pattern="cold")
        yield "warm", Config(workers=workers), dict(pattern="steady")
    for preference in ["quality", "fastest", "auto"]:
        yield (
            "variant",
            Config(),
            dict(preference=preference, dataset="digits", rate=360, minimum_quality=0.97),
        )
    for label, settings in [
        ("full", {}),
        ("single", {"batch": 1}),
        ("no predictor", {"use_predictor": False}),
        ("no deadline ranking or slack", {"deadline_aware": False}),
        ("fixed model", {}),
    ]:
        yield (
            label,
            Config(**settings),
            dict(
                pattern="mixed deadlines",
                dataset="digits",
                minimum_quality=0.97,
                preference="explicit" if label == "fixed model" else "auto",
            ),
        )


async def main():
    if os.getenv("PROVIDER", "").upper() == "CUDA" and PROVIDER != "CUDA":
        raise RuntimeError("Select the GPU environment before running the CUDA study")
    models = list(bundled())
    predictor = Predictor()
    dest = Path("experiments") / ("placement" if PROVIDER == "CUDA" else "study")
    if PROVIDER == "CUDA" and models[0]["provider"] != "CUDA":
        raise RuntimeError("CUDA placement unavailable")
    if PROVIDER == "CPU" and not predictor.compatible:
        raise RuntimeError("Run scripts.profile on this CPU first")
    results = []
    with gzip.open(dest.with_suffix(".jsonl.gz"), "wt", encoding="utf-8") as stream:
        for i, (name, config, changes) in enumerate(trials()):
            scenario = Scenario(
                **(dict(duration=1, rate=240, repetitions=2, budget_ms=30, policies=["ml"]) | changes)
            )
            model = next(m for m in models if m["id"] == scenario.model)
            options = eligible(models, model, scenario.preference, scenario.minimum_quality)
            job = dict(
                trial=i,
                name=name,
                settings=config.model_dump(),
                scenario=scenario.model_dump(),
                raw=[],
                results=[],
            )
            await compare(scenario, options, config, predictor, job)
            for row in job.pop("raw"):
                stream.write(json.dumps(dict(trial=i, **row)) + "\n")
            results.append(job)
            print(i, name, [round(r["goodput"], 1) for r in job["results"]], flush=True)
    dest.with_suffix(".json").write_text(
        json.dumps(dict(hardware=hardware(), predictor=predictor.compatible, results=results), indent=2)
    )
    if PROVIDER == "CPU":
        plot(results, dest)


def plot(results, dest):
    import matplotlib.pyplot as plt
    import numpy as np

    fig, axes = plt.subplots(1, 3, figsize=(12, 4), layout="constrained", sharey=True)
    for axis, model in zip(axes, ["digit-cnn", "digit-mlp", "iris"]):
        for cap in [1, 4, 8, 16]:
            rows = [
                job
                for job in results
                if job["name"] == "sweep"
                and job["scenario"]["model"] == model
                and job["settings"]["batch"] == cap
            ]
            values = [[r["goodput"] for r in job["results"]] for job in rows]
            axis.errorbar(
                [job["scenario"]["rate"] for job in rows],
                np.mean(values, axis=1),
                yerr=np.std(values, axis=1),
                marker="o",
                label=f"Cap {cap}",
            )
        axis.set_title(model)
        axis.set_xlabel("Offered requests / s")
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("On time / s")
    axes[-1].legend()
    fig.suptitle("CPU burst sweep · 30 ms objective · mean ± SD over two runs")
    fig.savefig(dest.with_suffix(".png"), dpi=180)


if __name__ == "__main__":
    asyncio.run(main())
