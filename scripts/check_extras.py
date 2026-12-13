"""Run after all three optional exports."""

import asyncio
import os

import numpy as np

from backend.app.catalog import bundled
from engine.core import Engine
from engine.runtime import load, read_model
from engine.schedule import Config


async def main():
    os.environ["EXTRA_MODELS"] = "on"
    models = {m["id"]: m for m in bundled(extras=True)}
    for name in ("mobilenet", "resnet18"):
        m = models[name]
        session, info = load(read_model(m))
        out = session.run(None, {m["input"]: np.zeros([1, *m["shape"]], dtype="float32")})[0]
        assert out.shape == (1, 1000)
        del session
    e = Engine(Config(memory_mb=1600))
    e.start()
    try:
        calls = [
            e.submit(models["distilbert"], s, budget_ms=10000)
            for s in ("It was wonderful", "The film was boring and I hated the ending.")
        ]
        results = await asyncio.gather(*calls)
        assert [r["prediction"]["scores"][0]["label"] for r in results] == ["Positive", "Negative"]
        assert results[0]["batch_size"] == 2
        print(
            "Both vision graphs returned 1,000 scores. The padded text batch returned both expected labels."
        )
    finally:
        await e.close()


if __name__ == "__main__":
    asyncio.run(main())
