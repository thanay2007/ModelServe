import json
import os
from pathlib import Path

from engine.runtime import inspect


def bundled(extras=False):
    path = Path("models")
    manifest = json.loads((path / "catalog.json").read_text())
    for extra in path.glob("*.extra.json") if extras and os.getenv("EXTRA_MODELS") == "on" else ():
        manifest.update(json.loads(extra.read_text()))
    for name, meta in manifest.items():
        file = path / f"{name}.onnx"
        yield dict(
            id=name,
            version=1,
            path=str(file),
            trusted=True,
            owner="system",
            active=True,
            description="",
            **meta,
            **inspect(file.read_bytes(), True),
        )


def choose(models, model, preference, minimum, estimate):
    candidates = [model]
    if preference != "explicit" and model.get("group"):
        candidates = [
            m
            for m in models
            if m["active"]
            and m.get("group") == model["group"]
            and all(m[k] == model[k] for k in ["shape", "labels", "task", "dataset"])
        ]
    candidates = [
        m
        for m in candidates
        if minimum is None or (m.get("quality") is not None and m["quality"] >= minimum)
    ]
    if not candidates:
        raise ValueError("No compatible model meets the validation accuracy requirement")
    if preference == "quality":
        return max(candidates, key=lambda m: m.get("quality") or 0)
    if preference == "smallest":
        return min(candidates, key=lambda m: m["size"])
    return min(candidates, key=estimate)
