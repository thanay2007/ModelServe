import json
import os
from pathlib import Path

from engine.runtime import PROVIDER, load


def bundled(extras=False):
    path = Path("models")
    manifest = json.loads((path / "catalog.json").read_text())
    for extra in path.glob("*.extra.json") if extras and os.getenv("EXTRA_MODELS") == "on" else ():
        manifest.update(json.loads(extra.read_text()))
    for name, meta in manifest.items():
        file = path / f"{name}.onnx"
        data = file.read_bytes()
        cpu = load(data, provider="CPU")[1]
        info = cpu
        if PROVIDER == "CUDA" and meta["precision"] != "INT8":
            try:
                info = load(data, provider="CUDA")[1]
            except (ValueError, RuntimeError):
                info = cpu
        yield dict(
            id=name,
            version=1,
            path=str(file),
            trusted=True,
            owner="system",
            active=True,
            description="",
            **meta,
            **info,
            cpu_profile=cpu if info["provider"] == "CUDA" else None,
        )


def eligible(models, model, preference, minimum):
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
    return candidates


def choose(models, model, preference, minimum, estimate):
    candidates = eligible(models, model, preference, minimum)
    if preference == "quality":
        return max(candidates, key=lambda m: m.get("quality") or 0)
    if preference == "smallest":
        return min(candidates, key=lambda m: m["size"])
    return min(candidates, key=estimate)
