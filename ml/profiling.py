"""Runtime measurements in milliseconds. Each run sweeps the whole catalogue."""

import csv
import platform
import random
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import psutil

from engine.inputs import prepare
from engine.runtime import MIB, PROVIDER, THREADS, Sessions, DEVICE


def hardware():
    name = platform.processor() or platform.machine()
    if Path("/proc/cpuinfo").exists():
        name = next(
            (
                s.split(":")[1].strip()
                for s in Path("/proc/cpuinfo").read_text().splitlines()
                if s.startswith("model name")
            ),
            name,
        )
    host = dict(
        cpu=name,
        logical=psutil.cpu_count(),
        physical=psutil.cpu_count(False),
        memory=psutil.virtual_memory().total,
        provider=PROVIDER,
        threads=THREADS,
        runtime=ort.__version__,
        platform=platform.system(),
    )
    if PROVIDER == "CUDA":
        import pynvml as nv

        try:
            nv.nvmlInit()
            device = nv.nvmlDeviceGetHandleByIndex(DEVICE)
            host.update(
                gpu=nv.nvmlDeviceGetName(device),
                device=DEVICE,
                gpu_memory=nv.nvmlDeviceGetMemoryInfo(device).total,
                driver=nv.nvmlSystemGetDriverVersion(),
            )
        except nv.NVMLError:
            host.update(gpu=None, device=DEVICE)
    return host


def profile(models, runs=8, repeats=20):
    sessions = Sessions()
    rng = random.Random(42)
    rows = []
    host = hardware()
    try:
        for run in range(runs):
            pairs = [(m, n) for m in models for n in (1, 2, 4, 8, 16, 32) if n <= m["max_batch"]]
            rng.shuffle(pairs)
            for m, n in pairs:
                data = (
                    prepare(m, m["sample"]) if m.get("sample") is not None else np.zeros(m["shape"], "f")
                )
                feed = {m["input"]: np.repeat(data[None], n, axis=0)}
                with sessions.acquire(m, 1024 * MIB) as session:
                    for _ in range(5):
                        session.run(None, feed)
                    cpu = psutil.cpu_percent()
                    memory = psutil.virtual_memory().percent
                    for _ in range(repeats):
                        t = time.perf_counter_ns()
                        session.run(None, feed)
                        ms = (time.perf_counter_ns() - t) / 1e6
                        rows.append(
                            dict(
                                run=run,
                                model=m["id"],
                                version=m["version"],
                                checksum=m["checksum"],
                                architecture=m["architecture"],
                                precision=m["precision"],
                                parameters=m["parameters"],
                                size=m["size"],
                                elements=data.size,
                                batch=n,
                                threads=THREADS,
                                provider=m["provider"],
                                cpu=cpu,
                                memory=memory,
                                host=host["cpu"],
                                runtime=host["runtime"],
                                rss=psutil.Process().memory_info().rss,
                                execution_ms=ms,
                            )
                        )
    finally:
        sessions.close()
    return rows


def summaries(rows):
    groups: dict[tuple, list] = {}
    for row in rows:
        groups.setdefault((row["model"], row["batch"]), []).append(row)
    results = []
    for (name, b), values in sorted(groups.items()):
        ms = [v["execution_ms"] for v in values]
        results.append(
            dict(
                model=name,
                batch=b,
                count=len(ms),
                mean=np.mean(ms),
                p50=np.median(ms),
                p95=np.percentile(ms, 95),
                p99=np.percentile(ms, 99) if len(ms) >= 100 else None,
                throughput=b * 1000 / np.mean(ms),
                rss=max(v["rss"] for v in values),
                checksum=values[0]["checksum"],
            )
        )
    return results


def write_csv(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
