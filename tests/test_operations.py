import asyncio
import time

from fastapi.testclient import TestClient

from backend.app.catalog import bundled, eligible
from backend.app.database import db, pending, all_rows
from backend.app.main import app
from benchmarks.load import Scenario, compare
from engine.core import Engine, Request
from engine.schedule import Config


def test_prediction_key_bound_to_active_endpoint():
    with TestClient(app, base_url="http://testserver/api/v1/") as client:
        key = client.post("api-keys?model=iris").json()
    with TestClient(app, base_url="http://testserver/api/v1/") as client:
        headers = {"Authorization": "Bearer " + key["token"]}
        payload = {"input": [5, 3, 1, 0.2], "budget_ms": 2000}
        assert client.post("models/iris/predict", headers=headers, json=payload).status_code == 200
        for endpoint in ["api-keys", "models/sentiment/predict", "models/iris/versions/1/predict"]:
            assert client.post(endpoint, headers=headers, json=payload).status_code == 403
        assert client.delete("api-keys/" + key["id"]).status_code == 200
        assert client.post("models/iris/predict", headers=headers, json=payload).status_code == 401


async def test_zero_poisson_arrivals():
    job = dict(results=[], raw=[])
    cfg = Scenario(rate=1, duration=1, pattern="poisson", policies=["fifo"])
    await compare(cfg, [next(bundled())], Config(), None, job)
    row = job["results"][0]
    assert row["offered"] == row["goodput"] == 0
    assert row["p95"] is None and row["miss_rate"] is None


async def test_busy_gpu_waits_for_completion():
    import numpy as np

    engine = Engine(Config(workers=2, gpu_slots=1, delay_ms=0))
    model = next(bundled()) | {"provider": "CUDA"}
    engine.active["worker-1"] = dict(provider="CUDA", session="busy", resident_bytes=1)
    now = time.perf_counter()
    request = Request(
        "id",
        "tenant",
        model,
        np.zeros(model["shape"]),
        0,
        now,
        now + 5,
        now,
        asyncio.get_running_loop().create_future(),
        "explicit",
    )
    engine.pending.append(request)
    assert engine.pick(["worker-2"]) == (None, None)
    assert engine.pending == [request]
    engine.active.clear()
    assert engine.pick(["worker-2"])[0] is not None
    request.future.cancel()
    await engine.close()


async def test_joint_placement_and_quality():
    models = list(bundled())
    first = models[0]
    options = eligible(models, first, "auto", 0.98)
    assert len(options) == 2
    engine = Engine(Config(policy="ml", workers=2, batch=4))
    # Exclude one alternative by its memory requirement.
    options[0] = options[0] | {"rss_delta": 2**32}
    engine.start()
    try:
        calls = [
            engine.submit(first, first["sample"], preference="auto", candidates=options, budget_ms=2000)
            for _ in range(8)
        ]
        results = await asyncio.gather(*calls)
        assert {r["model_id"] for r in results} == {options[1]["id"]}
        assert {r["worker"] for r in results} == {"worker-1", "worker-2"}
        assert all(r["batch_size"] == 4 for r in results)
        assert engine.decisions[0]["quality"] >= 0.98
    finally:
        await engine.close()


def test_resume_profile_and_lifecycle():
    m = next(bundled())
    payload = dict(
        id="interrupted",
        owner="local",
        model=m["id"],
        version=1,
        checksum=m["checksum"],
        status="Profiling",
        results=[],
    )
    with db.begin() as conn:
        conn.execute(pending.insert().values(id=payload["id"], kind="profile", payload=payload))
    with TestClient(app, base_url="http://testserver/api/v1/") as client:
        for _ in range(100):
            report = client.get("profiles/interrupted").json()
            if report["status"] != "Profiling":
                break
            time.sleep(0.05)
        assert report["status"] == "Complete" and report["restarted"]
        assert not all_rows(pending)
        assert client.post("models/iris/warm").status_code == 200
        events = client.get("models/iris/events").json()
        assert [event["state"] for event in events[:2]] == ["Ready", "Loading"]
