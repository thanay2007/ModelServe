import time

import pytest
from fastapi.testclient import TestClient

from backend.app import auth, lab
from backend.app.main import app
from engine.core import Failure


def test_demo_restrictions(monkeypatch):
    monkeypatch.setattr(auth, "MODE", "demo")
    with TestClient(app, base_url="http://testserver/api/v1/") as c:
        assert c.get("auth/me").json()["role"] == "guest"
        assert (
            c.post(
                "models/sentiment/predict", json={"input": "excellent", "budget_ms": 2000}
            ).status_code
            == 200
        )
        assert c.post("predictor/train").status_code == 403
        assert c.post("api-keys").status_code == 403
        assert c.post("benchmarks", json={}).status_code == 403
        assert c.patch("scheduler/config", json={"batch": 2}).status_code == 403
        assert c.get("benchmarks/reference").json()["status"] == "Stored"
        assert (
            c.post("models", files={"file": ("dummy.onnx", b"bad")}, data={"name": "dummy"}).status_code
            == 403
        )


async def test_rate_limit(monkeypatch):
    monkeypatch.setattr(auth.time, "time", lambda: 123456)
    await auth.rate("limited", 1)
    with pytest.raises(Failure) as err:
        await auth.rate("limited", 1)
    assert err.value.status == 429


def test_profile_and_retrain():
    with TestClient(app, base_url="http://testserver/api/v1/") as c:
        uid = c.post("models/iris/profile").json()["id"]
        for _ in range(100):
            state = c.get("profiles/" + uid).json()
            if state["status"] != "Profiling":
                break
            time.sleep(0.1)
        assert state["status"] == "Complete" and len(state["results"]) == 6
        r = c.post("predictor/train")
        assert r.status_code == 202
        for _ in range(100):
            if "train" not in lab.tasks:
                break
            time.sleep(0.2)
        assert c.get("predictor").json()["versions"]
        estimate = c.get("predictor/estimate?model=iris&batch=8").json()["estimate"]
        assert estimate["upper"] >= estimate["predicted"] > 0
        assert c.get("predictor/estimate?model=iris&batch=7").json()["estimate"] is None
