import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.app import auth


@pytest.fixture(scope="module")
def client():
    from backend.app.main import app

    with TestClient(app, base_url="http://testserver/api/v1/") as client:
        yield client


def test_predict(client):
    assert client.get("models").status_code == 200
    data = {"input": [5.1, 3.5, 1.4, 0.2], "budget_ms": 2000}
    result = client.post("models/iris/predict", json=data)
    assert result.status_code == 200, result.text
    assert result.json()["prediction"]["scores"][0]["label"] == "setosa"
    assert client.get("requests/" + result.json()["request_id"]).status_code == 200
    assert client.post("models/iris/predict", json={"input": [1]}).status_code == 422
    assert (
        client.post("models/digit-cnn/predict", json={"input": [], "minimum_quality": 1}).status_code
        == 422
    )
    assert client.post("models/iris/versions/1/predict", json=data).status_code == 200
    assert client.post("inference/tensors", json=dict(model="iris", **data)).status_code == 200
    assert client.get("metrics").status_code == 200
    assert client.post("demo").json()["completed"] == 16


def test_auth(client, monkeypatch):
    monkeypatch.setattr(auth, "MODE", "private")
    monkeypatch.setenv("REGISTRATION", "on")
    assert client.get("models").status_code == 401
    payload = dict(email="test@example.org", password="correct-horse-battery")
    assert client.post("auth/register", json=payload).status_code == 200
    res = client.post("auth/login", json=payload)
    h = {"Authorization": "Bearer " + res.json()["token"]}
    assert client.patch("scheduler/config", headers=h, json={"batch": 2}).status_code == 403
    key = client.post("api-keys", headers=h).json()["token"]
    header = {"Authorization": "Bearer " + key}
    assert client.get("models", headers=header).status_code == 200
    uid = client.get("api-keys", headers=h).json()[0]["id"]
    client.delete("api-keys/" + uid, headers=h)
    assert client.get("models", headers=header).status_code == 401


def test_registry(client):
    def upload(path, data):
        return client.post(path, data={"name": "custom"}, files={"file": ("model.onnx", data)})

    assert upload("models", b"wrong").status_code == 422
    content = Path("models/iris.onnx").read_bytes()
    res = upload("models", content)
    assert res.status_code == 201, res.text
    assert upload("models/custom/versions", content).status_code == 201
    assert client.post("models/custom/rollback").json()["version"] == 1
    assert client.post("models/custom/deactivate").status_code == 200
    assert client.post("models/custom/predict", json={"input": [1] * 4}).status_code == 409
    client.post("models/custom/activate")
    r = client.post("models/custom/predict", json={"input": [1] * 4, "budget_ms": 10000})
    assert r.status_code == 200, r.text
    assert client.delete("models/custom").status_code == 200


def test_benchmark(client):
    assert client.patch("scheduler/config", json={"batch": 0}).status_code == 422
    assert client.patch("scheduler/config", json={"policy": "ml"}).status_code == 200
    res = client.post("benchmarks", json={"policies": ["fifo", "adaptive"], "duration": 1, "rate": 15})
    uid = res.json()["id"]
    for _ in range(100):
        r = client.get(f"benchmarks/{uid}").json()
        if r["status"] != "Running":
            break
        time.sleep(0.1)
    assert r["status"] == "Complete"
    assert len(client.get(f"benchmarks/{uid}/export").json()["raw"]) == 30
    assert "scheduled_ms" in client.get(f"benchmarks/{uid}/export?format=csv").text
