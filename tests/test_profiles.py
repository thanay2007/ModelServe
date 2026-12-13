import json

import numpy as np
import onnx
import pytest

from backend.app.catalog import bundled
from engine.inputs import prepare, stack
from engine.runtime import MIB, Sessions, load, read_model
from ml.predictor import Predictor, train
from ml.profiling import profile


def test_training_roundtrip(tmp_path):
    models = list(bundled())[:2]
    rows = profile(models, 6, 3)
    assert len(rows) == 6 * 3 * 6 * 2
    trained = train(rows)
    path = tmp_path / "trained.json"
    path.write_text(json.dumps(trained))
    p = Predictor(path)
    result = p.predict(models[0], 4)
    assert 0 < result["predicted"] <= result["upper"]
    assert p.estimate(models[0], 7, True) is None
    assert p.estimate(models[0] | dict(checksum="unseen"), 4, True) is None
    assert 0 <= trained["scores"][-1]["coverage"] <= 1
    assert trained["overhead_us"] > 0
    trained["hardware"]["cpu"] = "unseen"
    path.write_text(json.dumps(trained))
    assert not Predictor(path).compatible


def test_padding_and_cap():
    padded = stack([np.array([101, 202, 102], np.int64), np.array([101, 102], np.int64)])
    assert padded.tolist() == [[101, 202, 102], [101, 102, 0]]
    assert (padded != 0).sum() == 5
    with pytest.raises(ValueError):
        prepare({"task": "text", "shape": [128], "tokenizer": "x"}, [1] * 129)


def test_cache_residency():
    m, n = list(bundled())[:2]
    sessions = Sessions()
    with sessions.acquire(m, 64 * MIB) as first:
        with sessions.acquire(m, 64 * MIB) as second:
            assert first is second
        with pytest.raises(MemoryError):
            with sessions.acquire(n, 4 * MIB):
                pass
    with sessions.acquire(n, 64 * MIB):
        pass
    sessions.close()
    assert not sessions.entries


def test_fixed_batch():
    graph = onnx.load("models/iris.onnx")
    for tensor in [graph.graph.input[0], graph.graph.output[0]]:
        tensor.type.tensor_type.shape.dim[0].dim_value = 1
    assert load(graph.SerializeToString())[1]["max_batch"] == 1


def test_numerical_order():
    for m in list(bundled())[:6]:
        session, _ = load(read_model(m))
        x = np.random.default_rng(42).random((5, *m["shape"]), dtype=np.float32)
        one = np.concatenate([session.run(None, {m["input"]: v[None]})[0] for v in x])
        batch = session.run(None, {m["input"]: x})[0]
        np.testing.assert_allclose(batch, one, atol=0.25 if m["precision"] == "INT8" else 1.0e-4)
