import asyncio
from time import perf_counter

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from backend.app.catalog import bundled, choose
from engine.core import Engine, Failure, Request, cache_key
from engine.inputs import prepare
from engine.runtime import MIB, load, read_model
from engine.schedule import Config, ordered, select


@pytest.fixture(scope="module")
def models():
    return {m["id"]: m for m in bundled()}


@pytest.mark.parametrize("policy", ["fifo", "edf", "static", "adaptive", "ml"])
async def test_map(policy, models):
    e = Engine(Config(policy=policy, batch=4))
    e.start()
    try:
        m = models["iris"]
        values = [[5, 3, 1, 0.1], [6, 3, 5, 2], [6, 2, 4, 1]] * 5
        calls = [e.submit(m, v, budget_ms=2000) for v in values]
        replies = await asyncio.gather(*calls, e.submit(models["sentiment"], "great", budget_ms=2000))
        assert replies[-1]["prediction"]["scores"][0]["label"] == "Positive"
        session, _ = load(read_model(m))
        for reply, v in zip(replies, values):
            expected = session.run(None, {m["input"]: np.array([v], "f")})[0].argmax()
            assert reply["prediction"]["scores"][0]["label"] == m["labels"][expected]
        assert max(r["batch_size"] for r in replies) == (1 if policy in ("fifo", "edf") else 4)
        assert len(e.sessions.entries) == 2 and not e.pending
    finally:
        await e.close()


async def test_overload_and_cancel(models):
    e = Engine(Config(capacity=2, quota=1))
    m = models["iris"]
    a = asyncio.create_task(e.submit(m, m["sample"]))
    await asyncio.sleep(0)
    with pytest.raises(Failure) as exc:
        await e.submit(m, m["sample"])
    assert exc.value.status == 429
    b = asyncio.create_task(e.submit(m, m["sample"], tenant="other"))
    await asyncio.sleep(0)
    with pytest.raises(Failure) as exc:
        await e.submit(m, m["sample"], tenant="third")
    assert exc.value.status == 503
    a.cancel()
    with pytest.raises(asyncio.CancelledError):
        await a
    e.start()
    assert (await b)["batch_size"] == 1
    with pytest.raises(Failure) as exc:
        await e.submit(m, m["sample"], arrival=perf_counter() - 1)
    assert exc.value.status == 504
    await e.close()


async def test_keys_and_variants(models):
    m = models["digit-cnn"]
    with pytest.raises(ValueError):
        choose(models.values(), m, "quality", 1.0, lambda _: 1)
    assert choose(models.values(), m, "smallest", None, lambda _: 1)["precision"] == "INT8"
    sample = prepare(m, m["sample"])
    assert cache_key("a", m, sample) != cache_key("b", m, sample)
    assert cache_key("a", m, sample) != cache_key("a", m | dict(version=2), sample)
    e = Engine()
    e.start()
    for cached in [False, True]:
        assert (await e.submit(m, m["sample"], cache=True, budget_ms=1000))["cached"] == cached
    await e.close()


def test_edf(models):
    r = Request("1", "a", models["iris"], np.ones(4), 0, 1, 2, 1, None, "explicit")
    t = Request("2", "b", r.model, r.values, 0, 1.01, 1.5, 1.01, None, "explicit")
    assert ordered([r, t], 1.02, "edf", "", 0) == [t, r]
    assert ordered([r, t], 1.3, "edf", "", 0) == [r, t]
    with pytest.raises(MemoryError):
        select([r], Config(), 1, 1, 0, lambda *_: (1, "test"))
    d, wait = select([t], Config(), 1.499, 100 * MIB, 0, lambda *_: (1, "test"))
    assert wait == 0 and d["slack_ms"] < 0


@given(st.integers(1, 32), st.integers(1, 32))
def test_cap(depth, cap):
    model = dict(max_batch=cap, shape=[2], outputs=1, size=1, rss_delta=0)
    r = Request("0", "a", model, np.ones(2), 0, 1, 3, 1, None, "explicit")
    d, _ = select([r] * depth, Config(batch=32), 1.1, 500 * MIB, 0, lambda *_: (1, "test"))
    assert d["batch_size"] == min(depth, cap)
