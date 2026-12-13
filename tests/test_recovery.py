import asyncio
import threading

import pytest

from backend.app.catalog import bundled
from engine.core import Engine, Failure
from engine.schedule import Config


async def test_cancel_during_dispatch_and_restart(monkeypatch):
    e = Engine(Config(workers=1))
    m = next(bundled())
    entered = threading.Event()
    release = threading.Event()
    run = e.run

    def slow(batch):
        entered.set()
        release.wait(3)
        return run(batch)

    monkeypatch.setattr(e, "run", slow)
    e.start()
    first = asyncio.create_task(e.submit(m, m["sample"], budget_ms=3000))
    assert await asyncio.to_thread(entered.wait, 2)
    first.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first
    release.set()
    assert (await e.submit(m, m["sample"], budget_ms=3000))["status"] == "success"

    def broken(batch):
        raise RuntimeError("test failure")

    monkeypatch.setattr(e, "run", broken)
    with pytest.raises(Failure):
        await e.submit(m, m["sample"], budget_ms=3000)
    monkeypatch.setattr(e, "run", run)
    last = asyncio.create_task(e.submit(m, m["sample"], budget_ms=3000))
    await asyncio.sleep(0)
    await e.close()
    assert (await last)["status"] == "success"
    assert not e.active and not e.pending


async def test_admission_on_low_memory():
    m = next(bundled())
    e = Engine()
    e.available = 0
    e.start()
    with pytest.raises(Failure) as info:
        await e.submit(m, m["sample"])
    assert info.value.status == 503
    await e.close()
