import asyncio
import csv
import io
import json
from pathlib import Path
from uuid import uuid4

from fastapi import APIRouter, Depends, Request, Response

from backend.app.auth import MODE, admin, identity
from backend.app.database import ROOT, all_rows, db, jobs, predictors, profiles
from backend.app.registry import find, visible
from benchmarks.load import Scenario, compare
from engine.core import Failure
from ml.predictor import Predictor
from ml.profiling import hardware, profile, summaries
from scripts.profile import generate

router = APIRouter()
tasks: dict[str, asyncio.Task] = {}
reports: dict[str, dict] = {}
profile_reports: dict[str, dict] = {}


def setup():
    reports.clear()
    reports["reference"] = dict(
        id="reference",
        status="Stored",
        owner="system",
        **json.loads(Path("experiments/benchmark.json").read_text()),
    )
    for row in all_rows(jobs):
        reports[row["id"]] = row["report"]
    for item in all_rows(profiles):
        profile_reports[item["id"]] = item["report"]


def reserve():
    if tasks:
        raise Failure(409, "Another experiment is running")


def launch(uid, work):
    task = asyncio.create_task(work)
    tasks[uid] = task
    task.add_done_callback(lambda _: tasks.pop(uid, None))


def allowed(r, user):
    return r["owner"] in ("system", user["id"]) or user["role"] == "admin"


def report(uid, user):
    r = reports.get(uid)
    if not r or not allowed(r, user):
        raise Failure(404, "Report not found")
    return {k: v for k, v in r.items() if k != "raw"}


@router.get("/benchmarks")
async def listing(user=Depends(identity)):
    return [report(k, user) for k, r in reversed(reports.items()) if allowed(r, user)]


@router.post("/benchmarks", status_code=202)
async def run(cfg: Scenario, req: Request, user=Depends(admin)):
    reserve()
    if (
        MODE == "demo"
        or (len(cfg.trace) if cfg.trace else cfg.duration * cfg.rate)
        * len(cfg.policies)
        * cfg.repetitions
        > 30000
    ):
        raise Failure(422, "Run exceeds the 30,000 request limit or demo restrictions")
    if cfg.trace is not None and (not cfg.trace or not all(0 <= t < cfg.duration for t in cfg.trace)):
        raise Failure(422, "Trace values must fall within the configured duration")
    first = find(cfg.model, user, serving=True)
    if first.get("sample") is None:
        raise Failure(422, "Benchmarks require a curated sample")
    models = [first]
    if cfg.pattern == "mixed models":
        models.extend(
            m
            for m in visible(user)
            if m["trusted"] and m["active"] and m.get("sample") is not None and m != first
        )
    e = req.app.state.engine
    uid = uuid4().hex
    r = dict(
        id=uid,
        owner=user["id"],
        config=cfg.model_dump(),
        hardware=hardware(),
        settings=e.config.model_dump(),
        status="Running",
        results=[],
        raw=[],
    )
    reports[uid] = r

    async def work():
        try:
            await compare(cfg, models, e.config, e.predictor, r)
            r["status"] = "Complete"
        except asyncio.CancelledError:
            r["status"] = "Cancelled"
        except Exception:
            r["status"] = "Failed"
        finally:
            rows = r.pop("raw")
            await asyncio.to_thread(lambda: (ROOT / f"{uid}.json").write_text(json.dumps(rows)))
            with db.begin() as conn:
                conn.execute(jobs.insert().values(id=uid, owner=user["id"], report=r))

    launch(uid, work())
    return report(uid, user)


@router.get("/benchmarks/{uid}")
@router.get("/benchmarks/{uid}/results")
async def results(uid: str, user=Depends(identity)):
    return report(uid, user)


@router.post("/benchmarks/{uid}/cancel")
async def cancel(uid: str, user=Depends(admin)):
    report(uid, user)
    if uid in tasks:
        tasks[uid].cancel()
    return {"id": uid}


@router.get("/benchmarks/{uid}/export")
def export(uid: str, format: str = "json", user=Depends(identity)):
    r = report(uid, user)
    if r["status"] == "Running":
        raise Failure(409, "Experiment in progress")
    if uid == "reference":
        with Path("experiments/requests.csv").open() as f:
            rows = list(csv.DictReader(f))
    else:
        rows = json.loads((ROOT / f"{uid}.json").read_text())
    if format != "csv":
        return {**r, "raw": rows}
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=sorted(set().union(*(row.keys() for row in rows))))
    writer.writeheader()
    writer.writerows(rows)
    return Response(
        buffer.getvalue(),
        media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename={uid}.csv"},
    )


@router.get("/predictor")
async def predictor(req: Request, user=Depends(identity)):
    p = req.app.state.engine.predictor
    return dict(
        **p.report(), training="train" in tasks, versions=[r["id"] for r in all_rows(predictors)]
    )


@router.get("/predictor/estimate")
async def estimate(req: Request, model: str, batch: int, user=Depends(identity)):
    m = find(model, user)
    return {"estimate": req.app.state.engine.predictor.predict(m, batch)}


@router.post("/predictor/train", status_code=202)
async def fit(req: Request, user=Depends(admin)):
    reserve()

    async def work():
        dest = ROOT / uuid4().hex
        scores = await asyncio.to_thread(generate, dest)
        path = dest / "predictor.json"
        p = Predictor(path)
        with db.begin() as conn:
            conn.execute(
                predictors.insert().values(
                    id=p.data["version"], metrics=dict(scores=scores, folder=dest.name)
                )
            )
        (ROOT / "predictor.json").write_bytes(path.read_bytes())
        req.app.state.engine.predictor = p

    launch("train", work())
    return {"training": True}


@router.post("/models/{name}/profile", status_code=202)
async def measure(name: str, user=Depends(admin)):
    reserve()
    m = find(name, user)
    uid = uuid4().hex
    r = dict(id=uid, model=name, status="Profiling", hardware=hardware(), results=[])
    profile_reports[uid] = r

    async def work():
        try:
            rows = await asyncio.to_thread(profile, [m], 5, 20)
            r.update(status="Complete", results=summaries(rows))
        except Exception:
            r["status"] = "Failed"
        with db.begin() as conn:
            conn.execute(profiles.insert().values(id=uid, model=name, report=r))

    launch(uid, work())
    return r


@router.get("/models/{name}/profiles")
async def list_profiles(name: str, user=Depends(identity)):
    find(name, user)
    return [p for p in profile_reports.values() if p["model"] == name]


@router.get("/profiles/{uid}")
async def single_profile(uid: str, user=Depends(identity)):
    if uid not in profile_reports:
        raise Failure(404, "Unknown profile")
    r = profile_reports[uid]
    find(r["model"], user)
    return r
