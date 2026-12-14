import asyncio
import csv
import io
import json
from pathlib import Path
from uuid import uuid4

from fastapi import APIRouter, Depends, Request, Response

from backend.app.auth import MODE, admin, identity
from backend.app.catalog import eligible
from backend.app.database import (
    ROOT,
    all_rows,
    db,
    jobs,
    predictors,
    profiles,
    pending,
    settings,
    transition,
)
from backend.app.registry import find, visible
from benchmarks.load import Scenario, compare
from engine.core import Failure
from engine.schedule import Config
from ml.predictor import Predictor
from ml.profiling import hardware, profile, summaries
from scripts.profile import generate

router = APIRouter()
tasks: dict[str, asyncio.Task] = {}
reports: dict[str, dict] = {}
profile_reports: dict[str, dict] = {}


cancellations: set[str] = set()
training_error: str | None = None


def setup(engine):
    profile_reports.clear()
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
    if MODE != "demo":
        for job in all_rows(pending):
            payload = job["payload"]
            payload["restarted"] = True
            payload["hardware"] = hardware()
            start_job(engine, job["id"], job["kind"], payload)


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
    if cfg.dataset == "digits" and first.get("group") != "digits":
        raise Failure(422, "Select a digit classifier for the digits dataset")
    if cfg.dataset == "text lengths" and first["task"] != "text":
        raise Failure(422, "Select a text classifier for variable lengths")
    if cfg.preference != "explicit" or cfg.minimum_quality is not None:
        try:
            models = eligible(visible(user), first, cfg.preference, cfg.minimum_quality)
        except ValueError as exc:
            raise Failure(422, str(exc)) from exc
    if cfg.pattern == "mixed models":
        if cfg.dataset != "sample" or cfg.preference != "explicit" or cfg.minimum_quality is not None:
            raise Failure(422, "Mixed models require explicit selection and each model's sample")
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
    r["models"] = [dict(id=m["id"], version=m["version"], checksum=m["checksum"]) for m in models]
    enqueue(e, uid, "benchmark", r)
    return report(uid, user)


@router.get("/benchmarks/{uid}")
@router.get("/benchmarks/{uid}/results")
async def results(uid: str, user=Depends(identity)):
    return report(uid, user)


@router.post("/benchmarks/{uid}/cancel")
async def cancel(uid: str, user=Depends(admin)):
    report(uid, user)
    if uid in tasks and uid in reports and reports[uid].get("raw") is not None:
        cancellations.add(uid)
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
        **p.report(),
        training="train" in tasks,
        training_error=training_error,
        versions=[r["id"] for r in all_rows(predictors)],
    )


@router.get("/predictor/estimate")
async def estimate(req: Request, model: str, batch: int, user=Depends(identity)):
    m = find(model, user)
    return {"estimate": req.app.state.engine.predictor.predict(m, batch)}


def enqueue(engine, uid, kind, payload):
    with db.begin() as conn:
        conn.execute(pending.insert().values(id=uid, kind=kind, payload=payload))
        if kind == "profile":
            transition(conn, payload["model"], payload["version"], payload["owner"], "Profiling")
    start_job(engine, uid, kind, payload)


def start_job(engine, uid, kind, payload):
    if kind == "benchmark":
        reports[uid] = payload
        launch(uid, benchmark_job(engine, uid, payload))
    elif kind == "profile":
        profile_reports[uid] = payload
        launch(uid, profile_job(uid, payload))
    elif kind == "train":
        launch(uid, training_job(engine, uid, payload))


def finish(conn, uid):
    conn.execute(pending.delete().where(pending.c.id == uid))


async def benchmark_job(engine, uid, r):
    cfg = Scenario(**r["config"])
    user = dict(id=r["owner"], role="admin")
    try:
        models = [find(item["id"], user, item["version"], True) for item in r["models"]]
        if [m["checksum"] for m in models] != [item["checksum"] for item in r["models"]]:
            raise ValueError("Model changed")
        await compare(cfg, models, Config(**r["settings"]), engine.predictor, r)
        status = "Complete"
    except asyncio.CancelledError:
        if uid not in cancellations:
            raise
        status = "Cancelled"
    except Exception:
        status = "Failed"
    rows = r.pop("raw")
    await asyncio.to_thread((ROOT / f"{uid}.json").write_text, json.dumps(rows))
    with db.begin() as conn:
        conn.execute(jobs.insert().values(id=uid, owner=r["owner"], report=r | {"status": status}))
        finish(conn, uid)
    r["status"] = status
    cancellations.discard(uid)


async def profile_job(uid, r):
    try:
        m = find(r["model"], dict(id=r["owner"], role="admin"), r["version"])
        if m["checksum"] != r["checksum"]:
            raise ValueError("Model changed")
        rows = await asyncio.to_thread(profile, [m], 5, 20)
        r.update(status="Complete", results=summaries(rows))
    except Exception:
        r["status"] = "Failed"
    with db.begin() as conn:
        conn.execute(profiles.insert().values(id=uid, model=r["model"], report=r))
        transition(
            conn,
            r["model"],
            r["version"],
            r["owner"],
            "Ready" if r["status"] == "Complete" else "Failed",
        )
        finish(conn, uid)


async def training_job(engine, uid, payload):
    global training_error
    training_error = None
    dest = ROOT / payload["folder"]
    try:
        scores = await asyncio.to_thread(generate, dest)
        path = dest / "predictor.json"
        p = Predictor(path)
        with db.begin() as conn:
            conn.execute(
                predictors.insert().values(
                    id=p.data["version"], metrics=dict(scores=scores, folder=dest.name)
                )
            )
            activate_predictor(conn, p)
            finish(conn, uid)
        engine.predictor = p
    except Exception:
        training_error = "Training failed. Check the model artifacts and available memory."
        with db.begin() as conn:
            finish(conn, uid)


def activate_predictor(conn, p):
    conn.execute(settings.delete().where(settings.c.name == "predictor"))
    conn.execute(settings.insert().values(name="predictor", config={"version": p.data["version"]}))


def load_predictor(version):
    for row in all_rows(predictors):
        if row["id"] == version:
            return Predictor(ROOT / row["metrics"]["folder"] / "predictor.json")
    raise Failure(404, "Unknown predictor version")


@router.post("/predictor/versions/{version}/activate")
async def activate(version: str, req: Request, user=Depends(admin)):
    reserve()
    p = load_predictor(version)
    if not p.compatible:
        raise Failure(409, "Predictor does not match this host")
    with db.begin() as conn:
        activate_predictor(conn, p)
    req.app.state.engine.predictor = p
    return {"version": version}


@router.post("/predictor/train", status_code=202)
async def fit(req: Request, user=Depends(admin)):
    reserve()
    enqueue(req.app.state.engine, "train", "train", dict(folder=uuid4().hex))
    return {"training": True}


@router.post("/models/{name}/profile", status_code=202)
async def measure(name: str, req: Request, user=Depends(admin)):
    reserve()
    m = find(name, user)
    uid = uuid4().hex
    r = dict(
        id=uid,
        model=name,
        version=m["version"],
        checksum=m["checksum"],
        owner=user["id"],
        status="Profiling",
        hardware=hardware(),
        results=[],
    )
    enqueue(req.app.state.engine, uid, "profile", r)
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
