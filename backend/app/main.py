import asyncio
import json
import os
from contextlib import asynccontextmanager, suppress
from time import perf_counter
from typing import Any, Literal, get_args

from fastapi import APIRouter, Depends, FastAPI, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, StreamingResponse
from opentelemetry import trace
from prometheus_client import CONTENT_TYPE_LATEST, generate_latest
from pydantic import BaseModel, Field

from backend.app import auth, lab, registry
from backend.app.auth import admin, identity
from backend.app.catalog import eligible
from backend.app.database import ROOT, all_rows, db, schema, settings
from engine.core import Engine, Failure
from engine.schedule import Config, Policy
from ml.predictor import Predictor
from observability.live import Monitor, record, provider


@asynccontextmanager
async def lifespan(app):
    schema.create_all(db)
    auth.initialize()
    registry.initialize()
    saved = {r["name"]: r["config"] for r in all_rows(settings)}
    cfg = Config(**saved.get("engine", {}))
    path = ROOT / "predictor.json"
    predictor = Predictor(path) if path.exists() else Predictor()
    if "predictor" in saved:
        predictor = lab.load_predictor(saved["predictor"]["version"])
    e = Engine(cfg, predictor, record)
    app.state.engine = e
    for name in filter(None, os.getenv("EAGER_MODELS", "").split(",")):
        await registry.warm(
            e, registry.find(name.strip(), dict(id="system", role="admin"), serving=True), "system"
        )
    e.start()
    lab.setup(e)
    monitor = Monitor(e)
    app.state.monitor = monitor
    monitor.sample()
    task = asyncio.create_task(monitor.loop())
    try:
        yield
    finally:
        task.cancel()
        with suppress(asyncio.CancelledError):
            await task
        for job in list(lab.tasks.values()):
            job.cancel()
        await asyncio.gather(*lab.tasks.values(), return_exceptions=True)
        await e.close()
        if os.getenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT"):
            await asyncio.to_thread(provider.force_flush)
        db.dispose()
        for file in registry.retired:
            file.unlink(missing_ok=True)
        registry.retired.clear()
        if auth.redis:
            await auth.redis.aclose()


app = FastAPI(title="ModelServe", version="1.0", lifespan=lifespan)
api = APIRouter(prefix="/api/v1")
for routes in [auth.router, registry.router, lab.router]:
    api.include_router(routes)
origins = os.getenv(
    "ORIGINS", "http://localhost:3000,http://127.0.0.1:3000,http://localhost:8000,http://127.0.0.1:8000"
).split(",")
app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["*"], allow_headers=["*"])


def error(status, message):
    return JSONResponse(
        {"error": message}, status, headers={"Retry-After": "1"} if status in (429, 503) else None
    )


@app.exception_handler(Failure)
async def failure(req, exc):
    return error(exc.status, str(exc))


@app.exception_handler(RequestValidationError)
async def invalid(req, exc):
    first = exc.errors()[0]
    return error(
        400 if first["type"] == "json_invalid" else 422,
        ".".join(map(str, first["loc"])) + " " + first["msg"],
    )


@app.middleware("http")
async def protect(req: Request, call_next):
    req.state.arrival = perf_counter()
    if req.headers.get("origin") and req.headers["origin"] not in origins:
        return error(403, "Origin not allowed")
    if req.method in ("POST", "PATCH", "PUT"):
        limit = 17_000_000 if "multipart" in req.headers.get("content-type", "") else 2_500_000
        size = req.headers.get("content-length", "0")
        if not size.isdigit() or int(size) > limit or "transfer-encoding" in req.headers:
            return error(413, "Body too large or missing fixed length")
    if req.url.path.startswith("/api/v1/auth/") and req.method == "POST":
        try:
            await auth.rate("auth:" + (req.client.host if req.client else "local"), 15)
        except Failure as exc:
            return error(exc.status, str(exc))
    return await call_next(req)


@app.get("/health")
async def health():
    return {"healthy": True}


@app.get("/ready")
async def ready(req: Request):
    if not all(w["ready"] for w in req.app.state.monitor.workers()):
        raise Failure(503, "Worker unavailable")
    return {"ready": True}


@app.get("/metrics", include_in_schema=False)
async def prometheus():
    return Response(generate_latest(), headers={"Content-Type": CONTENT_TYPE_LATEST})


class Prediction(BaseModel):
    input: list[Any] | str
    version: int | None = Field(None, ge=1)
    budget_ms: float | None = Field(None, ge=1, le=10000)
    priority: int = Field(0, ge=0, le=3)
    minimum_quality: float | None = Field(None, ge=0, le=1)
    preference: Literal["explicit", "fastest", "quality", "smallest", "auto"] = "explicit"
    cache: bool = False


class Tensor(Prediction):
    model: str


@api.post("/models/{name}/predict")
async def predict(name: str, payload: Prediction, req: Request, user=Depends(identity)):
    e = req.app.state.engine
    if user.get("model") and (payload.preference != "explicit" or payload.version is not None):
        raise Failure(403, "Prediction keys can only use the active version of the selected model")
    m = registry.find(name, user, payload.version, True)
    if payload.version is not None and payload.preference != "explicit":
        raise Failure(422, "Choose a specific version or automatic variant selection")
    try:
        candidates = eligible(
            registry.visible(user),
            m,
            payload.preference,
            payload.minimum_quality,
        )
    except ValueError as exc:
        raise Failure(422, str(exc)) from exc
    with trace.get_tracer("api").start_as_current_span("predict"):
        task = asyncio.create_task(
            e.submit(
                m,
                payload.input,
                user["id"],
                payload.budget_ms,
                payload.priority,
                payload.cache,
                payload.preference,
                req.state.arrival,
                candidates=candidates,
            )
        )
        try:
            while not task.done():
                await asyncio.wait({task}, timeout=0.05)
                if not task.done() and await req.is_disconnected():
                    raise Failure(499, "Client disconnected")
            return await task
        finally:
            if not task.done():
                task.cancel()


@api.post("/models/{name}/versions/{version}/predict")
async def specific(name: str, version: int, payload: Prediction, req: Request, user=Depends(identity)):
    payload.version = version
    return await predict(name, payload, req, user)


@api.post("/inference/tensors")
async def tensor(payload: Tensor, req: Request, user=Depends(identity)):
    return await predict(payload.model, payload, req, user)


@api.post("/demo")
async def demo(req: Request, user=Depends(identity)):
    await auth.rate("demo:" + user["id"], 8)
    m = registry.find("digit-cnn", user, serving=True)
    e = req.app.state.engine
    results = await asyncio.gather(
        *(e.submit(m, m["sample"], user["id"], 1000) for _ in range(16)), return_exceptions=True
    )
    return {"completed": sum(isinstance(r, dict) for r in results), "sent": len(results)}


def logs(e, user):
    return [
        {k: v for k, v in r.items() if k != "tenant"}
        for r in e.events
        if user["role"] == "admin" or r["tenant"] == user["id"]
    ]


@api.get("/requests/{uid}")
async def diagnostic(uid: str, req: Request, user=Depends(identity)):
    for item in logs(req.app.state.engine, user):
        if item["request_id"] == uid:
            return item
    raise Failure(404, "Trace not retained")


@api.get("/system/logs")
async def system_logs(req: Request, user=Depends(identity)):
    return logs(req.app.state.engine, user)


@api.get("/scheduler/config")
async def configuration(req: Request, user=Depends(identity)):
    return req.app.state.engine.config


@api.patch("/scheduler/config")
async def configure(payload: Config, req: Request, user=Depends(admin)):
    cfg = Config.model_validate(
        {**req.app.state.engine.config.model_dump(), **payload.model_dump(exclude_unset=True)}
    )
    engine = req.app.state.engine
    old = engine.config
    engine.configure(cfg)
    try:
        with db.begin() as conn:
            conn.execute(settings.delete().where(settings.c.name == "engine"))
            conn.execute(settings.insert().values(name="engine", config=cfg.model_dump()))
    except Exception:
        engine.configure(old)
        raise
    return cfg


@api.get("/scheduler/policies")
async def policies(user=Depends(identity)):
    return get_args(Policy)


@api.get("/scheduler/queues")
async def queues(req: Request, user=Depends(identity)):
    return req.app.state.monitor.queues()


@api.get("/scheduler/decisions")
async def decisions(req: Request, user=Depends(identity)):
    return list(req.app.state.engine.decisions)


@api.get("/workers")
async def workers(req: Request, user=Depends(identity)):
    return req.app.state.monitor.workers()


@api.get("/workers/{uid}")
@api.get("/workers/{uid}/metrics")
async def worker(uid: str, req: Request, user=Depends(identity)):
    for w in req.app.state.monitor.workers():
        if w["id"] == uid:
            return w
    raise Failure(404, "Unknown worker")


@api.get("/system/hardware")
async def hardware(req: Request, user=Depends(identity)):
    return req.app.state.monitor.host


def snapshot(req, user, full):
    monitor = req.app.state.monitor
    return dict(
        **(monitor.latest | {"totals": dict(monitor.e.totals)}),
        history=list(monitor.history) if full else [],
        logs=logs(monitor.e, user)[:40],
        decisions=list(monitor.e.decisions)[:24],
    )


@api.get("/metrics")
async def metrics(req: Request, user=Depends(identity)):
    return snapshot(req, user, True)


@api.get("/events")
async def stream(req: Request, user=Depends(identity)):
    async def events():
        for _ in range(60):
            if await req.is_disconnected():
                return
            yield "data: " + json.dumps(snapshot(req, user, False)) + "\n\n"
            await asyncio.sleep(1)

    return StreamingResponse(
        events(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache, no-transform", "X-Accel-Buffering": "no"},
    )


app.include_router(api)
