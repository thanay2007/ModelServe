import asyncio
import os
from pathlib import Path
from uuid import uuid4

from fastapi import APIRouter, Depends, Form, UploadFile, Request
from pydantic import BaseModel, Field
from sqlalchemy import delete, select

from backend.app.auth import MODE, admin, identity, tokens
from backend.app.database import keys, prediction_keys
from backend.app.catalog import bundled
from backend.app.database import ROOT, all_rows, db, models, save_version, versions, transition, events
from engine.core import Failure
from engine.runtime import MIB, inspect, read_model

router = APIRouter()
catalog: dict[str, list] = {}
lock = asyncio.Lock()
retired: list[Path] = []


def initialize():
    catalog.clear()
    for row in all_rows(versions):
        m = row["manifest"] | dict(active=row["active"])
        catalog.setdefault(m["id"], []).append(m)
    for m in bundled(extras=True):
        if m["id"] not in catalog:
            save_version(m, True)
            catalog[m["id"]] = [m]
        else:
            existing = next(v for v in catalog[m["id"]] if v["version"] == 1)
            if existing["checksum"] != m["checksum"]:
                raise RuntimeError(
                    "Bundled checksum changed. Use a fresh data directory or migrate the registry."
                )
            existing.update(
                {
                    k: m[k]
                    for k in ("provider", "threads", "warm_ms", "load_ms", "rss_delta", "cpu_profile")
                }
            )
    for entries in catalog.values():
        entries.sort(key=lambda m: m["version"])


def public(m):
    return {k: v for k, v in m.items() if k not in ("path", "vocab", "tokenizer", "cpu_profile")} | dict(
        predict_path=f"/api/v1/models/{m['id']}/predict",
        providers=["CUDA", "CPU"] if m.get("cpu_profile") else [m["provider"]],
        status="Active" if m["active"] else "Inactive",
    )


def visible(user):
    return [
        m
        for entries in catalog.values()
        for m in entries
        if m["owner"] in ("system", user["id"]) or user["role"] == "admin"
    ]


def find(name, user, version=None, serving=False):
    matches = [
        m for m in visible(user) if m["id"] == name and (version is None or m["version"] == version)
    ]
    if not matches:
        raise Failure(404, "Unknown model or version")
    model = next((m for m in matches if m["active"]), matches[-1])
    if (
        serving
        and not model["active"]
        and (version is None or not any(v["active"] for v in catalog[name]))
    ):
        raise Failure(409, "Model inactive")
    return model


@router.get("/models")
async def listing(user=Depends(identity)):
    return [public(find(k, user)) for k in dict.fromkeys(m["id"] for m in visible(user))]


@router.get("/models/{name}")
async def detail(name: str, user=Depends(identity)):
    return public(find(name, user))


@router.get("/models/{name}/versions")
async def history(name: str, user=Depends(identity)):
    find(name, user)
    return [public(m) for m in catalog[name]]


@router.get("/models/{name}/events")
def lifecycle(name: str, user=Depends(admin)):
    with db.connect() as conn:
        rows = conn.execute(
            select(events).where(events.c.model == name).order_by(events.c.id.desc()).limit(100)
        )
        return [dict(row) for row in rows.mappings()]


def validate_upload(data, task, labels):
    info = inspect(data)
    classes = [s.strip() for s in labels.split(",") if s.strip()]
    if classes and len(classes) != info["outputs"]:
        raise ValueError("Label count must match output width")
    shape = info["shape"]
    if (task == "image") != (len(shape) == 3) or (task == "image" and shape[0] not in (1, 3)):
        raise ValueError("Task does not match graph shape")
    return info, classes


async def upload(file, name, user, labels, task, new):
    if MODE == "demo" or os.getenv("UPLOADS", "on" if MODE == "local" else "off") != "on":
        raise Failure(403, "Uploads disabled")
    if task not in ("tabular", "image", "regression"):
        raise Failure(422, "Choose image, tabular or regression")
    data = await file.read(16 * MIB + 1)
    if not data or len(data) > 16 * MIB or not (file.filename or "").lower().endswith(".onnx"):
        raise Failure(422, "Expected an ONNX file up to 16 MiB")
    async with lock:
        if (new and len(catalog) >= 32) or len(catalog.get(name, [])) >= 10:
            raise Failure(429, "Registry capacity reached")
        if new and name in catalog:
            raise Failure(409, "Name taken. Upload a new version instead.")
        if not new:
            find(name, user)
        version = len(catalog.get(name, [])) + 1
        with db.begin() as conn:
            transition(conn, name, version, user["id"], "Uploaded", "Validating")
        try:
            info, classes = await asyncio.to_thread(validate_upload, data, task, labels)
        except Exception as exc:
            with db.begin() as conn:
                transition(conn, name, version, user["id"], "Failed")
            raise Failure(422, "Model validation failed. " + str(exc)[:180]) from exc
        path = ROOT / f"{uuid4().hex}.onnx"
        m = dict(
            **info,
            id=name,
            path=str(path),
            version=version,
            owner=user["id"] if new else catalog[name][0]["owner"],
            description="" if new else catalog[name][0]["description"],
            task=task,
            labels=classes,
            precision="FP32",
            architecture="Custom ONNX",
            quality=None,
            active=True,
            sample=None,
            trusted=False,
        )
        try:
            path.write_bytes(data)
            save_version(m, new)
        except Exception:
            path.unlink(missing_ok=True)
            with db.begin() as conn:
                transition(conn, name, version, user["id"], "Failed")
            raise
        for old in catalog.setdefault(name, []):
            old["active"] = False
        catalog[name].append(m)
        return public(m)


@router.post("/models", status_code=201)
async def register(
    file: UploadFile,
    name: str = Form(pattern=r"^[a-z][a-z0-9-]{1,39}$"),
    labels: str = Form("", max_length=4096),
    task: str = Form("tabular"),
    user=Depends(admin),
):
    return await upload(file, name, user, labels, task, True)


@router.post("/models/{name}/versions", status_code=201)
async def replace(
    name: str,
    file: UploadFile,
    labels: str = Form("", max_length=4096),
    task: str = Form("tabular"),
    user=Depends(admin),
):
    if find(name, user)["owner"] == "system":
        raise Failure(409, "Use a separate name for uploaded models")
    return await upload(file, name, user, labels, task, False)


class Description(BaseModel):
    description: str = Field(max_length=512)


@router.patch("/models/{name}")
async def patch(name: str, body: Description, user=Depends(admin)):
    m = find(name, user)
    with db.begin() as conn:
        conn.execute(models.update().where(models.c.id == name).values(description=body.description))
        for v in catalog[name]:
            v["description"] = body.description
            conn.execute(
                versions.update()
                .where(versions.c.model == name, versions.c.version == v["version"])
                .values(manifest=v)
            )
    return public(m)


@router.post("/models/{name}/validate")
async def validate(name: str, user=Depends(admin)):
    m = find(name, user)
    try:
        return await asyncio.to_thread(lambda: inspect(read_model(m), m["trusted"]))
    except Exception as exc:
        raise Failure(422, "Validation failed") from exc


async def warm(engine, m, actor):
    def load_session():
        with engine.sessions.acquire(m, engine.config.memory_mb * MIB):
            pass

    with db.begin() as conn:
        transition(conn, m["id"], m["version"], actor, "Loading")
    try:
        await asyncio.to_thread(load_session)
    except Exception as exc:
        with db.begin() as conn:
            transition(conn, m["id"], m["version"], actor, "Failed")
        raise Failure(503, "Cannot warm model with current resources") from exc
    with db.begin() as conn:
        transition(conn, m["id"], m["version"], actor, "Ready")


@router.post("/models/{name}/warm")
async def preload(name: str, req: Request, user=Depends(admin)):
    async with lock:
        m = find(name, user, serving=True)
        await warm(req.app.state.engine, m, user["id"])
        return public(m)


async def switch(name, version, user, active):
    async with lock:
        m = find(name, user, version)
        with db.begin() as conn:
            for old in catalog[name]:
                if old["active"] and (not active or old is not m):
                    transition(conn, name, old["version"], user["id"], "Inactive")
            if active:
                transition(conn, name, m["version"], user["id"], "Active")
            conn.execute(versions.update().where(versions.c.model == name).values(active=False))
            if active:
                conn.execute(
                    versions.update()
                    .where(versions.c.model == name, versions.c.version == m["version"])
                    .values(active=True)
                )
        for v in catalog[name]:
            v["active"] = active and v is m
        return public(m)


@router.post("/models/{name}/activate")
async def activate(name: str, version: int | None = None, user=Depends(admin)):
    return await switch(name, version, user, True)


@router.post("/models/{name}/deactivate")
async def deactivate(name: str, user=Depends(admin)):
    return await switch(name, None, user, False)


@router.post("/models/{name}/rollback")
async def rollback(name: str, user=Depends(admin)):
    return await switch(name, find(name, user)["version"] - 1, user, True)


@router.delete("/models/{name}")
async def remove(name: str, user=Depends(admin)):
    async with lock:
        if find(name, user)["owner"] == "system":
            raise Failure(409, "Deactivate bundled models instead")
        with db.begin() as conn:
            for m in catalog[name]:
                transition(conn, name, m["version"], user["id"], "Deleted")
            scoped = select(prediction_keys.c.key).where(prediction_keys.c.model == name)
            revoked = (
                conn.execute(keys.delete().where(keys.c.id.in_(scoped)).returning(keys.c.hash))
                .scalars()
                .all()
            )
            conn.execute(prediction_keys.delete().where(prediction_keys.c.model == name))
            conn.execute(delete(versions).where(versions.c.model == name))
            conn.execute(delete(models).where(models.c.id == name))
        for digest in revoked:
            tokens.pop(digest, None)
        retired.extend(Path(m["path"]) for m in catalog.pop(name))
        return {"deleted": True}
