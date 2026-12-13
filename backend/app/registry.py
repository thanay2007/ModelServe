import asyncio
import os
from pathlib import Path
from uuid import uuid4

from fastapi import APIRouter, Depends, Form, UploadFile
from pydantic import BaseModel, Field
from sqlalchemy import delete

from backend.app.auth import MODE, admin, identity
from backend.app.catalog import bundled
from backend.app.database import ROOT, all_rows, db, models, save_version, versions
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
                {k: m[k] for k in ("provider", "threads", "warm_ms", "load_ms", "rss_delta")}
            )
    for entries in catalog.values():
        entries.sort(key=lambda m: m["version"])


def public(m):
    return {k: v for k, v in m.items() if k not in ("path", "vocab", "tokenizer")} | dict(
        status="Active" if m["active"] else "Inactive"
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


async def upload(file, name, user, labels, task, new):
    if MODE == "demo" or os.getenv("UPLOADS", "on" if MODE == "local" else "off") != "on":
        raise Failure(403, "Uploads disabled")
    if len(catalog) >= 32 or len(catalog.get(name, [])) >= 10:
        raise Failure(429, "Registry capacity reached")
    if task not in ("tabular", "image", "regression"):
        raise Failure(422, "Choose image, tabular or regression")
    data = await file.read(16 * MIB + 1)
    if not data or len(data) > 16 * MIB or not (file.filename or "").lower().endswith(".onnx"):
        raise Failure(422, "Expected an ONNX file up to 16 MiB")
    async with lock:
        if new and name in catalog:
            raise Failure(409, "Name taken. Upload a new version instead.")
        if not new:
            find(name, user)
        try:
            info = await asyncio.to_thread(inspect, data)
        except Exception as exc:
            raise Failure(422, "Model validation failed. " + str(exc)[:180]) from exc
        classes = [s.strip() for s in labels.split(",") if s.strip()]
        if classes and len(classes) != info["outputs"]:
            raise Failure(422, "Label count must match output width")
        shape = info["shape"]
        if (task == "image") != (len(shape) == 3) or (task == "image" and shape[0] not in (1, 3)):
            raise Failure(422, "Task does not match graph shape")
        path = ROOT / f"{uuid4().hex}.onnx"
        path.write_bytes(data)
        m = dict(
            **info,
            id=name,
            path=str(path),
            version=len(catalog.get(name, [])) + 1,
            owner=user["id"],
            description="",
            task=task,
            labels=classes,
            precision="FP32",
            architecture="Custom ONNX",
            quality=None,
            active=True,
            sample=None,
            trusted=False,
        )
        save_version(m, new)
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


async def switch(name, version, user, active):
    async with lock:
        m = find(name, user, version)
        with db.begin() as conn:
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
            conn.execute(delete(versions).where(versions.c.model == name))
            conn.execute(delete(models).where(models.c.id == name))
        retired.extend(Path(m["path"]) for m in catalog.pop(name))
        return {"deleted": True}
