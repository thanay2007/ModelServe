import hashlib
import os
import secrets
import time
from collections import Counter
from uuid import uuid4

from argon2 import PasswordHasher
from argon2.exceptions import VerificationError
from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, Field
from redis.asyncio import Redis
from sqlalchemy import select
from sqlalchemy.exc import IntegrityError

from backend.app.database import db, keys, users
from engine.core import Failure

MODE = os.getenv("MODE", "local")
if MODE not in {"local", "demo", "private"}:
    raise ValueError("Invalid MODE")
router = APIRouter()
hasher = PasswordHasher()
redis = Redis.from_url(os.environ["REDIS_URL"]) if os.getenv("REDIS_URL") else None
counts: Counter = Counter()
window = 0
tokens: dict[str, dict] = {}


class Login(BaseModel):
    email: str = Field(pattern=r"^[^@\s]+@[^@\s]+\.[^@\s]+$", max_length=200)
    password: str = Field(min_length=12, max_length=128)


def initialize():
    with db.begin() as conn:
        if not conn.execute(select(users).where(users.c.id == "local")).first():
            conn.execute(users.insert().values(id="local", role="admin", created=time.time()))
        for k, u, role, expiry in conn.execute(
            select(keys.c.hash, users.c.id, users.c.role, keys.c.expires).join(users)
        ):
            tokens[k] = dict(id=u, role=role, expires=expiry)


async def rate(scope, limit):
    global window
    now = int(time.time() // 60)
    if redis:
        key = f"ms:{now}:{scope}"
        total = await redis.incr(key)
        if total == 1:
            await redis.expire(key, 65)
    else:
        if window != now:
            counts.clear()
            window = now
        counts[scope] += 1
        total = counts[scope]
    if total > limit:
        raise Failure(429, "Minute quota exceeded")


def sha(value):
    return hashlib.sha256(value.encode()).hexdigest()


async def identity(req: Request):
    user: dict | None
    header = req.headers.get("authorization", "")
    if MODE == "demo":
        user = dict(id="visitor-" + sha(req.client.host if req.client else "shared")[:16], role="guest")
    elif header:
        user = tokens.get(sha(header.removeprefix("Bearer ")))
        if not user or user["expires"] < time.time():
            raise Failure(401, "Invalid or expired key")
    elif MODE == "private":
        raise Failure(401, "Sign in required")
    else:
        user = dict(id="local", role="admin")
    await rate(user["id"], 120 if user["role"] == "guest" else 3000)
    return user


async def admin(user=Depends(identity)):
    if MODE == "demo" or user["role"] != "admin":
        raise Failure(403, "Administrator access required")
    return user


def issue(user, session=False):
    secret = "ms_" + secrets.token_urlsafe(32)
    expiry = time.time() + (43200 if session else 90 * 86400)
    with db.begin() as conn:
        conn.execute(
            keys.insert().values(
                id=uuid4().hex,
                user=user["id"],
                hash=sha(secret),
                prefix=secret[:10],
                expires=expiry,
                session=session,
            )
        )
    tokens[sha(secret)] = dict(id=user["id"], role=user["role"], expires=expiry)
    return dict(token=secret, expires=expiry)


@router.post("/auth/register")
def register(payload: Login):
    if MODE == "demo" or os.getenv("REGISTRATION", "off") != "on":
        raise Failure(403, "Registration is closed")
    u = dict(
        id=uuid4().hex,
        email=payload.email.lower(),
        password=hasher.hash(payload.password),
        role="developer",
        created=time.time(),
    )
    try:
        with db.begin() as conn:
            conn.execute(users.insert().values(**u))
    except IntegrityError as exc:
        raise Failure(409, "Account already registered") from exc
    return issue(u, True)


@router.post("/auth/login")
def login(payload: Login):
    if MODE == "demo":
        raise Failure(403, "Login disabled on demo")
    with db.connect() as conn:
        u = conn.execute(select(users).where(users.c.email == payload.email.lower())).mappings().first()
    try:
        if u and hasher.verify(u["password"], payload.password):
            return issue(u, True)
    except VerificationError:
        pass
    raise Failure(401, "Invalid credentials")


@router.get("/auth/me")
async def me(user=Depends(identity)):
    return dict(**user, mode=MODE, registration=os.getenv("REGISTRATION") == "on" and MODE != "demo")


@router.post("/api-keys")
def create_key(user=Depends(identity)):
    if user["role"] == "guest":
        raise Failure(403, "Sign in required")
    return issue(user)


@router.get("/api-keys")
def list_keys(user=Depends(identity)):
    with db.connect() as conn:
        return [
            dict(r)
            for r in conn.execute(
                select(keys.c.id, keys.c.prefix, keys.c.expires).where(
                    keys.c.user == user["id"], keys.c.session.is_(False)
                )
            ).mappings()
        ]


@router.delete("/api-keys/{key}")
def revoke(key: str, user=Depends(identity)):
    with db.begin() as conn:
        val = conn.execute(
            keys.delete().where(keys.c.id == key, keys.c.user == user["id"]).returning(keys.c.hash)
        ).scalar()
    if not val:
        raise Failure(404, "Key not found")
    tokens.pop(val, None)
    return {"revoked": True}
