import os
import time
from pathlib import Path

from sqlalchemy import (
    JSON,
    Boolean,
    Column,
    Float,
    ForeignKey,
    Integer,
    MetaData,
    String,
    Table,
    create_engine,
    select,
)

ROOT = Path(os.getenv("MODEL_DATA", ".data"))
ROOT.mkdir(exist_ok=True, parents=True)
db = create_engine(os.getenv("DATABASE_URL", f"sqlite:///{ROOT}/registry.db"), pool_pre_ping=True)
schema = MetaData()
users = Table(
    "users",
    schema,
    Column("id", String, primary_key=True),
    Column("email", String, unique=True),
    Column("password", String),
    Column("role", String),
    Column("created", Float),
)
keys = Table(
    "api_keys",
    schema,
    Column("id", String, primary_key=True),
    Column("user", ForeignKey("users.id")),
    Column("prefix", String),
    Column("hash", String, unique=True),
    Column("expires", Float),
    Column("session", Boolean),
)
models = Table(
    "models",
    schema,
    Column("id", String, primary_key=True),
    Column("owner", String),
    Column("description", String),
)
prediction_keys = Table(
    "prediction_keys",
    schema,
    Column("key", ForeignKey("api_keys.id", ondelete="CASCADE"), primary_key=True),
    Column("model", String, nullable=False),
)
versions = Table(
    "versions",
    schema,
    Column("model", ForeignKey("models.id"), primary_key=True),
    Column("version", Integer, primary_key=True),
    Column("active", Boolean),
    Column("manifest", JSON),
)
jobs = Table(
    "benchmarks",
    schema,
    Column("id", String, primary_key=True),
    Column("owner", String),
    Column("report", JSON),
)
profiles = Table(
    "profiles",
    schema,
    Column("id", String, primary_key=True),
    Column("model", String),
    Column("report", JSON),
)
predictors = Table("predictors", schema, Column("id", String, primary_key=True), Column("metrics", JSON))
settings = Table("settings", schema, Column("name", String, primary_key=True), Column("config", JSON))
events = Table(
    "model_events",
    schema,
    Column("id", Integer, primary_key=True),
    Column("model", String, index=True),
    Column("version", Integer),
    Column("state", String),
    Column("at", Float),
    Column("actor", String),
)
pending = Table(
    "pending_jobs",
    schema,
    Column("id", String, primary_key=True),
    Column("kind", String),
    Column("payload", JSON),
)


def transition(conn, name, version, actor, *states):
    conn.execute(
        events.insert(),
        [
            dict(model=name, version=version, state=state, at=time.time(), actor=actor)
            for state in states
        ],
    )


def all_rows(table):
    with db.connect() as conn:
        return [dict(r) for r in conn.execute(select(table)).mappings()]


def save_version(m, new):
    with db.begin() as conn:
        if new:
            conn.execute(
                models.insert().values(id=m["id"], owner=m["owner"], description=m["description"])
            )
        for version in conn.execute(
            select(versions.c.version).where(versions.c.model == m["id"], versions.c.active)
        ).scalars():
            transition(conn, m["id"], version, m["owner"], "Inactive")
        conn.execute(versions.update().where(versions.c.model == m["id"]).values(active=False))
        conn.execute(
            versions.insert().values(model=m["id"], version=m["version"], active=True, manifest=m)
        )
        transition(conn, m["id"], m["version"], m["owner"], "Registered", "Ready", "Active")
