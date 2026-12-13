import os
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


def all_rows(table):
    with db.connect() as conn:
        return [dict(r) for r in conn.execute(select(table)).mappings()]


def save_version(m, new):
    with db.begin() as conn:
        if new:
            conn.execute(
                models.insert().values(id=m["id"], owner=m["owner"], description=m["description"])
            )
        conn.execute(versions.update().where(versions.c.model == m["id"]).values(active=False))
        conn.execute(
            versions.insert().values(model=m["id"], version=m["version"], active=True, manifest=m)
        )
