"""Database helpers."""

from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine

from src.utils.config import PROJECT_ROOT, settings


def get_engine(url: str | None = None) -> Engine:
    return create_engine(url or settings.sqlalchemy_url, pool_pre_ping=True)


@contextmanager
def engine_connect(url: str | None = None):
    engine = get_engine(url)
    with engine.begin() as conn:
        yield conn


def run_sql_file(engine: Engine, relative_path: str) -> None:
    path = PROJECT_ROOT / relative_path
    sql = path.read_text(encoding="utf-8")
    with engine.begin() as conn:
        conn.execute(text(sql))


def apply_schema(engine: Engine | None = None) -> None:
    eng = engine or get_engine()
    for script in ("sql/schema.sql", "sql/layers.sql"):
        run_sql_file(eng, script)


def sql_dir() -> Path:
    return PROJECT_ROOT / "sql"
