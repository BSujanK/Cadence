import os
import secrets
from pathlib import Path
from types import SimpleNamespace
from urllib.parse import urlsplit

import psycopg
import pytest
from alembic import command
from alembic.config import Config
from psycopg import sql
from psycopg.rows import dict_row

from service import data

ROOT = Path(__file__).resolve().parent.parent
TABLES = "tenants,users,sessions,lessons,jobs,stage_results,replies,votes,explanations,rooms,audit"


def settings():
    """The environment, with values it lacks taken from .env (see .env.example)."""
    env = dict(os.environ)
    path = ROOT / ".env"
    if path.is_file():
        for line in path.read_text(encoding="utf8").splitlines():
            name, sep, value = line.partition("=")
            if sep and not name.startswith("#"):
                env.setdefault(name.strip(), value.strip())
    return env


def on(url, name):
    return urlsplit(url)._replace(path="/" + name).geturl()


def migrate(url, target="head", down=False):
    cfg = Config(str(ROOT / "service/db/alembic.ini"))
    cfg.set_main_option("sqlalchemy.url", url.replace("%", "%%"))
    (command.downgrade if down else command.upgrade)(cfg, target)


def create(admin):
    name = "cadence_test_" + secrets.token_hex(4)
    with psycopg.connect(admin, autocommit=True) as c:
        c.execute(sql.SQL("create database {}").format(sql.Identifier(name)))
    return name


def drop(admin, name):
    with psycopg.connect(admin, autocommit=True) as c:
        c.execute(sql.SQL("drop database {} with (force)").format(sql.Identifier(name)))


@pytest.fixture(scope="session")
def database():
    """A migrated, throwaway database on the dev server from docker-compose.yml."""
    env = settings()
    if "CADENCE_ADMIN_URL" not in env or "CADENCE_DATABASE_URL" not in env:
        pytest.fail("Copy .env.example to .env and run docker compose up -d.")
    admin = env["CADENCE_ADMIN_URL"]
    name = create(admin)
    with pytest.MonkeyPatch.context() as mp:
        # Tests keep objects in a temporary folder, never in the dev bucket.
        mp.setenv("CADENCE_STORAGE", "local")
        mp.setattr(data, "URL", on(env["CADENCE_DATABASE_URL"], name))
        try:
            migrate(on(admin, name))
            yield SimpleNamespace(admin=on(admin, name), app=data.URL, env=env)
        finally:
            data.close()
            drop(admin, name)


@pytest.fixture
def clean(database):
    with psycopg.connect(database.admin, autocommit=True) as c:
        c.execute(f"truncate {TABLES} restart identity cascade")
    return database


@pytest.fixture
def admin(clean):
    """The table owner, which row-level security does not apply to."""
    with psycopg.connect(clean.admin, autocommit=True, row_factory=dict_row) as c:
        yield c
