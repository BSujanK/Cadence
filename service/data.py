import io
import json
import logging
import os
import re
import secrets
import shutil
import socket
import subprocess
import sys
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

from botocore.exceptions import BotoCoreError, ClientError
from psycopg import OperationalError
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool

from . import queue, storage
from .coach import enrich
from .failures import Failure, message
from .text import ROOT

HOME = Path(os.environ.get("CADENCE_HOME", ROOT / "state")).resolve()
URL = os.environ.get("CADENCE_DATABASE_URL", "")
log = logging.getLogger("cadence")
SWEEP = 3
pool = None
store = None


def now():
    return int(time.time())


@contextmanager
def db(write=False, tenant=None):
    """One transaction. Row-level security shows only tenant's rows, and none without one."""
    with pool.connection() as conn:
        conn.read_only = not write
        with conn.transaction():
            if tenant:
                conn.execute(
                    "select set_config('cadence.tenant',%s,true)", (str(tenant),)
                )
            yield conn


def is_id(value):
    """Only the canonical form, since Postgres rejects some spellings Python accepts."""
    try:
        return str(uuid.UUID(value)) == value
    except ValueError:
        return False


def scratch(path):
    return (
        re.fullmatch("[0-9a-f]{32}", path.name)
        and path.is_dir()
        and not path.is_symlink()
        and (path / ".cadence").exists()
        and path.resolve().parent == HOME
    )


def init():
    global pool, store
    if not URL.startswith("postgresql://"):
        raise RuntimeError(
            "Set CADENCE_DATABASE_URL to the app role's postgresql:// URL."
        )
    HOME.mkdir(exist_ok=True, parents=True)
    if pool is None:
        pool = ConnectionPool(
            URL,
            min_size=1,
            max_size=16,
            kwargs={"row_factory": dict_row},
            check=ConnectionPool.check_connection,
            open=True,
        )
    store = storage.backend(HOME)
    with db() as c:
        c.execute("select 1")
    # service.lock allows one service per HOME, so scratch folders here are from a stopped run.
    for path in HOME.iterdir():
        if scratch(path):
            shutil.rmtree(path, ignore_errors=True)


def close():
    global pool
    if pool:
        pool.close()
        pool = None


def cleanup(target):
    uid, tenant, media = target["id"], target["tenant"], target["media"]
    if "multipart" in media:
        store.abort(media["upload"], media["multipart"])
    store.delete_prefix(f"{tenant}/{uid}/")
    folder = HOME / uid.hex
    if folder.exists():
        if folder.is_symlink() or folder.resolve().parent != HOME:
            raise ValueError()
        shutil.rmtree(folder)
    with db(True, tenant) as c:
        c.execute("delete from lessons where id=%s and state='deleting'", (uid,))


def drop_raw(target):
    store.delete(target["media"]["upload"])
    with db(True, target["tenant"]) as c:
        c.execute(
            "update lessons set media=media-'upload' where id=%s", (target["id"],)
        )


def sweep():
    try:
        with db(True) as c:
            targets = c.execute("select * from cadence_sweep()").fetchall()
    except OperationalError:
        log.warning("delete_pending")
        return
    for target in targets:
        try:
            (drop_raw if target["raw"] else cleanup)(target)
        except (OSError, ValueError, OperationalError, BotoCoreError, ClientError):
            log.warning("delete_pending")


@contextmanager
def scratch_folder():
    """A folder under HOME for media in transit, which init() also removes after a crash."""
    path = HOME / uuid.uuid4().hex
    path.mkdir()
    (path / ".cadence").touch()
    try:
        yield path
    finally:
        shutil.rmtree(path, ignore_errors=True)


def terminate(proc):
    # Killing only the analysis process leaves its ffmpeg child running on Windows.
    if sys.platform == "win32":
        subprocess.run(
            [
                os.path.join(
                    os.environ.get("SystemRoot", r"C:\Windows"),
                    "System32",
                    "taskkill.exe",
                ),
                "/T",
                "/F",
                "/PID",
                str(proc.pid),
            ],
            capture_output=True,
            check=False,
        )
    proc.kill()
    proc.wait(timeout=10)


def requeue(job):
    try:
        with db(True, job["tenant_id"]) as c:
            if queue.hold(c, job):
                c.execute(
                    "update lessons set state='queued',stage='Queued',progress=0,attempt=greatest(attempt-1,0) where id=%s and state='running'",
                    (job["lesson_id"],),
                )
                queue.release(c, job)
    except OperationalError:
        log.warning("requeue_deferred")


def abandon(job):
    """After the lease is lost: a deleted lesson's sweep may already be done, so remove what we wrote."""
    uid, tenant = job["lesson_id"], job["tenant_id"]
    with db(tenant=tenant) as c:
        r = c.execute("select state from lessons where id=%s", (uid,)).fetchone()
    if not r or r["state"] == "deleting":
        store.delete_prefix(f"{tenant}/{uid}/")


def heartbeat(job, done):
    """Renew the lease until done is set, so slow downloads and uploads keep the job."""
    while not done.wait(queue.RENEW):
        try:
            with db(True, job["tenant_id"]) as c:
                if not queue.renew(c, job):
                    return
        except OperationalError:
            log.warning("renew_deferred")
