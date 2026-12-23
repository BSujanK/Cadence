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


def holding(job):
    with db(True, job["tenant_id"]) as c:
        return queue.hold(c, job)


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


def reported(home):
    """The reason the analysis process left behind, if it lived long enough to write one."""
    try:
        return Failure(**json.loads((home / "failure").read_text(encoding="utf8")))
    except FileNotFoundError:
        return Failure()


def process(job, stop):
    uid, tenant = job["lesson_id"], job["tenant_id"]
    home = HOME / uid.hex
    prefix = f"{tenant}/{uid}/"
    started = time.monotonic()
    proc = None
    settled = threading.Event()
    threading.Thread(target=heartbeat, args=(job, settled), daemon=True).start()
    try:
        with db(tenant=tenant) as c:
            row = c.execute(
                "select profile,media from lessons where id=%s", (uid,)
            ).fetchone()
            done = c.execute(
                "select output_key from stage_results where lesson_id=%s and stage='analyze'",
                (uid,),
            ).fetchone()
        if not row:
            return
        profile = row["profile"]
        # A retried job reuses a finished stage; only its stage_results row marks it done.
        if done:
            result = json.loads(store.read(done["output_key"]))
        else:
            home.mkdir(exist_ok=True)
            (home / ".cadence").touch()
            store.get(row["media"]["upload"], home / "input")
            with open(home / "stages", "w", encoding="utf8") as stdout:
                proc = subprocess.Popen(
                    [
                        sys.executable,
                        "-u",
                        "-m",
                        "service.signals",
                        str(home),
                        profile["region"],
                    ],
                    stdout=stdout,
                    stderr=subprocess.DEVNULL,
                    stdin=subprocess.PIPE,
                    cwd=ROOT,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
                terms = [
                    line.partition("=")[0].strip()
                    for line in profile.get("glossary", "").splitlines()
                ]
                hints = " ".join(terms)[:300].encode("utf8")[:900]
                proc.stdin.write(hints)
                proc.stdin.close()
                last = None
                swept = started
                while proc.poll() is None:
                    if stop.wait(0.65):
                        requeue(job)
                        return
                    if time.monotonic() - started > 12 * 3600:
                        raise TimeoutError()
                    lines = (home / "stages").read_text().splitlines()
                    current = lines[-1] if lines else None
                    with db(tenant=tenant) as c:
                        if not c.execute(
                            "select 1 from jobs j join lessons l on l.id=j.lesson_id where j.id=%s and j.worker=%s and j.state='running' and j.lease_until>now() and l.state='running'",
                            (job["id"], job["worker"]),
                        ).fetchone():
                            return
                    if time.monotonic() - swept >= SWEEP:
                        sweep()
                        swept = time.monotonic()
                    if current and current != last:
                        try:
                            stage, n = json.loads(current)
                        except ValueError:
                            continue
                        with db(True, tenant) as c:
                            if queue.hold(c, job):
                                c.execute(
                                    "update lessons set progress=%s,stage=%s where id=%s and state='running'",
                                    (n, stage, uid),
                                )
                        last = current
            if proc.returncode:
                raise reported(home)
            result = json.loads((home / "result.tmp").read_text(encoding="utf8"))
            play, output = prefix + "play.mp4", prefix + "stages/analyze.json"
            if not holding(job):
                return abandon(job)
            with open(home / "play.mp4", "rb") as f:
                store.put(play, f)
            store.put(output, io.BytesIO(json.dumps(result).encode("utf8")))
            with db(True, tenant) as c:
                kept = queue.hold(c, job)
                if kept:
                    c.execute(
                        "insert into stage_results(lesson_id,tenant_id,stage,model,output_key,duration_ms) values(%s,%s,'analyze',%s,%s,%s) on conflict do nothing",
                        (
                            uid,
                            tenant,
                            result.get("speech", {}).get("model", ""),
                            output,
                            int(1000 * (time.monotonic() - started)),
                        ),
                    )
                    c.execute(
                        "update lessons set media=media||%s where id=%s",
                        (Jsonb({"play": play}), uid),
                    )
            if not kept:
                return abandon(job)
        report = enrich(result, profile)
        with db(True, tenant) as c:
            kept = queue.hold(c, job)
            if kept:
                c.execute(
                    "update lessons set report=%s,progress=100,state='ready',stage='Ready' where id=%s and state='running'",
                    (Jsonb(report), uid),
                )
                queue.finish(c, job, "done")
        if not kept:
            return abandon(job)
        log.info(
            "analysis_complete elapsed=%.2f alerts=%d",
            time.monotonic() - started,
            len(report["alerts"]),
        )
    except Exception as e:  # noqa: BLE001 - persist failure without leaking recording details
        if isinstance(e, Failure):
            failure = e
        else:
            failure = Failure("timeout" if isinstance(e, TimeoutError) else "unknown")
        log.warning(
            "analysis_error type=%s reason=%s", type(e).__name__, failure.reason
        )
        for tries in range(3):
            try:
                with db(True, tenant) as c:
                    if queue.hold(c, job):
                        c.execute(
                            "update lessons set state='failed',stage=%s,failure=%s where id=%s and state='running'",
                            (message(failure), failure.reason, uid),
                        )
                        queue.finish(
                            c,
                            job,
                            "failed",
                            e.reason if isinstance(e, Failure) else type(e).__name__,
                        )
                break
            except OperationalError:
                if tries == 2:
                    raise
                time.sleep(1)
    finally:
        settled.set()
        if proc and proc.poll() is None:
            terminate(proc)
        shutil.rmtree(home, ignore_errors=True)


def worker(stop):
    me = f"{socket.gethostname()}:{os.getpid()}:{secrets.token_hex(3)}"
    while not stop.is_set():
        try:
            sweep()
            with db(True) as c:
                job = queue.claim(c, me)
            if job:
                process(job, stop)
            else:
                stop.wait(1)
        except Exception:  # noqa: BLE001 - isolate failures across native inference and worker boundaries
            log.error("worker_failure")
            stop.wait(2)
