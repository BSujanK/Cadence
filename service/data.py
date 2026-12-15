import json
import logging
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

from .coach import enrich
from .text import ROOT

HOME = Path(os.environ.get("CADENCE_HOME", ROOT / "state")).resolve()
log = logging.getLogger("cadence")
SWEEP = 3


def now():
    return int(time.time())


@contextmanager
def db(write=False):
    conn = sqlite3.connect(HOME / "store.sqlite", timeout=12, isolation_level=None)
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("pragma foreign_keys=ON")
        conn.execute("begin immediate" if write else "begin")
        yield conn
        conn.commit()
    except BaseException:
        conn.rollback()
        raise
    finally:
        conn.close()


def init():
    HOME.mkdir(exist_ok=True, parents=True)
    with db(True) as c:
        c.executescript("""
        PRAGMA journal_mode=WAL;
        CREATE TABLE IF NOT EXISTS teachers(id TEXT PRIMARY KEY,name TEXT NOT NULL UNIQUE COLLATE NOCASE,hashed TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS sessions(digest TEXT PRIMARY KEY,owner TEXT NOT NULL REFERENCES teachers(id) ON DELETE CASCADE,expires INTEGER NOT NULL);
        CREATE TABLE IF NOT EXISTS lessons(id TEXT PRIMARY KEY,owner TEXT NOT NULL REFERENCES teachers(id),request TEXT NOT NULL,
          created INTEGER NOT NULL,state TEXT NOT NULL CHECK(state IN ('queued','running','ready','failed','deleting')),
          progress INTEGER NOT NULL DEFAULT 0 CHECK(progress between 0 and 100), stage TEXT NOT NULL,profile TEXT NOT NULL,report TEXT,
          rev INTEGER NOT NULL DEFAULT 1,attempt INTEGER NOT NULL DEFAULT 0, UNIQUE(owner,request));
        CREATE INDEX IF NOT EXISTS owner_created ON lessons(owner,created DESC);
        CREATE TABLE IF NOT EXISTS replies(lesson TEXT NOT NULL REFERENCES lessons(id) ON DELETE CASCADE,id TEXT NOT NULL,
          body TEXT NOT NULL,PRIMARY KEY(lesson,id));
        CREATE TABLE IF NOT EXISTS votes(lesson TEXT NOT NULL REFERENCES lessons(id) ON DELETE CASCADE,
          item TEXT NOT NULL,kind TEXT NOT NULL,value INTEGER NOT NULL CHECK(value IN (-1,1)),PRIMARY KEY(lesson,item));
        CREATE TABLE IF NOT EXISTS explanations(
          lesson TEXT NOT NULL REFERENCES lessons(id) ON DELETE CASCADE,
          position INTEGER NOT NULL, body TEXT NOT NULL, PRIMARY KEY(lesson,position));
        PRAGMA user_version=2;
        """)
        c.execute(
            "update lessons set state=case when attempt>=3 then 'failed' else 'queued' end,stage='Interrupted',progress=0 where state='running'"
        )
        c.execute("delete from sessions where expires<=?", (now(),))
        ids = {r[0] for r in c.execute("select id from lessons")}
    for path in HOME.iterdir():
        if (
            path.name not in ids
            and re.fullmatch("[0-9a-f]{32}", path.name)
            and path.is_dir()
            and not path.is_symlink()
            and (path / ".cadence").exists()
            and path.resolve().parent == HOME
        ):
            shutil.rmtree(path, ignore_errors=True)


def cleanup(uid):
    if not re.fullmatch("[0-9a-f]{32}", uid):
        raise ValueError()
    folder = HOME / uid
    if folder.exists():
        if folder.is_symlink() or folder.resolve().parent != HOME:
            raise ValueError()
        shutil.rmtree(folder)
    with db(True) as c:
        c.execute("delete from lessons where id=? and state='deleting'", (uid,))


def sweep():
    with db() as c:
        deleting = [
            r[0] for r in c.execute("select id from lessons where state='deleting'")
        ]
    for uid in deleting:
        try:
            cleanup(uid)
        except (OSError, ValueError, sqlite3.OperationalError):
            log.warning("delete_pending")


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


def process(row, stop):
    uid = row["id"]
    home = HOME / uid
    profile = json.loads(row["profile"])
    started = time.monotonic()
    swept = started
    proc = None
    try:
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
            while proc.poll() is None:
                if stop.wait(0.65):
                    try:
                        with db(True) as c:
                            c.execute(
                                "update lessons set state='queued',stage='Queued',progress=0,attempt=max(attempt-1,0) where id=? and state='running'",
                                (uid,),
                            )
                    except sqlite3.OperationalError:
                        log.warning("requeue_deferred")
                    return
                if time.monotonic() - started > 12 * 3600:
                    raise TimeoutError()
                lines = (home / "stages").read_text().splitlines()
                current = lines[-1] if lines else None
                with db() as c:
                    if not c.execute(
                        "select 1 from lessons where id=? and state='running'", (uid,)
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
                    with db(True) as c:
                        c.execute(
                            "update lessons set progress=?,stage=? where id=? and state='running'",
                            (n, stage, uid),
                        )
                    last = current
        if proc.returncode:
            raise RuntimeError()
        report = json.loads((home / "result.tmp").read_text(encoding="utf8"))
        report = enrich(report, profile)
        with db(True) as c:
            c.execute(
                "update lessons set report=?,progress=100,state='ready',stage='Ready' where id=? and state='running'",
                (json.dumps(report), uid),
            )
        (home / "input").unlink(missing_ok=True)
        log.info(
            "analysis_complete elapsed=%.2f alerts=%d",
            time.monotonic() - started,
            len(report["alerts"]),
        )
    except Exception as e:  # noqa: BLE001 - persist failure without leaking recording details
        log.warning("analysis_error type=%s", type(e).__name__)
        for tries in range(3):
            try:
                with db(True) as c:
                    c.execute(
                        "update lessons set state='failed',stage='We could not finish. Check that the video plays, then try again.' where id=? and state='running'",
                        (uid,),
                    )
                break
            except sqlite3.OperationalError:
                if tries == 2:
                    raise
                time.sleep(1)
    finally:
        if proc and proc.poll() is None:
            terminate(proc)
        (home / "result.tmp").unlink(missing_ok=True)


def worker(stop):
    while not stop.is_set():
        try:
            sweep()
            with db(True) as c:
                row = c.execute(
                    "select * from lessons where state='queued' order by created,id limit 1"
                ).fetchone()
                if row:
                    c.execute(
                        "update lessons set state='running',stage='Starting',attempt=attempt+1 where id=?",
                        (row["id"],),
                    )
            if row:
                process(row, stop)
            else:
                stop.wait(1)
        except Exception:  # noqa: BLE001 - isolate failures across native inference and worker boundaries
            log.error("worker_failure")
            stop.wait(2)
