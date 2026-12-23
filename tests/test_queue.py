import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from pathlib import Path

from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from psycopg_pool import ConnectionPool

from service import data, main, queue
from service.text import ROOT
from tests.test_pipeline import TENANT, Child, home, job, lesson, row  # noqa: F401

RESULT = json.loads((ROOT / "assets/example.json").read_text())


def analyzable(uid, admin):
    admin.execute(
        "update lessons set profile=%s where id=%s",
        (Jsonb(main.demo()["profile"]), uid),
    )


def finishing_child(monkeypatch):
    """The analysis subprocess, replaced by one that has already written its output."""
    runs = []

    def run(argv, **kwargs):
        folder = Path(argv[4])
        (folder / "result.tmp").write_text(json.dumps(RESULT), encoding="utf8")
        (folder / "play.mp4").write_bytes(b"play")
        runs.append(folder)
        child = Child()
        child.returncode = 0
        return child

    monkeypatch.setattr(data.subprocess, "Popen", run)
    return runs


def stages(admin, uid):
    return admin.execute(
        "select count(*) n from stage_results where lesson_id=%s", (uid,)
    ).fetchone()["n"]


def expire(admin, uid):
    admin.execute(
        "update jobs set lease_until=now()-interval '1 second' where lesson_id=%s",
        (uid,),
    )


def test_concurrent_claims_never_share_a_job(home):  # noqa: F811
    uids = [lesson("queued") for _ in range(20)]
    with data.db(True, TENANT) as c:
        for uid in uids:
            queue.enqueue(c, TENANT, uid)
    start = threading.Barrier(8)

    def claimer(n):
        start.wait()
        got = []
        while True:
            with data.db(True) as c:
                claimed = queue.claim(c, f"worker-{n}")
            if not claimed:
                return got
            got.append((claimed["id"], claimed["worker"]))

    with ThreadPoolExecutor(8) as pool:
        claims = [x for got in pool.map(claimer, range(8)) for x in got]
    assert len(claims) == len({i for i, _ in claims}) == 20
    with data.db(tenant=TENANT) as c:
        held = {
            r["id"]: r["worker"]
            for r in c.execute("select id,worker from jobs where state='running'")
        }
    assert held == dict(claims)


def test_stale_worker_cannot_write_after_another_claims_its_job(
    home,  # noqa: F811
    admin,
    monkeypatch,
):
    uid = lesson("running")
    analyzable(uid, admin)
    stale = job(uid)
    expire(admin, uid)
    with data.db(True) as c:
        fresh = queue.claim(c, "second")
    assert (fresh["id"], fresh["attempt"]) == (stale["id"], 2)
    finishing_child(monkeypatch)
    data.process(stale, threading.Event())
    assert row(uid)["state"] == "running" and stages(admin, uid) == 0
    data.process(fresh, threading.Event())
    assert row(uid)["state"] == "ready" and stages(admin, uid) == 1
    assert job(uid)["state"] == "done"


def test_rerunning_a_finished_analysis_changes_nothing(home, admin, monkeypatch):  # noqa: F811
    uid = lesson("running")
    analyzable(uid, admin)
    runs = finishing_child(monkeypatch)
    data.process(job(uid), threading.Event())
    first = row(uid)
    objects = sorted(p for p in data.store.root.rglob("*") if p.is_file())
    assert first["state"] == "ready" and len(runs) == 1
    admin.execute("update lessons set state='queued' where id=%s", (uid,))
    with data.db(True, TENANT) as c:
        queue.enqueue(c, TENANT, uid)
    with data.db(True) as c:
        queue.claim(c, "again")
    data.process(job(uid), threading.Event())
    again = row(uid)
    assert again["state"] == "ready" and len(runs) == 1
    assert again["report"] == first["report"] and again["media"] == first["media"]
    assert stages(admin, uid) == 1
    assert sorted(p for p in data.store.root.rglob("*") if p.is_file()) == objects


CLAIM_AND_HANG = """
import sys, time
from datetime import timedelta
from service import data, queue
queue.LEASE = timedelta(seconds=float(sys.argv[1]))
data.init()
with data.db(True) as c:
    print(queue.claim(c, "doomed")["id"], flush=True)
time.sleep(600)
"""


def test_job_of_a_killed_worker_is_reclaimed_after_its_lease(home, clean):  # noqa: F811
    uid = lesson("queued")
    with data.db(True, TENANT) as c:
        queue.enqueue(c, TENANT, uid)
    env = {
        **os.environ,
        "CADENCE_DATABASE_URL": clean.app,
        "CADENCE_HOME": str(home),
        "CADENCE_STORAGE": "local",
    }
    proc = subprocess.Popen(
        [sys.executable, "-c", CLAIM_AND_HANG, "4"],
        cwd=ROOT,
        env=env,
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        claimed = int(proc.stdout.readline())
    finally:
        proc.kill()
        proc.wait(10)
        proc.stdout.close()
    with data.db(True) as c:
        assert queue.claim(c, "survivor") is None
    reclaimed = None
    for _ in range(40):
        with data.db(True) as c:
            reclaimed = queue.claim(c, "survivor")
        if reclaimed:
            break
        time.sleep(0.25)
    assert (reclaimed["id"], reclaimed["attempt"]) == (claimed, 2)
    assert (row(uid)["state"], row(uid)["attempt"]) == ("running", 2)


def test_job_that_lost_its_last_lease_fails_the_lesson(home, admin):  # noqa: F811
    uid = lesson("running", attempt=queue.ATTEMPTS)
    expire(admin, uid)
    with data.db(True) as c:
        assert queue.claim(c, "next") is None
    assert job(uid)["state"] == "failed"
    assert (row(uid)["state"], row(uid)["stage"]) == ("failed", queue.FAILED)


def test_lease_is_kept_while_the_upload_downloads(home, admin, monkeypatch):  # noqa: F811
    monkeypatch.setattr(queue, "LEASE", timedelta(seconds=1))
    monkeypatch.setattr(queue, "RENEW", 0.2)
    uid = lesson("running")
    analyzable(uid, admin)
    finishing_child(monkeypatch)
    get = data.store.get

    def slow(key, path):
        time.sleep(2)
        get(key, path)

    monkeypatch.setattr(data.store, "get", slow)
    data.process(job(uid), threading.Event())
    assert (row(uid)["state"], job(uid)["state"]) == ("ready", "done")


def test_tenant_setting_ends_with_its_transaction(home, monkeypatch):  # noqa: F811
    """One pooled connection, so the second transaction reuses the first one's session."""
    uid = lesson("queued")
    with ConnectionPool(
        data.URL, min_size=1, max_size=1, kwargs={"row_factory": dict_row}
    ) as single:
        monkeypatch.setattr(data, "pool", single)
        with data.db(tenant=TENANT) as c:
            assert c.execute("select id from lessons").fetchone()["id"] == uid
        with data.db() as c:
            assert c.execute("select count(*) n from lessons").fetchone()["n"] == 0
