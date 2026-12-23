import hashlib
import json
import subprocess
import threading
from urllib.parse import urlsplit
from urllib.request import url2pathname

import psycopg
import pytest

from service import data, main, signals
from tests.conftest import create, drop, migrate, on
from tests.test_pipeline import home, job, lesson, row  # noqa: F401
from tests.test_studio import client, insert, register, upload  # noqa: F401


def clip(path, source, seconds):
    subprocess.run(
        [
            signals.FF,
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            source,
            "-t",
            str(seconds),
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            str(path),
        ],
        check=True,
    )
    return path.read_bytes()


@pytest.mark.parametrize(
    "source,seconds,status,detail",
    [
        (
            "color=size=16x16:rate=1/30",
            6000,
            422,
            "This video is 1 h 40 min; the limit is 90 min.",
        ),
        (
            "color=size=4096x2304:rate=2",
            2,
            422,
            "This video is 4096 × 2304 pixels; the limit is 9 million pixels, about the size of a 4K video.",
        ),
    ],
)
def test_upload_over_a_limit_is_refused_before_queueing(
    client,  # noqa: F811
    admin,
    tmp_path,
    source,
    seconds,
    status,
    detail,
):
    register(client)
    body = clip(tmp_path / "big.mp4", source, seconds)
    r = upload(client, body, "over-the-limit-1")
    assert (r.status_code, r.json()["detail"]) == (status, detail)
    assert client.get("/api/lessons").json()["items"] == []
    assert not list(data.store.root.rglob("upload"))


def test_upload_that_cannot_be_read_is_refused(client):  # noqa: F811
    register(client)
    r = upload(client, b"\x00\x00\x00\x18ftypmp42" + bytes(64), "unreadable-video")
    assert r.status_code == 415
    assert r.json()["detail"].startswith("We could not read this video.")
    assert client.get("/api/lessons").json()["items"] == []


def presign(c, body):
    start = c.post("/api/uploads", json={"bytes": len(body), "type": "video/mp4"})
    part = start.json()["parts"][0]
    with open(url2pathname(urlsplit(part["url"]).path), "wb") as f:
        f.write(body)
    return start.json()["upload"], hashlib.md5(body).hexdigest()


def complete(c, uid, etag, key):
    return c.post(
        f"/api/uploads/{uid}/complete",
        headers={"Idempotency-Key": key},
        data={
            "profile": json.dumps(main.demo()["profile"]),
            "consent": "yes",
            "etags": json.dumps([{"n": 1, "etag": etag}]),
        },
    )


def test_presigned_upload_over_the_limit_is_discarded(client, admin, tmp_path):  # noqa: F811
    register(client)
    body = clip(tmp_path / "long.mp4", "color=size=16x16:rate=1/30", 6000)
    uid, etag = presign(client, body)
    r = complete(client, uid, etag, "presigned-too-long")
    assert r.status_code == 422
    assert r.json()["detail"] == "This video is 1 h 40 min; the limit is 90 min."
    state = admin.execute("select state from lessons where id=%s", (uid,)).fetchone()
    assert state["state"] == "deleting"


def test_a_queued_lesson_already_reports_its_length(client, tmp_path):  # noqa: F811
    register(client)
    body = clip(tmp_path / "short.mp4", "color=size=64x64:rate=5", 3)
    uid = upload(client, body, "short-upload-1").json()["id"]
    assert listed(client, uid)["duration"] == pytest.approx(3, abs=0.1)
    presigned, etag = presign(client, body)
    assert complete(client, presigned, etag, "short-upload-2").status_code == 202
    assert listed(client, presigned)["duration"] == pytest.approx(3, abs=0.1)


def test_failure_from_the_analysis_process_reaches_the_lesson(home):  # noqa: F811
    uid = lesson("running")
    data.process(job(uid), threading.Event())
    r = row(uid)
    assert r["state"] == "failed"
    assert r["stage"].startswith("We could not read this video.")
    assert job(uid)["error"] == "unreadable"


def test_analysis_that_runs_out_of_time_can_be_retried(home, monkeypatch):  # noqa: F811
    uid = lesson("running")

    def stuck(*args, **kwargs):
        raise TimeoutError

    monkeypatch.setattr(data.subprocess, "Popen", stuck)
    data.process(job(uid), threading.Event())
    assert row(uid)["stage"].startswith("Analyzing this video took too long")
    assert job(uid)["error"] == "TimeoutError"


def listed(c, uid):
    return next(e for e in c.get("/api/lessons").json()["items"] if e["id"] == uid)


@pytest.mark.parametrize(
    "reason,retryable",
    [("unreadable", False), ("no_signals", False), ("timeout", True), (None, True)],
)
def test_retry_is_offered_only_when_it_could_help(client, admin, reason, retryable):  # noqa: F811
    uid = insert(client)
    admin.execute(
        "update lessons set state='failed',failure=%s where id=%s", (reason, uid)
    )
    assert listed(client, uid)["retryable"] is retryable
    r = client.post(f"/api/lesson/{uid}/retry")
    assert r.status_code == (200 if retryable else 409)
    assert listed(client, uid)["state"] == ("queued" if retryable else "failed")


def test_lesson_flow_migration_goes_down_and_up(database):
    admin = database.env["CADENCE_ADMIN_URL"]
    name = create(admin)
    added = """select column_name from information_schema.columns
        where table_name='lessons' order by column_name"""
    try:
        url = on(admin, name)
        migrate(url, "0003")
        with psycopg.connect(url) as c:
            before = c.execute(added).fetchall()
        migrate(url)
        migrate(url, "0003", down=True)
        with psycopg.connect(url) as c:
            assert c.execute(added).fetchall() == before
        migrate(url)
    finally:
        drop(admin, name)
