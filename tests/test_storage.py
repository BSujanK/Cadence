import hashlib
import io
import json
import secrets
import threading
from urllib.parse import urlsplit
from urllib.request import url2pathname

import httpx
import pytest
from fastapi.testclient import TestClient
from psycopg.types.json import Jsonb

from service import data, main, storage
from tests.conftest import settings
from tests.test_pipeline import OWNER, TENANT, home, job, lesson, row  # noqa: F401
from tests.test_queue import analyzable, finishing_child
from tests.test_studio import register

VIDEO = b"\x00\x00\x00\x18ftypmp42" + bytes(range(28))


def age(admin, hours):
    """Move every job and lesson timestamp back, since the sweeper reads the database clock."""
    step = f"{hours} hours"
    admin.execute("update jobs set updated=updated-%s::interval", (step,))
    admin.execute("update lessons set created=created-%s::interval", (step,))


def objects(prefix):
    return sorted(
        p.relative_to(data.store.root).as_posix()
        for p in data.store.root.rglob("*")
        if p.is_file() and p.relative_to(data.store.root).as_posix().startswith(prefix)
    )


def test_sweeper_removes_a_deleted_lesson_with_its_rows_and_objects(home, admin):  # noqa: F811
    uid = lesson("deleting")
    prefix = f"{TENANT}/{uid}/"
    data.store.put(prefix + "play.mp4", io.BytesIO(b"play"))
    with data.db(True, TENANT) as c:
        c.execute(
            "insert into replies(lesson_id,tenant_id,id,body) values(%s,%s,'reply-1','{}')",
            (uid, TENANT),
        )
    data.sweep()
    assert row(uid) is None and objects(prefix) == []
    assert not admin.execute(
        "select 1 from replies where lesson_id=%s", (uid,)
    ).fetchone()


def test_raw_upload_is_kept_only_for_the_tenant_retention_window(
    home,  # noqa: F811
    admin,
    monkeypatch,
):
    uid = lesson("running")
    analyzable(uid, admin)
    finishing_child(monkeypatch)
    data.process(job(uid), threading.Event())
    raw = f"{TENANT}/{uid}/upload"
    age(admin, 23.9)
    data.sweep()
    assert data.store.size(raw) is not None
    age(admin, 0.2)
    data.sweep()
    media = row(uid)["media"]
    assert data.store.size(raw) is None and "upload" not in media
    assert data.store.size(media["play"]) is not None and row(uid)["state"] == "ready"


def test_unfinished_upload_is_removed_after_a_day(home, admin):  # noqa: F811
    with data.db(True, TENANT) as c:
        uid = c.execute(
            "insert into lessons(id,tenant_id,owner_id,state,stage) values(gen_random_uuid(),%s,%s,'uploading','Uploading') returning id",
            (TENANT, OWNER),
        ).fetchone()["id"]
        raw = f"{TENANT}/{uid}/upload"
        upload, _ = data.store.start(raw, 100, 50, "video/mp4")
        c.execute(
            "update lessons set media=%s where id=%s",
            (Jsonb({"upload": raw, "multipart": upload}), uid),
        )
    age(admin, 23.9)
    data.sweep()
    assert row(uid)["state"] == "uploading"
    age(admin, 0.2)
    data.sweep()
    assert row(uid) is None and not data.store.parts(upload).exists()


@pytest.fixture
def studio(clean, tmp_path, monkeypatch):
    """The app with small parts and no worker, so queued lessons stay queued."""
    monkeypatch.setattr(data, "HOME", tmp_path)
    monkeypatch.setattr(data, "worker", lambda stop: stop.wait())
    monkeypatch.setattr(main, "PART", 16)
    # VIDEO is only a container header. test_lesson_flow covers the check of real media.
    monkeypatch.setattr(main, "measure", lambda path: 42.0)
    main.attempts.clear()
    main.failures.clear()
    with TestClient(main.app, headers={"X-Cadence": "studio"}) as c:
        yield c


def send(c, body, declared=None):
    size = declared or len(body)
    r = c.post("/api/uploads", json={"bytes": size, "type": "video/mp4"})
    assert r.status_code == 200
    start = r.json()
    etags = []
    for part in start["parts"]:
        n = part["n"]
        chunk = body[(n - 1) * start["part_size"] : n * start["part_size"]]
        path = url2pathname(urlsplit(part["url"]).path)
        with open(path, "wb") as f:
            f.write(chunk)
        etags.append({"n": n, "etag": hashlib.md5(chunk).hexdigest()})
    return start["upload"], etags


def complete(c, upload, etags, key):
    return c.post(
        f"/api/uploads/{upload}/complete",
        headers={"Idempotency-Key": key},
        data={
            "profile": json.dumps(main.demo()["profile"]),
            "consent": "yes",
            "etags": json.dumps(etags),
        },
    )


def test_presigned_upload_queues_the_lesson_once(studio, admin):
    register(studio)
    upload, etags = send(studio, VIDEO)
    assert len(etags) == 3
    first = complete(studio, upload, etags, "presigned-upload-1")
    assert first.status_code == 202 and first.json() == {"id": upload}
    assert complete(studio, upload, etags, "presigned-upload-1").json() == {
        "id": upload
    }
    lessons = studio.get("/api/lessons").json()["items"]
    assert [(e["id"], e["state"]) for e in lessons] == [(upload, "queued")]
    jobs = admin.execute(
        "select state from jobs where lesson_id=%s", (upload,)
    ).fetchall()
    assert jobs == [{"state": "queued"}]
    media = admin.execute(
        "select media from lessons where id=%s", (upload,)
    ).fetchone()["media"]
    assert "multipart" not in media
    assert data.store.read(media["upload"]) == VIDEO


def test_presigned_upload_with_a_wrong_part_is_refused(studio):
    register(studio)
    upload, etags = send(studio, VIDEO)
    etags[1]["etag"] = "0" * 32
    r = complete(studio, upload, etags, "presigned-upload-2")
    assert r.status_code == 400
    assert studio.get("/api/lessons").json()["items"] == []


def test_presigned_upload_that_is_not_a_video_is_discarded(studio, admin):
    register(studio)
    upload, etags = send(studio, b"not a video at all, only text")
    r = complete(studio, upload, etags, "presigned-upload-3")
    assert r.status_code == 415 and r.json()["detail"] == "Use MP4, MOV or WebM."
    assert (
        admin.execute("select state from lessons where id=%s", (upload,)).fetchone()[
            "state"
        ]
        == "deleting"
    )


def test_aborted_upload_is_cleaned_up(studio, admin):
    register(studio)
    upload, _ = send(studio, VIDEO)
    multipart = admin.execute(
        "select media->>'multipart' m from lessons where id=%s", (upload,)
    ).fetchone()["m"]
    assert studio.delete(f"/api/uploads/{upload}").json() == {"queued": True}
    assert not data.store.parts(multipart).exists()
    assert studio.delete(f"/api/uploads/{upload}").status_code == 404
    data.sweep()
    assert not admin.execute("select 1 from lessons where id=%s", (upload,)).fetchone()


def test_presigned_upload_of_another_size_is_discarded(studio, admin):
    register(studio)
    upload, etags = send(studio, VIDEO, declared=len(VIDEO) + 16)
    r = complete(studio, upload, etags, "presigned-upload-4")
    assert r.status_code == 400
    state = admin.execute("select state from lessons where id=%s", (upload,))
    assert state.fetchone()["state"] == "deleting"


def test_unfinished_uploads_are_capped_per_owner(studio):
    register(studio)
    for _ in range(3):
        send(studio, VIDEO)
    r = studio.post("/api/uploads", json={"bytes": 100, "type": "video/mp4"})
    assert r.status_code == 429 and r.json()["detail"].startswith("Three of your")


def test_failed_multipart_start_leaves_a_row_for_the_sweeper(
    studio, admin, monkeypatch
):
    register(studio)

    def unavailable(*args):
        raise OSError

    monkeypatch.setattr(data.store, "start", unavailable)
    with pytest.raises(OSError):
        studio.post("/api/uploads", json={"bytes": 100, "type": "video/mp4"})
    [lesson] = admin.execute("select id,state from lessons").fetchall()
    assert lesson["state"] == "deleting"
    data.sweep()
    assert not admin.execute("select 1 from lessons").fetchone()


@pytest.fixture
def bucket(monkeypatch):
    env = settings()
    for name in ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY"):
        monkeypatch.setenv(name, env[name])
    return storage.S3(
        env.get("CADENCE_S3_BUCKET", "cadence"),
        env["CADENCE_S3_ENDPOINT"],
        env.get("CADENCE_S3_REGION", "us-east-1"),
    )


def test_s3_part_urls_refuse_more_bytes_than_declared(bucket):
    key = "test-" + secrets.token_hex(4) + "/upload"
    upload, [(_, url)] = bucket.start(key, 100, 5 * 1024**2, "video/mp4")
    try:
        r = httpx.put(url, content=VIDEO + secrets.token_bytes(1024**2), timeout=60)
        assert r.status_code == 403
        assert (
            httpx.put(url, content=VIDEO * 2 + bytes(20), timeout=60).status_code == 200
        )
    finally:
        bucket.abort(key, upload)


def test_s3_backend_round_trips_a_presigned_multipart_upload(bucket):
    store = bucket
    prefix = "test-" + secrets.token_hex(4) + "/"
    key = prefix + "upload"
    # S3 parts other than the last must be at least 5 MiB.
    body = VIDEO + secrets.token_bytes(5 * 1024**2)
    size = 5 * 1024**2
    upload, parts = store.start(key, len(body), size, "video/mp4")
    try:
        etags = []
        for n, url in parts:
            r = httpx.put(url, content=body[(n - 1) * size : n * size], timeout=60)
            assert r.status_code == 200
            etags.append((n, r.headers["ETag"]))
        with pytest.raises(storage.Rejected):
            store.finish(key, upload, [(1, '"0"'), *etags[1:]])
        store.finish(key, upload, etags)
        store.finish(key, upload, etags)
        assert store.size(key) == len(body) and store.read(key, 12) == VIDEO[:12]
        served = store.serve(key, "video/mp4")
        assert served.status_code == 302
        assert httpx.get(served.headers["location"], timeout=60).content == body
    finally:
        store.abort(key, upload)
        store.delete_prefix(prefix)
    assert store.size(key) is None


def test_outputs_written_while_the_lesson_is_deleted_are_removed(
    home,  # noqa: F811
    admin,
    monkeypatch,
):
    uid = lesson("running")
    analyzable(uid, admin)
    finishing_child(monkeypatch)
    prefix = f"{TENANT}/{uid}/"
    put = data.store.put

    def deleted_meanwhile(key, file):
        if key.endswith("play.mp4"):
            admin.execute("update lessons set state='deleting' where id=%s", (uid,))
            admin.execute(
                "update jobs set state='cancelled',lease_until=null where lesson_id=%s",
                (uid,),
            )
            data.store.delete_prefix(prefix)
            admin.execute("delete from lessons where id=%s", (uid,))
        put(key, file)

    monkeypatch.setattr(data.store, "put", deleted_meanwhile)
    data.process(job(uid), threading.Event())
    assert row(uid) is None and objects(prefix) == []
