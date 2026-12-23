import hashlib
import json
import subprocess
import threading
from urllib.parse import urlsplit
from urllib.request import url2pathname

import httpx
import psycopg
import pytest
from psycopg.types.json import Jsonb

from service import data, explain, live, main, signals
from tests.conftest import create, drop, migrate, on
from tests.test_pipeline import home, job, lesson, row  # noqa: F401
from tests.test_studio import client, insert, register, upload  # noqa: F401


@pytest.fixture
def parked(monkeypatch):
    """Keep the app's worker off the queue, so a queued lesson stays queued."""
    monkeypatch.setattr(data.queue, "claim", lambda *a: None)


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


@pytest.mark.usefixtures("parked")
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


def check_in(c, key="check-in-only-1"):
    words = "Surface tension = the pull at a liquid's surface\nmolecules = atoms"
    profile = {**main.demo()["profile"], "glossary": words}
    return c.post("/api/checkins", json=profile, headers={"Idempotency-Key": key})


def open_room(c, uid, rev=1):
    return c.post(f"/api/lesson/{uid}/live", json={"address": "127.0.0.1", "rev": rev})


@pytest.fixture
def phones(monkeypatch):
    """Call with an opened check-in's URL to get a student's client."""
    monkeypatch.setattr(live, "interfaces", lambda: {"127.0.0.1": "Test"})
    opened = []

    def phone(url):
        parsed = urlsplit(url)
        opened.append(
            httpx.Client(
                base_url="http://" + parsed.netloc,
                headers={"X-Room": parsed.fragment},
                trust_env=False,
                timeout=6,
            )
        )
        return opened[-1]

    yield phone
    live.close()
    for c in opened:
        c.close()


def answer(phone, n=1):
    reply = {"id": f"{n:032d}", "clarity": 4, "feeling": "Unsure", "answer": 0}
    return phone.post("/submit", json={**reply, "term": "surface tension"})


def attach(c, uid, body, key="recording-added-1", **changes):
    profile = {**main.demo()["profile"], **changes}
    return c.post(
        f"/api/lesson/{uid}/recording",
        headers={"Idempotency-Key": key},
        files={"recording": ("clip.mp4", body)},
        data={"profile": json.dumps(profile), "consent": "yes"},
    )


def test_check_in_runs_before_there_is_a_recording(client, phones):  # noqa: F811
    register(client)
    uid = check_in(client).json()["id"]
    assert check_in(client).json() == {"id": uid}
    entry = listed(client, uid)
    assert (entry["state"], entry["duration"]) == ("planned", None)
    assert client.get("/api/lesson/" + uid).status_code == 409
    phone = phones(open_room(client, uid).json()["url"])
    assert phone.get("/question").json()["terms"] == ["surface tension", "molecules"]
    assert answer(phone).status_code == 200
    setup = client.get(f"/api/lesson/{uid}/setup").json()
    assert [r["feeling"] for r in setup["replies"]] == ["Unsure"]
    assert setup["rev"] == 2 and listed(client, uid)["replies"] == 1


@pytest.mark.parametrize("state", ["queued", "running", "failed"])
def test_check_in_still_needs_a_finished_or_planned_lesson(
    client,  # noqa: F811
    admin,
    phones,
    state,
):
    uid = insert(client)
    admin.execute("update lessons set state=%s where id=%s", (state, uid))
    assert open_room(client, uid).status_code == 404


@pytest.mark.usefixtures("parked")
def test_recording_added_after_a_check_in_keeps_its_replies(
    client,  # noqa: F811
    admin,
    phones,
    tmp_path,
):
    register(client)
    uid = check_in(client).json()["id"]
    phone = phones(open_room(client, uid).json()["url"])
    assert answer(phone).status_code == 200
    body = clip(tmp_path / "class.mp4", "color=size=64x64:rate=5", 3)
    changed = attach(client, uid, body, question="", choices=[], checkTerm="")
    assert changed.status_code == 409
    admin.execute(
        "update lessons set created=now()-interval '300 days' where id=%s", (uid,)
    )
    assert attach(client, uid, body).json() == {"id": uid}
    assert attach(client, uid, body).json() == {"id": uid}
    second = attach(client, uid, body, "recording-added-2")
    assert second.status_code == 409
    entry = listed(client, uid)
    assert (entry["state"], entry["replies"]) == ("queued", 1)
    assert entry["duration"] == pytest.approx(3, abs=0.1)
    assert client.get("/api/live").json() == {"active": False}
    jobs = admin.execute("select state from jobs where lesson_id=%s", (uid,))
    assert jobs.fetchall() == [{"state": "queued"}]
    assert len(list(data.store.root.rglob("upload-*"))) == 1
    kept = admin.execute(
        "select consent,consented is not null agreed,created>now()-interval '1 day' recent from lessons where id=%s",
        (uid,),
    ).fetchone()
    assert kept == {"consent": main.CONSENT, "agreed": True, "recent": True}
    logged = admin.execute("select action from audit where target=%s", (uid,))
    assert {r["action"] for r in logged.fetchall()} >= {"upload", "checkin_started"}
    client.get(f"/api/lesson/{uid}/setup")
    viewed = admin.execute(
        "select 1 from audit where target=%s and action='lesson_viewed'", (uid,)
    )
    assert viewed.fetchone()


@pytest.mark.usefixtures("parked")
def test_another_recording_can_replace_one_that_cannot_be_analyzed(
    client,  # noqa: F811
    admin,
    tmp_path,
):
    uid = insert(client)
    body = clip(tmp_path / "class.mp4", "color=size=64x64:rate=5", 3)
    assert attach(client, uid, body).status_code == 409
    admin.execute(
        "update lessons set state='failed',failure='no_signals' where id=%s", (uid,)
    )
    assert attach(client, uid, body).status_code == 202
    assert listed(client, uid)["state"] == "queued"


def correct(c, uid, rev, *items):
    return c.patch(
        f"/api/lesson/{uid}/transcript",
        json={"rev": rev, "items": [{"index": i, "text": t} for i, t in items]},
    )


def test_corrected_words_replace_the_heard_ones_and_refresh_the_notes(client, admin):  # noqa: F811
    uid = insert(client)
    before = client.get("/api/lesson/" + uid).json()
    words = len(before["report"]["segments"][0]["text"].split())
    admin.execute(
        "insert into explanations(lesson_id,tenant_id,position,body) select id,tenant_id,0,'{}' from lessons where id=%s",
        (uid,),
    )
    r = correct(client, uid, 1, (0, "  Today we meet the xylophonics\n of water.  "))
    assert r.status_code == 200
    after = r.json()
    line = after["report"]["segments"][0]
    assert line["text"] == "Today we meet the xylophonics of water."
    assert line["edited"] is True and line["verify"] is False
    assert line["words"] == before["report"]["segments"][0]["words"]
    assert after["rev"] == 2
    assert after["report"]["wordCount"] == before["report"]["wordCount"] - words + 7
    left = admin.execute("select 1 from explanations where lesson_id=%s", (uid,))
    assert left.fetchone() is None


@pytest.mark.parametrize(
    "rev,item,status",
    [
        (7, (0, "Newer words."), 409),
        (1, (9999, "No such line."), 422),
        (1, (0, "   "), 422),
        (1, (-1, "No."), 422),
    ],
)
def test_a_correction_that_cannot_apply_changes_nothing(client, rev, item, status):  # noqa: F811
    uid = insert(client)
    before = client.get("/api/lesson/" + uid).json()
    assert correct(client, uid, rev, item).status_code == status
    assert client.get("/api/lesson/" + uid).json() == before


def cache_flag(c, admin, uid, reference="Water molecules are polar."):
    """Store suggestions as if the models had run: one accuracy conflict, nothing else."""
    report = c.get("/api/lesson/" + uid).json()["report"]
    item = {
        "index": 0,
        "t": 0.0,
        "text": "Water has no charge.",
        "draft": "Water has no charge.",
        "source": "Your notes",
        "reference": reference,
        "corrected": None,
        "conflict": 0.97,
        "reasons": {"Accuracy": "This may disagree with your notes."},
    }
    admin.execute("delete from explanations where lesson_id=%s", (uid,))
    for position in range(len(explain.units(report))):
        admin.execute(
            "insert into explanations(lesson_id,tenant_id,position,body) select id,tenant_id,%s,%s from lessons where id=%s",
            (position, Jsonb(item if position == 0 else None), uid),
        )


def flagged(c, uid):
    [item] = c.get(f"/api/lesson/{uid}/simplify?rev=1").json()["items"]
    return item


def test_a_dismissed_conflict_stays_dismissed_until_undone(client, admin):  # noqa: F811
    uid = insert(client)
    cache_flag(client, admin, uid)
    first = flagged(client, uid)
    assert first["dismissed"] is False
    url = f"/api/lesson/{uid}/dismissed/{first['flag']}"
    assert client.put(url).json() == {"dismissed": True}
    assert client.put(url).status_code == 200
    cache_flag(client, admin, uid)
    assert flagged(client, uid)["dismissed"] is True
    assert client.delete(url).json() == {"dismissed": False}
    assert flagged(client, uid)["dismissed"] is False


def test_a_conflict_with_another_statement_is_flagged_again(client, admin):  # noqa: F811
    uid = insert(client)
    cache_flag(client, admin, uid)
    client.put(f"/api/lesson/{uid}/dismissed/{flagged(client, uid)['flag']}")
    cache_flag(client, admin, uid, reference="Water carries partial charges.")
    assert flagged(client, uid)["dismissed"] is False


def test_only_a_flag_name_can_be_dismissed(client):  # noqa: F811
    uid = insert(client)
    assert client.put(f"/api/lesson/{uid}/dismissed/anything").status_code == 422


def test_lesson_flow_migration_goes_down_and_up(database):
    admin = database.env["CADENCE_ADMIN_URL"]
    name = create(admin)
    added = """select column_name from information_schema.columns
        where table_name='lessons' order by column_name"""
    try:
        url = on(admin, name)
        migrate(url, "0004")
        with psycopg.connect(url) as c:
            before = c.execute(added).fetchall()
        migrate(url)
        migrate(url, "0004", down=True)
        with psycopg.connect(url) as c:
            assert c.execute(added).fetchall() == before
        migrate(url)
    finally:
        drop(admin, name)
