import io
import json
import secrets
import tempfile
import time
import uuid
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import psycopg
import pytest
from fastapi.testclient import TestClient
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from service import coach, data, main, queue, signals, text


@pytest.fixture
def client(clean, tmp_path, monkeypatch):
    monkeypatch.setattr(data, "HOME", tmp_path)
    main.attempts.clear()
    main.failures.clear()
    with TestClient(main.app, headers={"X-Cadence": "studio"}) as c:
        yield c


def register(c):
    b = {
        "name": secrets.token_hex(5),
        "password": secrets.token_hex(13),
        "create": True,
    }
    assert c.post("/api/session", json=b).status_code == 200
    with data.db() as conn:
        return conn.execute(
            "select id,tenant from cadence_local_user(%s)", (b["name"],)
        ).fetchone()


def play(uid, owner):
    return f"{owner['tenant']}/{uid}/play.mp4"


def insert(c, owner=None):
    owner = owner or register(c)
    uid = str(uuid.uuid4())
    d = main.demo()
    data.store.put(play(uid, owner), io.BytesIO(b"local test"))
    with data.db(True, owner["tenant"]) as conn:
        conn.execute(
            "insert into lessons(id,tenant_id,owner_id,request,state,stage,profile,report,media) values(%s,%s,%s,'test','ready','Ready',%s,%s,%s)",
            (
                uid,
                owner["tenant"],
                owner["id"],
                Jsonb(d["profile"]),
                Jsonb(d["report"]),
                Jsonb({"play": play(uid, owner)}),
            ),
        )
    return uid


def busy(owner, n=3):
    with data.db(True, owner["tenant"]) as conn:
        for i in range(n):
            conn.execute(
                "insert into lessons(id,tenant_id,owner_id,request,state,stage,profile) values(%s,%s,%s,%s,'running','Analyzing','{}')",
                (uuid.uuid4(), owner["tenant"], owner["id"], f"busy-{i}"),
            )


def test_empty_delete_removes_media_and_report(client, admin):
    owner = register(client)
    uid = insert(client, owner)
    req = client.build_request("DELETE", "/api/lesson/" + uid)
    req.headers.pop("content-length", None)
    assert client.send(req).status_code == 200
    assert client.get("/api/video/" + uid).status_code == 404
    gone = "select 1 from lessons where id=%s"
    for _ in range(30):
        if not admin.execute(gone, (uid,)).fetchone():
            break
        time.sleep(0.1)
    assert not admin.execute(gone, (uid,)).fetchone()
    assert data.store.size(play(uid, owner)) is None


def test_owner_boundaries(client):
    uid = insert(client)
    register(client)
    assert not client.get("/api/lessons").json()["items"]
    for path in ["/api/lesson/", "/api/video/"]:
        assert client.get(path + uid).status_code == 404
    assert client.delete("/api/lesson/" + uid).status_code == 404
    assert client.delete("/api/session").status_code == 200
    assert client.get("/api/lessons").status_code == 401


def test_checkin_duplicate_and_revision(client):
    uid = insert(client)
    row = {
        "id": "fixture1",
        "term": "surface tension",
        "phrase": "skin",
        "clarity": 5,
        "feeling": "Interested",
        "answer": 1,
    }
    url = "/api/lesson/" + uid
    resp = client.post(url + "/responses", json={"rev": 1, "items": [row, row]})
    assert len(resp.json()["replies"]) == 1
    progress = client.get("/api/lessons").json()["items"][0]
    assert (progress["clear"], progress["correct"], progress["attempts"]) == (1, 0, 1)
    assert "skin" in resp.json()["report"]["terms"][1]["script"] or any(
        "skin" in t["script"] for t in resp.json()["report"]["terms"]
    )
    assert (
        client.post(url + "/responses", json={"rev": 1, "items": [row]}).status_code
        == 409
    )
    assert (
        client.post(
            url + "/responses", json={"rev": 2, "items": [dict(row, clarity=0)]}
        ).status_code
        == 422
    )
    profile = resp.json()["profile"]
    profile["correct"] = 2
    assert client.patch(url, json={"profile": profile, "rev": 2}).status_code == 409


def test_transcript_read_only_and_settings_invalidate_suggestions(client, monkeypatch):
    uid = insert(client)
    url = "/api/lesson/" + uid
    d = client.get(url).json()
    body = {"profile": d["profile"], "rev": 1}
    assert (
        client.patch(url, json=dict(body, lines={"0": "Rewritten"})).status_code == 422
    )
    calls = []

    def suggest(row, report, profile):
        calls.append(row["index"])
        return {"draft": "Try this."}

    monkeypatch.setattr(main.explain, "analyze", suggest)
    path = url + "/simplify?rev=1"
    assert client.get(path + "&start=-1").status_code == 422
    first = client.get(path).json()
    assert len(first["items"]) == first["next"] == len(calls) == 4
    second = client.get(path).json()
    assert len(calls) == 8 and second["next"] == 8
    assert second["items"][:4] == first["items"]
    d["profile"]["familiar"] = "microgravity"
    updated = client.patch(url, json=body).json()
    assert next(t for t in updated["report"]["terms"] if t["term"] == "microgravity")[
        "known"
    ]
    assert updated["report"]["segments"] == d["report"]["segments"]
    assert client.patch(url, json=body).status_code == 409
    assert client.get(path).status_code == 409
    assert client.get(url + "/simplify?rev=2").json()["next"] == 4
    assert len(calls) == 12
    register(client)
    assert client.get(url + "/simplify?rev=2").status_code == 404


def test_example_suggestions_match_transcript(client):
    result = client.get("/api/lesson/example/simplify?rev=1").json()
    assert (
        result["next"]
        == result["total"]
        == len(main.explain.units(main.demo()["report"]))
    )
    tested = [e for e in result["evidence"] if e["linked"]]
    assert len(tested) == 1
    assert tested[0]["correct"] == 9 and tested[0]["answered"] == 12
    demo = main.explain.units(main.demo()["report"])
    for item in result["items"]:
        assert any(item["text"] == r["text"] and item["t"] == r["t"] for r in demo)
        assert item["draft"] != item["text"]
        if "molecules" in item["text"]:
            assert "surface tension" in item["draft"]


def test_invalid_input_and_cookie(client):
    register(client)
    assert client.get("/health").status_code == 200
    assert (
        client.get("/api/session", headers={"Host": "other.invalid"}).status_code == 400
    )
    assert (
        client.delete(
            "/api/session", headers={"sec-fetch-site": "cross-site"}
        ).status_code
        == 403
    )
    assert (
        client.post(
            "/api/upload",
            headers={"Idempotency-Key": "testbadrecording"},
            files={"recording": ("bad.mp4", b"not a media file")},
            data={"profile": json.dumps(main.demo()["profile"]), "consent": "yes"},
        ).status_code
        == 415
    )


def test_interrupted_requeued_and_idempotency(client, admin):
    uid = insert(client)
    admin.execute(
        "update lessons set state='running',attempt=1, request='repeat-upload' where id=%s",
        (uid,),
    )
    admin.execute(
        "insert into jobs(tenant_id,lesson_id,kind,state,attempt,worker,lease_until) select tenant_id,id,'analyze','running',1,'stopped',now()-interval '1 second' from lessons where id=%s",
        (uid,),
    )
    for _ in range(50):
        job = admin.execute(
            "select j.worker,j.attempt,l.attempt lesson from jobs j join lessons l on l.id=j.lesson_id where l.id=%s",
            (uid,),
        ).fetchone()
        if job["worker"] != "stopped":
            break
        time.sleep(0.1)
    assert job["worker"] != "stopped" and job["attempt"] == job["lesson"] == 2
    r = client.post(
        "/api/upload",
        headers={"Idempotency-Key": "repeat-upload"},
        files={"recording": ("clip.mp4", b"original duplicate")},
        data={"profile": json.dumps(main.demo()["profile"]), "consent": "yes"},
    )
    assert r.json()["id"] == uid


def test_preference_orders_related_cards(client):
    uid = insert(client)
    url = "/api/lesson/" + uid
    card = client.get(url).json()["cards"][0]
    rated = client.put(url + "/vote", json={"item": card["id"], "value": 1}).json()
    assert rated["cards"][0]["rank"] > card["rank"]
    assert rated["votes"][card["id"]] == 1


def test_pure_tone_and_silence():
    tone = np.sin(np.arange(32000) * 2 * np.pi * 195 / 16000)
    p = signals.pitch(tone)
    assert abs(p["median"] - 195) < 2 and p["span"] < 0.2
    assert not signals.pitch(np.zeros(24000))["track"]


def test_no_evidence_no_claims():
    d = coach.enrich(
        {
            "segments": [],
            "voice": {"track": []},
            "gestures": {"visible": [], "motion": [], "events": []},
            "duration": 4,
        },
        main.demo()["profile"],
    )
    assert d["visibility"] is None
    assert coach.plan(d, {}, [], {}) == []


def test_model_parity_and_abstention():
    texts = ["", "I enjoyed the examples and the lesson was clear.", "Great"]
    assert text.sentiment(texts) == ["Uncertain", "Positive", "Uncertain"]
    assert text.sentiment([texts[1]]) == ["Positive"]
    assert np.isfinite([list(text.tone(t).values()) for t in texts]).all()


def test_material_retrieval():
    d = main.demo()
    r = coach.enrich(
        json.loads(json.dumps(d["report"])),
        dict(
            d["profile"],
            notes="Surface tension describes a liquid interface.\nEconomics includes inflation and demand.",
        ),
    )
    assert next(t for t in r["terms"] if t["term"] == "surface tension")[
        "note"
    ].startswith("Surface tension")


def test_only_known_container(tmp_path):
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"not a valid file")
    with pytest.raises(ValueError):
        signals.probe(bad)


def signin(c, name, password, create=False):
    return c.post(
        "/api/session", json={"name": name, "password": password, "create": create}
    ).status_code


def test_login_throttle_counts_only_failures_per_name(client):
    for name in ("alice", "bob"):
        assert signin(client, name, name * 6, True) == 200
    for _ in range(12):
        assert signin(client, "alice", "alice" * 6) == 200
    for _ in range(main.FAILS_PER_NAME):
        assert signin(client, "bob", "wrong password") == 401
    assert signin(client, "bob", "bob" * 6) == 429
    assert signin(client, "Bob", "wrong password") == 429
    assert signin(client, "alice", "alice" * 6) == 200


def test_parallel_wrong_logins_cannot_exceed_the_name_limit(client):
    assert signin(client, "erin", "erin" * 6, True) == 200
    with ThreadPoolExecutor(20) as pool:
        codes = list(
            pool.map(lambda _: signin(client, "erin", "wrong password"), range(20))
        )
    assert codes.count(401) == main.FAILS_PER_NAME
    assert codes.count(429) == 20 - main.FAILS_PER_NAME


def test_login_throttle_caps_failures_across_names(client, monkeypatch):
    monkeypatch.setattr(main, "FAILS_TOTAL", 4)
    for i in range(4):
        assert signin(client, f"nobody{i}", "wrong password") == 401
    assert signin(client, "nobody9", "wrong password") == 429


def test_session_cookie_is_scoped_to_the_port(client):
    local = TestClient(
        main.app, base_url="http://127.0.0.1:8764", headers={"X-Cadence": "studio"}
    )
    other = TestClient(
        main.app, base_url="http://127.0.0.1:9000", headers={"X-Cadence": "studio"}
    )
    created = local.post(
        "/api/session",
        json={"name": "carol", "password": "carol" * 3, "create": True},
    )
    assert created.headers["set-cookie"].startswith("cadence-8764=")
    assert local.get("/api/session").json()["name"] == "carol"
    other.cookies.set("cadence-8764", local.cookies["cadence-8764"])
    assert other.get("/api/session").json()["name"] is None
    assert local.delete("/api/session").status_code == 200
    assert local.get("/api/session").json()["name"] is None


def test_password_and_other_validation_messages(client):
    short = client.post(
        "/api/session", json={"name": "dave", "password": "short", "create": True}
    )
    assert short.status_code == 422
    assert short.json()["detail"] == "Use a password of 12 to 128 characters."
    bad_name = client.post(
        "/api/session", json={"name": "!", "password": "x" * 12, "create": True}
    )
    assert bad_name.status_code == 422
    assert bad_name.json()["detail"].startswith("Check that you")


def test_listing_offset_is_bounded(client):
    register(client)
    assert client.get("/api/lessons?offset=1000000").status_code == 200
    assert client.get("/api/lessons?offset=9999999999999999999").status_code == 422
    assert client.get("/api/lessons?offset=-1").status_code == 422


def test_missing_video_file_is_404(client):
    owner = register(client)
    uid = insert(client, owner)
    data.store.delete(play(uid, owner))
    r = client.get("/api/video/" + uid)
    assert r.status_code == 404 and r.json()["detail"] == "The video file is missing."


def upload(c, body, key):
    return c.post(
        "/api/upload",
        headers={"Idempotency-Key": key},
        files={"recording": ("clip.mp4", body)},
        data={"profile": json.dumps(main.demo()["profile"]), "consent": "yes"},
    )


@pytest.mark.parametrize("body", [b"", b"short"])
def test_tiny_upload_is_reported_as_empty(client, body):
    register(client)
    r = upload(client, body, "tiny-upload-" + str(len(body)))
    assert r.status_code == 400 and r.json()["detail"] == "This file is empty."


def test_upload_queue_is_capped_per_owner(client):
    busy(register(client))
    r = upload(client, b"not a media file", "owner-one-upload")
    assert r.status_code == 429 and r.json()["detail"].startswith("Three of your")
    register(client)
    assert upload(client, b"not a media file", "owner-two-upload").status_code == 415


def test_retry_respects_the_owner_queue_cap(client, admin):
    owner = register(client)
    uid = insert(client, owner)
    admin.execute("update lessons set state='failed' where id=%s", (uid,))
    busy(owner)
    r = client.post("/api/lesson/" + uid + "/retry")
    assert r.status_code == 429 and r.json()["detail"].startswith("Three of your")
    assert (
        admin.execute("select state from lessons where id=%s", (uid,)).fetchone()[
            "state"
        ]
        == "failed"
    )


def test_upload_space_is_checked_before_the_body_is_spooled(client, monkeypatch):
    register(client)
    low = {tempfile.gettempdir(): 0, str(data.HOME): 10**15}
    monkeypatch.setattr(main, "free_bytes", lambda p: low.get(str(p), 10**15))
    r = upload(client, b"not a media file", "space-low-temp")
    assert r.status_code == 507 and r.json()["detail"] == main.NO_SPACE
    low = {tempfile.gettempdir(): 10**15, str(data.HOME): 0}
    assert upload(client, b"not a media file", "space-low-home").status_code == 507
    monkeypatch.setattr(main, "free_bytes", lambda p: 10**15)
    assert upload(client, b"not a media file", "space-plenty").status_code == 415


def test_upload_space_endpoint_applies_the_same_rule(client, monkeypatch):
    assert client.get("/api/upload/space?size=10").status_code == 401
    register(client)
    need = 2 * 1000 + 4 * 1024**3
    monkeypatch.setattr(main, "free_bytes", lambda p: need)
    assert client.get("/api/upload/space?size=1000").json() == {
        "ok": True,
        "detail": None,
    }
    monkeypatch.setattr(main, "free_bytes", lambda p: need - 1)
    assert client.get("/api/upload/space?size=1000").json() == {
        "ok": False,
        "detail": main.NO_SPACE,
    }
    assert client.get("/api/upload/space?size=-1").status_code == 422


def test_import_rejects_a_term_outside_the_lesson(client):
    uid = insert(client)
    row = {"id": "fixture1", "clarity": 5, "feeling": "Interested", "term": "made up"}
    r = client.post(
        "/api/lesson/" + uid + "/responses", json={"rev": 1, "items": [row]}
    )
    assert r.status_code == 422 and "vocabulary" in r.json()["detail"]
    assert not client.get("/api/lesson/" + uid).json()["replies"]


def test_delete_during_a_worker_write_does_not_deadlock(client, admin, clean):
    owner = register(client)
    uid = insert(client, owner)
    admin.execute("update lessons set state='running' where id=%s", (uid,))
    job = admin.execute(
        "insert into jobs(tenant_id,lesson_id,kind,state,attempt,worker,lease_until) values(%s,%s,'analyze','running',1,'w',now()+interval '1 minute') returning *",
        (owner["tenant"], uid),
    ).fetchone()
    with psycopg.connect(clean.app, row_factory=dict_row) as w:
        w.execute(
            "select set_config('cadence.tenant',%s,true)", (str(owner["tenant"]),)
        )
        assert queue.hold(w, job)
        with ThreadPoolExecutor(1) as pool:
            removed = pool.submit(client.delete, "/api/lesson/" + uid)
            time.sleep(0.5)
            w.execute(
                "update lessons set progress=5 where id=%s and state='running'", (uid,)
            )
            w.commit()
            assert removed.result(timeout=20).status_code == 200
    assert (
        admin.execute("select state from jobs where id=%s", (job["id"],)).fetchone()[
            "state"
        ]
        == "cancelled"
    )


def test_upload_queue_is_capped_across_tenants(client, admin):
    other = register(client)
    for i in range(8):
        admin.execute(
            "with l as (insert into lessons(id,tenant_id,owner_id,request,state,stage,profile) values(gen_random_uuid(),%s,%s,%s,'running','Analyzing','{}') returning id,tenant_id)"
            " insert into jobs(tenant_id,lesson_id,kind,state,attempt,worker,lease_until) select tenant_id,id,'analyze','running',1,'w',now()+interval '1 hour' from l",
            (other["tenant"], other["id"], f"busy-{i}"),
        )
    register(client)
    r = upload(client, b"not a media file", "other-tenant-upload")
    assert r.status_code == 429 and r.json()["detail"].startswith("Several lessons")


def test_taken_name_is_refused_without_leaving_a_tenant(client, admin):
    b = {"name": "taken-name", "password": secrets.token_hex(13), "create": True}
    assert client.post("/api/session", json=b).status_code == 200
    r = client.post("/api/session", json={**b, "name": "Taken-Name"})
    assert r.status_code == 409
    assert r.json()["detail"] == "That username is taken. Try another one."
    assert admin.execute("select count(*) n from tenants").fetchone()["n"] == 1
