"""The routes and response shapes the UI depends on, read from the UI's own types."""

import json
import re

import pytest

from service import data, live, main
from service.text import ROOT
from tests.test_studio import client as client  # noqa: PLC0414 - expose the shared pytest fixture
from tests.test_studio import insert, register


def shape(file, name):
    """Required top-level keys of `type name = {...}` in a UI source file."""
    text = (ROOT / "ui" / file).read_text(encoding="utf8")
    start = re.search(rf"type {name} = \{{", text).end()
    depth, required = 1, set()
    for match in re.finditer(r"[{}]|\b(\w+)(\??):", text[start:]):
        token = match.group(0)
        if token in "{}":
            depth += 1 if token == "{" else -1
            if not depth:
                return required
        elif depth == 1 and not match.group(2):
            required.add(match.group(1))
    raise ValueError(name)


def matches(body, file, name):
    """Every key the UI type requires is present; extra keys are invisible to the UI."""
    required = shape(file, name)
    assert required <= set(body), (name, sorted(required - set(body)))


@pytest.fixture
def ready(client, admin):
    owner = register(client)
    return owner, insert(client, owner)


def test_session_routes_keep_their_shapes(client):
    matches(client.get("/api/session").json(), "api.ts", "Session")
    register(client)
    signed_in = client.get("/api/session").json()
    matches(signed_in, "api.ts", "Session")
    assert signed_in["name"]
    assert client.request("DELETE", "/api/session").json() == {}
    r = client.get("/api/lessons")
    assert r.status_code == 401 and isinstance(r.json()["detail"], str)


def test_library_entries_keep_their_shape(client, ready):
    batch = client.get("/api/lessons?offset=0").json()
    assert set(batch) == {"items", "more"} and batch["more"] is False
    [entry] = batch["items"]
    matches(entry, "api.ts", "Entry")
    matches(entry["profile"], "api.ts", "Profile")
    assert isinstance(entry["created"], int) and entry["id"] == ready[1]


def test_lesson_routes_return_a_lesson(client, ready):
    uid = ready[1]
    base = "/api/lesson/" + uid
    example = client.get("/api/lesson/example").json()
    matches(example, "api.ts", "Lesson")
    d = client.get(base).json()
    matches(d, "api.ts", "Lesson")
    matches(d["profile"], "api.ts", "Profile")
    matches(d["report"], "api.ts", "Report")
    d = client.patch(base, json={"profile": d["profile"], "rev": d["rev"]}).json()
    matches(d, "api.ts", "Lesson")
    card = d["cards"][0]
    matches(card, "api.ts", "Tip")
    d = client.put(base + "/vote", json={"item": card["id"], "value": 1}).json()
    assert d["votes"] == {card["id"]: 1}
    reply = {"id": "contract-1", "clarity": 4, "feeling": "Neutral"}
    d = client.post(base + "/responses", json={"rev": d["rev"], "items": [reply]})
    matches(d.json()["replies"][0], "api.ts", "Reply")
    d = client.request("DELETE", base + "/responses").json()
    matches(d, "api.ts", "Lesson")
    assert d["replies"] == []
    results = client.get(f"{base}/simplify?rev={d['rev']}&start=0").json()
    matches(results, "Simplify.tsx", "Results")


def test_lesson_actions_keep_their_shapes(client, ready, admin):
    uid = ready[1]
    admin.execute("update lessons set state='failed' where id=%s", (uid,))
    assert client.post(f"/api/lesson/{uid}/retry").json() == {"id": uid}
    admin.execute("update lessons set state='ready' where id=%s", (uid,))
    admin.execute("update jobs set state='cancelled' where lesson_id=%s", (uid,))
    assert client.request("DELETE", "/api/lesson/" + uid).json() == {"queued": True}


def test_upload_video_and_live_routes_keep_their_shapes(client, ready, monkeypatch):
    owner, uid = ready
    space = client.get("/api/upload/space?size=1000").json()
    assert set(space) == {"ok", "detail"}
    # A repeated Idempotency-Key answers from the stored lesson, so no analysis starts.
    with data.db(True, owner["tenant"]) as c:
        c.execute("update lessons set request='repeat-request-1' where id=%s", (uid,))
    profile = client.get("/api/lesson/" + uid).json()["profile"]
    r = client.post(
        "/api/upload",
        headers={"Idempotency-Key": "repeat-request-1"},
        files={"recording": ("clip.mp4", b"\x00\x00\x00\x18ftypmp42")},
        data={"profile": json.dumps(profile), "consent": "yes"},
    )
    assert r.status_code == 202 and r.json() == {"id": uid}
    assert client.get("/api/video/" + uid).status_code == 200
    monkeypatch.setattr(live, "interfaces", lambda: {"127.0.0.1": "Test"})
    networks = client.get("/api/live/networks").json()
    assert networks == {"addresses": ["127.0.0.1"], "labels": {"127.0.0.1": "Test"}}
    assert client.get("/api/live").json() == {"active": False}
    assert client.request("DELETE", f"/api/lesson/{uid}/live").json() == {
        "active": False
    }


def test_check_in_first_routes_keep_their_shapes(client):
    register(client)
    profile = main.demo()["profile"]
    r = client.post(
        "/api/checkins", json=profile, headers={"Idempotency-Key": "planned-lesson"}
    )
    assert r.status_code == 201 and set(r.json()) == {"id"}
    setup = client.get(f"/api/lesson/{r.json()['id']}/setup").json()
    matches(setup, "api.ts", "Setup")
    matches(setup["profile"], "api.ts", "Profile")
    [entry] = client.get("/api/lessons").json()["items"]
    matches(entry, "api.ts", "Entry")


def test_a_transcript_correction_returns_a_lesson(client, ready):
    r = client.patch(
        f"/api/lesson/{ready[1]}/transcript",
        json={"rev": 1, "items": [{"index": 0, "text": "Corrected words."}]},
    )
    matches(r.json(), "api.ts", "Lesson")
    matches(r.json()["report"], "api.ts", "Report")
    matches(r.json()["report"]["segments"][0], "api.ts", "Segment")


def test_imported_notes_keep_their_shape(client, ready):
    r = client.post(
        "/api/notes", files={"file": ("a.txt", b"Cohesion = water sticking")}
    )
    matches(r.json(), "api.ts", "Imported")
