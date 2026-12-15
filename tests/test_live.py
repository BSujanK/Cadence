import time
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import urlsplit

import httpx
import pytest

from service import live
from tests.test_studio import client as client  # noqa: PLC0414 - expose the shared pytest fixture
from tests.test_studio import insert, register


@pytest.fixture
def room(client, monkeypatch):
    monkeypatch.setattr(live, "interfaces", lambda: {"127.0.0.1": "Test"})
    uid = insert(client)
    url = "/api/lesson/" + uid + "/live"
    assert client.post(url, json={"address": "0.0.0.0", "rev": 1}).status_code == 422
    assert client.post(url, json={"address": "127.0.0.1", "rev": 2}).status_code == 409
    opened = client.post(url, json={"address": "127.0.0.1", "rev": 1})
    assert opened.status_code == 200
    parsed = urlsplit(opened.json()["url"])
    with httpx.Client(
        base_url="http://" + parsed.netloc,
        headers={"X-Room": parsed.fragment},
        trust_env=False,
        timeout=6,
    ) as phone:
        yield uid, phone
    live.close()


def reply(i):
    return {
        "id": f"{i:032d}",
        "clarity": 4,
        "term": "surface tension",
        "feeling": "Unsure",
        "answer": 0,
        "understood": ["molecules"],
    }


def test_visibility_and_permissions(client, room):
    uid, phone = room
    assert phone.get("/").status_code == 200
    assert set(phone.get("/question").json()) == {
        "title",
        "question",
        "choices",
        "terms",
    }
    for path in [
        "/api/live",
        "/api/session",
        "/api/lesson/" + uid,
        "/api/video/" + uid,
        "/index.html",
        "/docs",
        "/openapi.json",
    ]:
        assert phone.get(path).status_code == 404
    assert phone.get("/question", headers={"host": "other.invalid"}).status_code == 400
    assert phone.get("/question", headers={"X-Room": "invalid"}).status_code == 410
    assert (
        phone.post(
            "/submit", headers={"origin": "https://other.invalid"}, json=reply(0)
        ).status_code
        == 403
    )
    assert phone.post("/submit", json={**reply(1), "clarity": 6}).status_code == 422
    assert (
        phone.post("/submit", json={**reply(1), "term": "made up"}).status_code == 422
    )
    assert (
        phone.post("/submit", json={**reply(1), "text": "x" * 34000}).status_code == 413
    )
    assert client.get("/api/live").json()["sent"] == 0
    register(client)
    assert client.get("/api/live").json() == {"active": False, "busy": True}
    assert client.delete("/api/lesson/" + uid + "/live").status_code == 404
    assert (
        client.post(
            "/api/lesson/" + uid + "/live", json={"address": "127.0.0.1", "rev": 1}
        ).status_code
        == 409
    )
    assert phone.get("/question").status_code == 200


def test_many_replies_and_duplicate_retries(client, room):
    uid, phone = room
    url = "/api/lesson/" + uid
    doc = client.get(url).json()
    assert (
        client.patch(url, json={"profile": doc["profile"], "rev": 1}).status_code == 409
    )
    with ThreadPoolExecutor(8) as pool:
        reqs = list(
            pool.map(lambda i: phone.post("/submit", json=reply(i % 16)), range(32))
        )
    assert all(r.status_code == 200 for r in reqs)
    assert client.get("/api/live").json()["sent"] == 16
    doc = client.get(url).json()
    assert len(doc["replies"]) == 16 and doc["rev"] == 17
    assert client.delete(url + "/live").status_code == 200
    assert client.get("/api/live").json() == {"active": False}
    assert len(client.get(url).json()["replies"]) == 16


@pytest.mark.parametrize("end", ["expire", "signout", "delete", "clear"])
def test_room_ends(client, room, end):
    uid, phone = room
    if end == "expire":
        live.current.expires = int(time.time()) - 1
    elif end == "signout":
        client.delete("/api/session")
    else:
        assert (
            client.delete(
                "/api/lesson/" + uid + ("/responses" if end == "clear" else "")
            ).status_code
            == 200
        )
    try:
        assert phone.post("/submit", json=reply(1)).status_code == 410
    except httpx.TransportError:
        pass
    assert not live.current
