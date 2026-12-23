import asyncio
import socket
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from urllib.parse import urlsplit

import httpx
import pytest
import uvicorn
from psycopg import OperationalError
from uvicorn.server import ServerState

from service import data, live, main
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


def test_many_replies_and_duplicate_retries(client, room, monkeypatch):
    monkeypatch.setattr(live, "PER_IP", 1000)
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


def student_socket(phone):
    return socket.create_connection(
        (phone.base_url.host, phone.base_url.port), timeout=3
    )


def test_idle_and_partial_connections_are_closed(client, room, monkeypatch):
    _, phone = room
    monkeypatch.setattr(live, "HEAD_TIMEOUT", 0.3)
    socks = [student_socket(phone) for _ in range(4)]
    socks.append(student_socket(phone))
    socks[-1].sendall(b"GET /question HTTP/1.1\r\nHost: " + phone.base_url.netloc)
    try:
        for s in socks:
            assert s.recv(1) == b""
    finally:
        for s in socks:
            s.close()
    assert phone.get("/question").status_code == 200


def test_connection_lifetime_is_bounded_after_a_completed_request(
    client, room, monkeypatch
):
    _, phone = room
    monkeypatch.setattr(live, "MAX_LIFETIME", 0.5)
    host = phone.base_url.netloc.decode()
    with student_socket(phone) as s:
        s.sendall(
            f"GET /question HTTP/1.1\r\nHost: {host}\r\nX-Room: {phone.headers['X-Room']}\r\n\r\n".encode()
        )
        got = b""
        while not got.endswith(b"}"):
            got += s.recv(65536)
        assert got.startswith(b"HTTP/1.1 200")
        s.sendall(f"GET /question HTTP/1.1\r\nHost: {host}\r\nX-A: b".encode())
        assert s.recv(1) == b""


def test_connections_per_ip_are_capped(client, room):
    _, phone = room
    held = [student_socket(phone) for _ in range(live.CONNECTIONS_PER_IP)]
    extra = student_socket(phone)
    try:
        assert extra.recv(1) == b""
    finally:
        extra.close()
        for s in held:
            s.close()
    for _ in range(20):
        try:
            assert phone.get("/question").status_code == 200
            break
        except httpx.TransportError:
            time.sleep(0.1)
    else:
        pytest.fail("room did not accept connections after the idle ones closed")


def test_submissions_are_limited_per_client_ip(client, room):
    _, phone = room
    for i in range(live.PER_IP):
        assert phone.post("/submit", json=reply(i)).status_code == 200
    assert phone.post("/submit", json=reply(99)).status_code == 429
    assert phone.post("/submit", json=reply(0)).status_code == 200
    assert live.save(live.current, main.Reply(**reply(99)), "192.168.1.9") == {
        "ok": True
    }


def test_import_while_open_counts_toward_the_room_cap(client, room, monkeypatch):
    uid, phone = room
    monkeypatch.setattr(live, "LIMIT", 2)
    items = [dict(reply(i), id=f"import-{i}") for i in range(2)]
    url = "/api/lesson/" + uid + "/responses"
    assert client.post(url, json={"rev": 1, "items": items}).status_code == 200
    assert client.get("/api/live").json()["sent"] == 2
    assert client.post(url, json={"rev": 2, "items": items}).status_code == 200
    assert client.get("/api/live").json()["sent"] == 2
    assert phone.post("/submit", json=reply(5)).status_code == 409


def test_import_that_fails_to_commit_does_not_count_toward_the_room(
    client, room, monkeypatch
):
    uid, _ = room

    @contextmanager
    def commit_fails(write=False, tenant=None):
        with data.db(write, tenant) as c:
            yield c
        if write:
            raise OperationalError("the server closed the connection")

    monkeypatch.setattr(main, "db", commit_fails)
    url = "/api/lesson/" + uid + "/responses"
    with pytest.raises(OperationalError):
        client.post(url, json={"rev": 1, "items": [dict(reply(0), id="import-0")]})
    assert live.current.sent == 0


def test_reopened_room_counts_existing_replies(client, monkeypatch):
    monkeypatch.setattr(live, "interfaces", lambda: {"127.0.0.1": "Test"})
    monkeypatch.setattr(live, "LIMIT", 2)
    uid = insert(client)
    url = "/api/lesson/" + uid
    items = [reply(i) for i in range(2)]
    assert (
        client.post(url + "/responses", json={"rev": 1, "items": items}).status_code
        == 200
    )
    opened = client.post(url + "/live", json={"address": "127.0.0.1", "rev": 2}).json()
    try:
        assert opened["sent"] == 2
        parsed = urlsplit(opened["url"])
        with httpx.Client(
            base_url="http://" + parsed.netloc,
            headers={"X-Room": parsed.fragment},
            trust_env=False,
            timeout=6,
        ) as phone:
            assert phone.post("/submit", json=reply(5)).status_code == 409
    finally:
        live.close()


class FakeTransport:
    closed = False

    def __init__(self, peername):
        self.peername = peername

    def get_extra_info(self, name, default=None):
        return self.peername if name == "peername" else default

    def close(self):
        self.closed = True


def test_connection_without_a_peer_address_is_closed_and_not_counted():
    async def app(scope, receive, send):
        pass

    loop = asyncio.new_event_loop()
    config = uvicorn.Config(app, log_config=None, lifespan="off")
    state = ServerState()
    made = []
    try:
        for peername in (None, ("10.0.0.5", 4000)):
            protocol = live.StudentProtocol(config, state, {}, loop)
            transport = FakeTransport(peername)
            protocol.connection_made(transport)
            made.append((protocol, transport))
        assert [t.closed for _, t in made] == [True, False]
        for protocol, _ in made:
            protocol.connection_lost(None)
    finally:
        loop.close()
