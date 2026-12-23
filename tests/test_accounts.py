import secrets

from fastapi.testclient import TestClient

from service import main
from tests.test_studio import client as client  # noqa: PLC0414 - expose the shared pytest fixture


def browser():
    return TestClient(main.app, headers={"X-Cadence": "studio"})


def signup(c, name=None, password=None):
    body = {
        "name": name or secrets.token_hex(5),
        "password": password or secrets.token_hex(13),
        "create": True,
    }
    r = c.post("/api/session", json=body)
    assert r.status_code == 200, r.text
    return body


def signin(c, name, password):
    return c.post("/api/session", json={"name": name, "password": password}).status_code


def test_password_change_needs_the_current_password(client):
    me = signup(client)
    wrong = {"current": "not my password", "password": "a new password 1"}
    r = client.post("/api/account/password", json=wrong)
    assert r.status_code == 403
    assert r.json()["detail"] == "Check your current password."
    assert signin(browser(), me["name"], me["password"]) == 200


def test_password_change_ends_other_sessions_and_keeps_this_one(client):
    me = signup(client)
    other = browser()
    assert signin(other, me["name"], me["password"]) == 200
    new = "a brand new password"
    r = client.post(
        "/api/account/password", json={"current": me["password"], "password": new}
    )
    assert r.status_code == 200
    assert other.get("/api/session").json()["name"] is None
    assert client.get("/api/session").json()["name"] == me["name"]
    assert signin(browser(), me["name"], me["password"]) == 401
    assert signin(browser(), me["name"], new) == 200


def test_password_change_rejects_a_short_or_unchanged_password(client):
    me = signup(client)
    short = client.post(
        "/api/account/password", json={"current": me["password"], "password": "short"}
    )
    assert short.status_code == 422
    assert short.json()["detail"] == "Use a password of 12 to 128 characters."
    same = client.post(
        "/api/account/password",
        json={"current": me["password"], "password": me["password"]},
    )
    assert same.status_code == 422


def test_password_change_guesses_are_throttled_like_sign_in(client):
    me = signup(client)
    for _ in range(main.FAILS_PER_NAME):
        r = client.post(
            "/api/account/password",
            json={"current": "wrong password", "password": "a new password 1"},
        )
        assert r.status_code == 403
    right = {"current": me["password"], "password": "a new password 1"}
    assert client.post("/api/account/password", json=right).status_code == 429


def test_password_change_needs_a_session(client):
    r = client.post(
        "/api/account/password",
        json={"current": "whatever it is", "password": "a new password 1"},
    )
    assert r.status_code == 401
