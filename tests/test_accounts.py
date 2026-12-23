import re
import secrets

import psycopg
import pytest
from fastapi.testclient import TestClient

from service import data, main
from tests.test_studio import client as client  # noqa: PLC0414 - expose the shared pytest fixture
from tests.test_studio import insert, play
from tests.test_tenancy import raw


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


def recover(c, name, code, password="a recovered password"):
    return c.post(
        "/api/session/recover", json={"name": name, "code": code, "password": password}
    )


def test_sign_up_shows_a_recovery_code_once_and_stores_only_its_hash(client, admin):
    r = client.post(
        "/api/session",
        json={"name": "rosa", "password": "rosa" * 4, "create": True},
    )
    code = r.json()["recovery"]
    assert re.fullmatch(r"([A-HJ-NP-Z2-9]{4}-){4}[A-HJ-NP-Z2-9]{4}", code)
    stored = admin.execute("select recovery from users where subject='rosa'").fetchone()
    assert stored["recovery"].startswith("$argon2")
    assert main.plain(code) not in stored["recovery"]
    signed_in = client.post(
        "/api/session", json={"name": "rosa", "password": "rosa" * 4}
    )
    assert "recovery" not in signed_in.json()
    assert "recovery" not in client.get("/api/session").json()


def test_recovery_code_resets_the_password_and_rotates(client):
    r = client.post(
        "/api/session", json={"name": "sam", "password": "sam" * 5, "create": True}
    )
    old = r.json()["recovery"]
    other = browser()
    assert signin(other, "sam", "sam" * 5) == 200
    reset = recover(browser(), "SAM", old.lower().replace("-", " "))
    assert reset.status_code == 200
    new = reset.json()["recovery"]
    assert new != old and reset.json()["name"] == "sam"
    assert other.get("/api/session").json()["name"] is None
    assert signin(browser(), "sam", "sam" * 5) == 401
    assert signin(browser(), "sam", "a recovered password") == 200
    assert recover(browser(), "sam", old).status_code == 401
    assert recover(browser(), "sam", new, "third password!").status_code == 200


def test_recovery_answers_alike_for_unknown_names_and_wrong_codes(client):
    signup(client, "tara")
    wrong = recover(browser(), "tara", "AAAA-AAAA-AAAA-AAAA-AAAA")
    unknown = recover(browser(), "nobody-here", "AAAA-AAAA-AAAA-AAAA-AAAA")
    assert wrong.status_code == unknown.status_code == 401
    assert wrong.json() == unknown.json() == {"detail": main.WRONG_CODE}
    assert "set-cookie" not in wrong.headers and "set-cookie" not in unknown.headers


def test_recovery_guesses_are_throttled_like_sign_in(client):
    code = client.post(
        "/api/session", json={"name": "uma", "password": "uma" * 5, "create": True}
    ).json()["recovery"]
    for _ in range(main.FAILS_PER_NAME):
        assert recover(browser(), "uma", "AAAA-AAAA-AAAA-AAAA-AAAA").status_code == 401
    assert recover(browser(), "uma", code).status_code == 429
    assert signin(browser(), "uma", "uma" * 5) == 429


def add_teacher(c, name="teach", password="temporary pass 1"):
    r = c.post("/api/members", json={"name": name, "password": password})
    assert r.status_code == 201, r.text
    return r.json()


def first_sign_in(
    name="teach", temporary="temporary pass 1", password="my own password"
):
    c = browser()
    r = c.post("/api/session", json={"name": name, "password": temporary})
    assert r.status_code == 200 and r.json()["change"] is True
    changed = c.post(
        "/api/account/password", json={"current": temporary, "password": password}
    )
    assert changed.status_code == 200
    return c, changed.json()


def account(name):
    with data.db() as conn:
        return conn.execute(
            "select id,tenant from cadence_local_user(%s)", (name,)
        ).fetchone()


def test_admin_adds_a_teacher_who_must_change_the_temporary_password(client):
    signup(client)
    member = add_teacher(client)
    assert (member["name"], member["role"], member["pending"]) == (
        "teach",
        "teacher",
        True,
    )
    teacher = browser()
    r = teacher.post(
        "/api/session", json={"name": "teach", "password": "temporary pass 1"}
    )
    assert r.json() == {"name": "teach", "role": "teacher", "change": True}
    assert teacher.get("/api/session").json()["change"] is True
    blocked = teacher.get("/api/lessons")
    assert blocked.status_code == 403
    assert blocked.json()["detail"] == "Choose a new password first."
    same = teacher.post(
        "/api/account/password",
        json={"current": "temporary pass 1", "password": "temporary pass 1"},
    )
    assert same.status_code == 422
    changed = teacher.post(
        "/api/account/password",
        json={"current": "temporary pass 1", "password": "my own password"},
    )
    assert changed.status_code == 200 and "recovery" in changed.json()
    assert teacher.get("/api/lessons").status_code == 200
    assert signin(browser(), "teach", "temporary pass 1") == 401
    listed = client.get("/api/members").json()["items"]
    assert [(m["name"], m["role"], m["pending"]) for m in listed][1] == (
        "teach",
        "teacher",
        False,
    )


def test_a_second_password_change_keeps_the_recovery_code(client):
    signup(client)
    add_teacher(client)
    teacher, first = first_sign_in()
    again = teacher.post(
        "/api/account/password",
        json={"current": "my own password", "password": "another password"},
    )
    assert again.json() == {}
    assert recover(browser(), "teach", first["recovery"]).status_code == 200


def test_member_names_are_unique_across_workspaces(client):
    signup(client, "taken-by-admin")
    r = client.post(
        "/api/members", json={"name": "Taken-By-Admin", "password": "temporary pass 1"}
    )
    assert r.status_code == 409


def test_teacher_cannot_call_admin_endpoints(client):
    signup(client)
    member = add_teacher(client)
    teacher, _ = first_sign_in()
    calls = [
        ("GET", "/api/members", {}),
        ("POST", "/api/members", {"json": {"name": "sneak", "password": "x" * 12}}),
        ("DELETE", "/api/members/" + member["id"], {}),
    ]
    for method, url, extra in calls:
        r = teacher.request(method, url, **extra)
        assert r.status_code == 403, (method, url, r.status_code)
        assert r.json()["detail"] == "Only the workspace admin can do this."
    assert signin(browser(), "sneak", "x" * 12) == 401


def test_admin_cannot_open_a_teachers_lessons(client):
    signup(client)
    add_teacher(client)
    teacher, _ = first_sign_in()
    uid = insert(teacher, account("teach"))
    assert teacher.get("/api/lesson/" + uid).status_code == 200
    assert client.get("/api/lessons").json()["items"] == []
    for path in ("/api/lesson/", "/api/video/"):
        assert client.get(path + uid).status_code == 404
    assert client.delete("/api/lesson/" + uid).status_code == 404


def test_removing_a_member_signs_them_out_and_deletes_their_data(client, admin):
    signup(client)
    member = add_teacher(client)
    teacher, _ = first_sign_in()
    owner = account("teach")
    uid = insert(teacher, owner)
    assert client.delete("/api/members/" + member["id"]).json() == {"queued": True}
    assert teacher.get("/api/session").json()["name"] is None
    assert signin(browser(), "teach", "my own password") == 401
    assert "teach" not in [
        m["name"] for m in client.get("/api/members").json()["items"]
    ]
    for _ in range(3):
        data.sweep()
    assert not admin.execute("select 1 from lessons where id=%s", (uid,)).fetchone()
    assert not admin.execute("select 1 from users where subject='teach'").fetchone()
    assert data.store.size(play(uid, owner)) is None
    add_teacher(client)


def test_sweeper_deletes_a_lesson_written_after_its_owner_was_removed(client, admin):
    signup(client)
    member = add_teacher(client)
    teacher, _ = first_sign_in()
    owner = account("teach")
    client.delete("/api/members/" + member["id"])
    late = insert(teacher, owner)
    admin.execute(
        "insert into jobs(tenant_id,lesson_id,kind) values(%s,%s,'analyze')",
        (owner["tenant"], late),
    )
    for _ in range(3):
        data.sweep()
    assert not admin.execute("select 1 from lessons where id=%s", (late,)).fetchone()
    assert not admin.execute("select 1 from users where subject='teach'").fetchone()


def test_admin_cannot_remove_themselves_as_a_member(client):
    signup(client)
    me = client.get("/api/members").json()["items"][0]
    r = client.delete("/api/members/" + me["id"])
    assert r.status_code == 409


def test_other_workspace_cannot_list_or_remove_members(client, admin):
    signup(client)
    member = add_teacher(client)
    intruder = browser()
    signup(intruder)
    assert [m["role"] for m in intruder.get("/api/members").json()["items"]] == [
        "admin"
    ]
    r = intruder.delete("/api/members/" + member["id"])
    assert r.status_code == 404
    assert admin.execute(
        "select state from users where id=%s", (member["id"],)
    ).fetchone() == {"state": "active"}


def sweep_all():
    for _ in range(3):
        data.sweep()


def test_teacher_deletes_their_own_account_and_lessons(client, admin):
    signup(client)
    add_teacher(client)
    teacher, _ = first_sign_in()
    owner = account("teach")
    uid = insert(teacher, owner)
    mine = insert(client, account(client.get("/api/session").json()["name"]))
    wrong = teacher.request("DELETE", "/api/account", json={"password": "nope nope"})
    assert wrong.status_code == 403
    assert teacher.get("/api/lesson/" + uid).status_code == 200
    r = teacher.request("DELETE", "/api/account", json={"password": "my own password"})
    assert r.json() == {"queued": True}
    assert teacher.get("/api/session").json()["name"] is None
    sweep_all()
    assert not admin.execute("select 1 from lessons where id=%s", (uid,)).fetchone()
    assert not admin.execute("select 1 from users where subject='teach'").fetchone()
    assert data.store.size(play(uid, owner)) is None
    assert client.get("/api/lesson/" + mine).status_code == 200
    names = [m["name"] for m in client.get("/api/members").json()["items"]]
    assert "teach" not in names and len(names) == 1


def test_admin_alone_deleting_their_account_deletes_the_workspace(client, admin):
    signup(client, "solo", "solo password")
    owner = account("solo")
    uid = insert(client, owner)
    r = client.request("DELETE", "/api/account", json={"password": "x"})
    assert r.status_code == 403
    r = client.request("DELETE", "/api/account", json={"password": "solo password"})
    assert r.status_code == 200
    sweep_all()
    assert not admin.execute(
        "select 1 from tenants where id=%s", (owner["tenant"],)
    ).fetchone()
    assert data.store.size(play(uid, owner)) is None
    signup(browser(), "solo")


def test_admin_with_members_must_delete_the_whole_workspace(client, admin):
    signup(client, "head", "head password 1")
    add_teacher(client)
    teacher, _ = first_sign_in()
    owner = account("teach")
    uid = insert(teacher, owner)
    r = client.request("DELETE", "/api/account", json={"password": "head password 1"})
    assert r.status_code == 409
    other = browser()
    signup(other)
    theirs = insert(other, account(other.get("/api/session").json()["name"]))
    assert (
        teacher.request(
            "DELETE", "/api/workspace", json={"password": "my own password"}
        ).status_code
        == 403
    )
    r = client.request("DELETE", "/api/workspace", json={"password": "head password 1"})
    assert r.json() == {"queued": True}
    assert teacher.get("/api/session").json()["name"] is None
    assert client.get("/api/session").json()["name"] is None
    sweep_all()
    assert not admin.execute(
        "select 1 from tenants where id=%s", (owner["tenant"],)
    ).fetchone()
    assert not admin.execute(
        "select 1 from users where tenant_id=%s", (owner["tenant"],)
    ).fetchone()
    assert data.store.size(play(uid, owner)) is None
    assert other.get("/api/lesson/" + theirs).status_code == 200


def aged(admin, uid, days):
    admin.execute(
        "update lessons set created=now()-make_interval(days=>%s),request=id::text where id=%s",
        (days, uid),
    )


def test_sweeper_deletes_lessons_older_than_the_workspace_retention(client, admin):
    signup(client)
    owner = account(client.get("/api/session").json()["name"])
    old = insert(client, owner)
    aged(admin, old, 366)
    recent = insert(client, owner)
    aged(admin, recent, 364)
    other = browser()
    signup(other)
    kept_owner = account(other.get("/api/session").json()["name"])
    kept = insert(other, kept_owner)
    aged(admin, kept, 366)
    assert (
        other.patch("/api/workspace", json={"retention_days": 730}).status_code == 200
    )
    admin.execute(
        "insert into jobs(tenant_id,lesson_id,kind) values(%s,%s,'analyze')",
        (owner["tenant"], old),
    )
    sweep_all()
    assert not admin.execute("select 1 from lessons where id=%s", (old,)).fetchone()
    assert data.store.size(play(old, owner)) is None
    assert client.get("/api/lesson/" + recent).status_code == 200
    assert other.get("/api/lesson/" + kept).status_code == 200


def test_admin_sets_retention_within_bounds(client):
    signup(client)
    assert client.get("/api/workspace").json()["retention_days"] == 365
    for days in (29, 731, "90"):
        r = client.patch("/api/workspace", json={"retention_days": days})
        assert r.status_code == 422, days
    assert r.json()["detail"] == "Choose between 30 and 730 days."
    for days in (30, 730):
        r = client.patch("/api/workspace", json={"retention_days": days})
        assert r.json()["retention_days"] == days


def test_teacher_reads_but_cannot_change_retention(client):
    signup(client)
    add_teacher(client)
    teacher, _ = first_sign_in()
    assert teacher.get("/api/workspace").json()["retention_days"] == 365
    r = teacher.patch("/api/workspace", json={"retention_days": 30})
    assert r.status_code == 403
    assert client.get("/api/workspace").json()["retention_days"] == 365


def test_other_workspace_cannot_read_or_change_settings(client, clean):
    signup(client, "school-a")
    a = account("school-a")
    other = browser()
    signup(other, "school-b")
    assert other.patch("/api/workspace", json={"retention_days": 30}).status_code == 200
    assert other.get("/api/workspace").json()["name"] == "school-b"
    assert client.get("/api/workspace").json()["retention_days"] == 365
    with raw(clean, account("school-b")["tenant"]) as c:
        assert not c.execute(
            "update tenants set retention_days=30 where id=%s", (a["tenant"],)
        ).rowcount
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            c.execute("update tenants set name='renamed'")
    assert client.get("/api/workspace").json() == {
        "name": "school-a",
        "retention_days": 365,
        "raw_retention_hours": 24,
    }
