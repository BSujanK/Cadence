import json
import re
import secrets
import threading
import time
import uuid

import psycopg
import pytest
from fastapi.testclient import TestClient

from service import data, live, main
from tests.conftest import create, drop, migrate, on, settings
from tests.test_lesson_flow import cache_flag, check_in, correct, flagged
from tests.test_notes import LINES
from tests.test_storage import VIDEO, complete, send
from tests.test_storage import studio as studio  # noqa: PLC0414 - expose the shared pytest fixture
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


def expel(c, me, member):
    return c.request(
        "DELETE", "/api/members/" + member["id"], json={"password": me["password"]}
    )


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
        ("DELETE", "/api/members/" + member["id"], {"json": {"password": "x" * 12}}),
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
    me = signup(client)
    member = add_teacher(client)
    teacher, _ = first_sign_in()
    owner = account("teach")
    uid = insert(teacher, owner)
    assert expel(client, me, member).json() == {"queued": True}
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
    me = signup(client)
    member = add_teacher(client)
    teacher, _ = first_sign_in()
    owner = account("teach")
    assert expel(client, me, member).status_code == 200
    late = insert(teacher, owner)
    admin.execute(
        "insert into jobs(tenant_id,lesson_id,kind) values(%s,%s,'analyze')",
        (owner["tenant"], late),
    )
    assert jobs_after_one_pass(admin, late) == ["cancelled"]
    for _ in range(3):
        data.sweep()
    assert not admin.execute("select 1 from lessons where id=%s", (late,)).fetchone()
    assert not admin.execute("select 1 from users where subject='teach'").fetchone()


def test_admin_cannot_remove_themselves_as_a_member(client):
    me = signup(client)
    r = expel(client, me, client.get("/api/members").json()["items"][0])
    assert r.status_code == 409


def test_other_workspace_cannot_list_or_remove_members(client, admin):
    signup(client)
    member = add_teacher(client)
    intruder = browser()
    them = signup(intruder)
    assert [m["role"] for m in intruder.get("/api/members").json()["items"]] == [
        "admin"
    ]
    r = expel(intruder, them, member)
    assert r.status_code == 404
    assert admin.execute(
        "select state from users where id=%s", (member["id"],)
    ).fetchone() == {"state": "active"}


def jobs_after_one_pass(admin, uid):
    """Mark without cleaning up, since removing the lesson also removes its jobs."""
    admin.execute("select * from cadence_sweep()")
    rows = admin.execute("select state from jobs where lesson_id=%s", (uid,))
    return [r["state"] for r in rows.fetchall()]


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
    assert jobs_after_one_pass(admin, old) == ["cancelled"]
    sweep_all()
    assert not admin.execute("select 1 from lessons where id=%s", (old,)).fetchone()
    assert data.store.size(play(old, owner)) is None
    assert client.get("/api/lesson/" + recent).status_code == 200
    assert other.get("/api/lesson/" + kept).status_code == 200


def test_admin_sets_retention_within_bounds(client):
    me = signup(client)
    assert client.get("/api/workspace").json()["retention_days"] == 365
    for days in (29, 731, "90"):
        r = client.patch("/api/workspace", json={"retention_days": days})
        assert r.status_code == 422, days
    assert r.json()["detail"] == "Choose between 30 and 730 days."
    for days in (30, 730):
        r = client.patch(
            "/api/workspace", json={"retention_days": days, "password": me["password"]}
        )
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
    b = signup(other, "school-b")
    shorter = {"retention_days": 30, "password": b["password"]}
    assert other.patch("/api/workspace", json=shorter).status_code == 200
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


def actions(c):
    return [(a["action"], a["actor"]) for a in c.get("/api/audit").json()["items"]]


def test_account_events_are_audited_newest_first(client):
    r = client.post(
        "/api/session", json={"name": "ada", "password": "ada" * 5, "create": True}
    )
    code = r.json()["recovery"]
    client.post(
        "/api/account/password",
        json={"current": "ada" * 5, "password": "ada new password"},
    )
    client.delete("/api/session")
    recover(client, "ada", code, "ada third password")
    client.patch(
        "/api/workspace",
        json={"retention_days": 90, "password": "ada third password"},
    )
    items = client.get("/api/audit").json()["items"]
    assert [(a["action"], a["actor"]) for a in items] == [
        ("retention_changed", "ada"),
        ("sign_in", "ada"),
        ("recovery_used", "ada"),
        ("sign_out", "ada"),
        ("password_changed", "ada"),
        ("sign_in", "ada"),
    ]
    assert items[0]["detail"] == {"before": 365, "after": 90}
    assert items[0]["id"] > items[1]["id"] and isinstance(items[0]["at"], int)


def test_member_events_are_audited_and_keep_the_actor_after_deletion(client):
    me = signup(client, "boss")
    member = add_teacher(client)
    teacher, _ = first_sign_in()
    teacher.request("DELETE", "/api/account", json={"password": "my own password"})
    second = add_teacher(client, "teach2")
    expel(client, me, second)
    sweep_all()
    items = client.get("/api/audit").json()["items"]
    rows = [(a["action"], a["actor"], a["target"], a["detail"]) for a in items]
    assert rows[:5] == [
        ("member_removed", "boss", second["id"], {"name": "teach2"}),
        ("member_created", "boss", second["id"], {"name": "teach2"}),
        ("account_deleted", "teach", member["id"], {"name": "teach"}),
        ("password_changed", "teach", None, {}),
        ("sign_in", "teach", None, {}),
    ]


def test_lesson_events_are_audited(studio, monkeypatch):
    monkeypatch.setattr(live, "interfaces", lambda: {"127.0.0.1": "Test"})
    signup(studio, "lena")
    owner = account("lena")
    sent = studio.post(
        "/api/upload",
        headers={"Idempotency-Key": "audited-upload-1"},
        files={"recording": ("clip.mp4", VIDEO)},
        data={"profile": json.dumps(main.demo()["profile"]), "consent": "yes"},
    )
    assert sent.status_code == 202
    upload, etags = send(studio, VIDEO)
    assert complete(studio, upload, etags, "audited-upload-2").status_code == 202
    uid = insert(studio, owner)
    base = "/api/lesson/" + uid
    studio.get(base)
    studio.get("/api/lesson/example")
    assert studio.post(base + "/export", json={"kind": "report"}).json() == {}
    assert studio.post(base + "/export", json={"kind": "other"}).status_code == 422
    assert (
        studio.post(base + "/live", json={"address": "127.0.0.1", "rev": 1}).status_code
        == 200
    )
    studio.delete(base + "/live")
    studio.delete(base + "/live")
    studio.delete(base)
    items = studio.get("/api/audit").json()["items"]
    rows = [(a["action"], a["target"]) for a in items if a["action"] != "sign_in"]
    assert rows == [
        ("lesson_deleted", uid),
        ("checkin_stopped", uid),
        ("checkin_started", uid),
        ("export", uid),
        ("lesson_viewed", uid),
        ("upload", upload),
        ("upload", sent.json()["id"]),
    ]
    assert items[3]["detail"] == {"kind": "report"}


def test_retention_deletions_are_audited_without_an_actor(client, admin):
    signup(client)
    owner = account(client.get("/api/session").json()["name"])
    uid = insert(client, owner)
    aged(admin, uid, 400)
    sweep_all()
    newest = client.get("/api/audit").json()["items"][0]
    assert (newest["action"], newest["actor"], newest["target"]) == (
        "lesson_deleted",
        None,
        uid,
    )
    assert newest["detail"] == {"reason": "retention"}


def test_audit_is_append_only_for_the_app_role(client, clean):
    signup(client, "ana")
    mine = account("ana")
    other = browser()
    signup(other, "bea")
    theirs = account("bea")
    with raw(clean, mine["tenant"]) as c:
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            c.execute("update audit set action='sign_out'")
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            c.execute("delete from audit")
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            c.execute("truncate audit")
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            c.execute(
                "insert into audit(tenant_id,action) values(%s,'sign_in')",
                (theirs["tenant"],),
            )
    assert actions(client) == [("sign_in", "ana")]


def test_audit_list_pages_by_id(client, admin):
    signup(client)
    tenant = account(client.get("/api/session").json()["name"])["tenant"]
    admin.execute(
        "insert into audit(tenant_id,action) select %s,'export' from generate_series(1,110)",
        (tenant,),
    )
    first = client.get("/api/audit").json()
    second = client.get(f"/api/audit?before={first['next']}").json()
    third = client.get(f"/api/audit?before={second['next']}").json()
    assert [len(p["items"]) for p in (first, second, third)] == [50, 50, 11]
    assert third["next"] is None
    ids = [a["id"] for p in (first, second, third) for a in p["items"]]
    assert ids == sorted(ids, reverse=True) and len(set(ids)) == 111
    assert client.get("/api/audit?before=0").status_code == 422


def test_audit_rows_stay_in_their_workspace(client):
    signup(client, "carla")
    add_teacher(client)
    other = browser()
    signup(other, "dina")
    assert actions(other) == [("sign_in", "dina")]
    teacher, _ = first_sign_in()
    r = teacher.get("/api/audit")
    assert r.status_code == 403


def test_upload_stores_the_consent_statement_and_time(studio, admin):
    assert studio.get("/api/session").json()["consent"] == main.CONSENT
    signup(studio)
    sent = studio.post(
        "/api/upload",
        headers={"Idempotency-Key": "consented-upload-1"},
        files={"recording": ("clip.mp4", VIDEO)},
        data={"profile": json.dumps(main.demo()["profile"]), "consent": "yes"},
    ).json()["id"]
    upload, etags = send(studio, VIDEO)
    before = admin.execute(
        "select consent from lessons where id=%s", (upload,)
    ).fetchone()
    assert before == {"consent": None}
    complete(studio, upload, etags, "consented-upload-2")
    rows = admin.execute(
        "select consent,consented,consented<=now() past from lessons where id=any(%s::uuid[])",
        ([sent, upload],),
    ).fetchall()
    assert len(rows) == 2
    for row in rows:
        assert row["consent"] == main.CONSENT and row["past"]


def test_upload_without_consent_is_refused(studio, admin):
    signup(studio)
    r = studio.post(
        "/api/upload",
        headers={"Idempotency-Key": "unconsented-upload"},
        files={"recording": ("clip.mp4", VIDEO)},
        data={"profile": json.dumps(main.demo()["profile"])},
    )
    assert r.status_code == 422
    assert not admin.execute("select 1 from lessons").fetchone()


def paused_sign_in(monkeypatch, name, password):
    """Start a sign-in that waits after its password check until the returned call resumes it."""
    verified, go, out = threading.Event(), threading.Event(), {}
    real = main.release

    def paused(n, stamp):
        real(n, stamp)
        verified.set()
        go.wait(10)

    monkeypatch.setattr(main, "release", paused)
    other = browser()
    body = {"name": name, "password": password}
    thread = threading.Thread(
        target=lambda: out.update(r=other.post("/api/session", json=body))
    )
    thread.start()
    assert verified.wait(10)
    monkeypatch.setattr(main, "release", real)

    def resume():
        go.set()
        thread.join(10)
        return out["r"].status_code, other.get("/api/session").json()["name"]

    return resume


def test_a_sign_in_in_flight_during_a_password_change_gets_no_session(
    client, monkeypatch
):
    me = signup(client)
    resume = paused_sign_in(monkeypatch, me["name"], me["password"])
    changed = client.post(
        "/api/account/password",
        json={"current": me["password"], "password": "a brand new password"},
    )
    assert changed.status_code == 200
    assert resume() == (401, None)


def test_a_sign_in_in_flight_during_recovery_gets_no_session(client, monkeypatch):
    r = client.post(
        "/api/session",
        json={"name": "rhea", "password": "rhea password", "create": True},
    )
    resume = paused_sign_in(monkeypatch, "rhea", "rhea password")
    assert recover(browser(), "rhea", r.json()["recovery"]).status_code == 200
    assert resume() == (401, None)


def test_a_sign_in_with_the_temporary_password_in_flight_gets_no_session(
    client, monkeypatch
):
    signup(client)
    add_teacher(client)
    resume = paused_sign_in(monkeypatch, "teach", "temporary pass 1")
    first_sign_in()
    assert resume() == (401, None)


@pytest.fixture
def scratch():
    """A database of its own, for tests that migrate up and down."""
    owner = settings()["CADENCE_ADMIN_URL"]
    name = create(owner)
    try:
        url = on(owner, name)
        migrate(url)
        yield url
    finally:
        drop(owner, name)


def version(url):
    with psycopg.connect(url) as c:
        return c.execute("select version_num from alembic_version").fetchone()[0]


@pytest.mark.parametrize(
    "user",
    [
        "state='deleting'",
        "must_change=true",
        "recovery='$argon2id$x'",
    ],
)
def test_the_accounts_downgrade_refuses_to_drop_account_state(scratch, user):
    tenant = uuid.uuid4()
    with psycopg.connect(scratch, autocommit=True) as c:
        c.execute("insert into tenants(id,name) values(%s,'t')", (tenant,))
        c.execute(
            "insert into users(id,tenant_id,issuer,subject,name,secret,role) values(%s,%s,'local','u','u','x','admin')",
            (uuid.uuid4(), tenant),
        )
        c.execute(f"update users set {user}")
    with pytest.raises(RuntimeError, match="0004"):
        migrate(scratch, "0003", down=True)
    assert version(scratch) == "0006"


def test_the_accounts_downgrade_refuses_while_a_workspace_is_being_deleted(scratch):
    with psycopg.connect(scratch, autocommit=True) as c:
        c.execute(
            "insert into tenants(id,name,state) values(%s,'t','deleting')",
            (uuid.uuid4(),),
        )
    with pytest.raises(RuntimeError, match="being deleted"):
        migrate(scratch, "0003", down=True)
    assert version(scratch) == "0006"


def test_a_refused_downgrade_leaves_every_migration_in_place(scratch):
    tenant = uuid.uuid4()
    with psycopg.connect(scratch, autocommit=True) as c:
        c.execute("insert into tenants(id,name) values(%s,'t')", (tenant,))
        c.execute(
            "insert into users(id,tenant_id,issuer,subject,name,secret,role,state) values(%s,%s,'local','u','u','x','admin','deleting')",
            (uuid.uuid4(), tenant),
        )
    with pytest.raises(RuntimeError, match="0004"):
        migrate(scratch, "0003", down=True)
    assert version(scratch) == "0006"
    with psycopg.connect(scratch) as c:
        failure = c.execute(
            "select 1 from information_schema.columns where table_name='lessons' and column_name='failure'"
        ).fetchone()
    assert failure


def test_the_accounts_downgrade_runs_on_a_database_without_account_state(scratch):
    with psycopg.connect(scratch, autocommit=True) as c:
        c.execute("insert into tenants(id,name) values(%s,'t')", (uuid.uuid4(),))
    migrate(scratch, "0003", down=True)
    assert version(scratch) == "0003"
    migrate(scratch)


def test_the_member_reset_downgrade_keeps_audit_rows_it_no_longer_allows(scratch):
    tenant = uuid.uuid4()
    with psycopg.connect(scratch, autocommit=True) as c:
        c.execute("insert into tenants(id,name) values(%s,'t')", (tenant,))
        c.execute(
            "insert into audit(tenant_id, action) values(%s,'member_reset')", (tenant,)
        )
    migrate(scratch, "0005", down=True)
    assert version(scratch) == "0005"
    with psycopg.connect(scratch, autocommit=True) as c:
        assert c.execute("select action from audit").fetchall() == [("member_reset",)]
        with pytest.raises(psycopg.errors.CheckViolation):
            c.execute(
                "insert into audit(tenant_id, action) values(%s,'flag_dismissed')",
                (tenant,),
            )
    migrate(scratch)


def test_taken_names_at_sign_up_are_throttled_like_sign_in(client):
    signup(browser(), "vera")
    taken = {"name": "vera", "password": "another password", "create": True}
    for _ in range(main.FAILS_PER_NAME):
        assert browser().post("/api/session", json=taken).status_code == 409
    assert browser().post("/api/session", json=taken).status_code == 429


def test_taken_names_when_adding_members_are_throttled(client, monkeypatch):
    for name in ("wim", "xia", "yan"):
        signup(browser(), name)
    signup(client)
    monkeypatch.setattr(main, "FAILS_TOTAL", 3)
    for name in ("wim", "xia", "yan"):
        r = client.post(
            "/api/members", json={"name": name, "password": "temporary pass 1"}
        )
        assert r.status_code == 409
    r = client.post(
        "/api/members", json={"name": "zed", "password": "temporary pass 1"}
    )
    assert r.status_code == 429


def test_a_successful_sign_up_does_not_count_towards_the_limit(client, monkeypatch):
    monkeypatch.setattr(main, "FAILS_TOTAL", 2)
    for _ in range(3):
        signup(browser())
    signup(client)
    for name in ("ann", "bob", "cid"):
        add_teacher(client, name)


@pytest.fixture
def checkin(client, monkeypatch):
    """A running class check-in on a lesson of the signed-in admin."""
    monkeypatch.setattr(live, "interfaces", lambda: {"127.0.0.1": "Test"})
    uid = insert(client)
    opened = client.post(
        "/api/lesson/" + uid + "/live", json={"address": "127.0.0.1", "rev": 1}
    )
    assert opened.status_code == 200
    yield uid
    live.close()


def checkins(admin):
    return [
        (r["action"], r["target"])
        for r in admin.execute(
            "select action,target::text from audit where action like 'checkin%' order by id"
        ).fetchall()
    ]


def test_signing_out_ends_the_check_in_on_the_record(client, admin, checkin):
    client.delete("/api/session")
    assert checkins(admin) == [
        ("checkin_started", checkin),
        ("checkin_stopped", checkin),
    ]


def test_deleting_the_lesson_ends_the_check_in_on_the_record(client, admin, checkin):
    assert client.delete("/api/lesson/" + checkin).status_code == 200
    assert checkins(admin) == [
        ("checkin_started", checkin),
        ("checkin_stopped", checkin),
    ]


def test_a_check_in_ended_by_a_lost_session_is_recorded(client, admin, checkin):
    admin.execute("delete from sessions")
    deadline = time.monotonic() + 10
    # The room is cleared before its end is recorded, on the server's own thread.
    while time.monotonic() < deadline:
        stopped = admin.execute(
            "select actor from audit where action='checkin_stopped'"
        ).fetchall()
        if stopped:
            break
        time.sleep(0.2)
    assert live.current is None
    assert len(stopped) == 1 and stopped[0]["actor"]


def test_removing_a_member_needs_the_admins_password(client, admin):
    signup(client)
    member = add_teacher(client)
    r = expel(client, {"password": "not my password"}, member)
    assert (r.status_code, r.json()["detail"]) == (403, "Check your password.")
    assert client.delete("/api/members/" + member["id"]).status_code == 422
    state = admin.execute("select state from users where id=%s", (member["id"],))
    assert state.fetchone() == {"state": "active"}


def test_shortening_retention_needs_the_admins_password(client):
    me = signup(client)
    r = client.patch("/api/workspace", json={"retention_days": 90})
    assert r.status_code == 403
    wrong = {"retention_days": 90, "password": "not my password"}
    assert client.patch("/api/workspace", json=wrong).status_code == 403
    assert client.get("/api/workspace").json()["retention_days"] == 365
    longer = client.patch("/api/workspace", json={"retention_days": 400})
    assert longer.json()["retention_days"] == 400
    right = {"retention_days": 90, "password": me["password"]}
    assert client.patch("/api/workspace", json=right).json()["retention_days"] == 90


def reset(c, me, member, temporary="a new temporary 1"):
    return c.post(
        "/api/members/" + member["id"] + "/password",
        json={"password": me["password"], "temporary": temporary},
    )


def test_admin_resets_a_teachers_password_to_a_temporary_one(client):
    me = signup(client)
    member = add_teacher(client)
    teacher, _ = first_sign_in()
    r = reset(client, me, member)
    assert r.status_code == 200 and r.json()["pending"] is True
    assert teacher.get("/api/session").json()["name"] is None
    assert signin(browser(), "teach", "my own password") == 401
    first_sign_in(temporary="a new temporary 1", password="my second password")
    newest = client.get("/api/audit").json()["items"]
    assert ("member_reset", "teach") in [
        (a["action"], a["detail"].get("name")) for a in newest
    ]


def test_resetting_a_password_needs_the_admins_password(client):
    signup(client)
    member = add_teacher(client)
    r = reset(client, {"password": "not my password"}, member)
    assert r.status_code == 403
    first_sign_in()


def test_admin_cannot_reset_their_own_password_as_a_member(client):
    me = signup(client)
    r = reset(client, me, client.get("/api/members").json()["items"][0])
    assert r.status_code == 409


def test_teacher_cannot_reset_passwords(client):
    me = signup(client)
    admin_id = client.get("/api/members").json()["items"][0]
    add_teacher(client)
    teacher, _ = first_sign_in()
    r = reset(teacher, {"password": "my own password"}, admin_id)
    assert r.status_code == 403
    assert signin(browser(), me["name"], me["password"]) == 200


def test_other_workspace_cannot_reset_a_members_password(client):
    signup(client)
    member = add_teacher(client)
    intruder = browser()
    them = signup(intruder)
    assert reset(intruder, them, member).status_code == 404
    first_sign_in()


def test_a_sign_in_in_flight_during_an_admin_reset_gets_no_session(client, monkeypatch):
    me = signup(client)
    member = add_teacher(client)
    first_sign_in()
    resume = paused_sign_in(monkeypatch, "teach", "my own password")
    assert reset(client, me, member).status_code == 200
    assert resume() == (401, None)


def audited(admin, action):
    rows = admin.execute(
        "select actor,target::text,detail from audit where action=%s order by id",
        (action,),
    ).fetchall()
    return [(r["actor"], r["target"], r["detail"]) for r in rows]


def test_planning_a_check_in_is_audited(client, admin):
    me = signup(client)
    uid = check_in(client).json()["id"]
    assert check_in(client).json()["id"] == uid
    assert audited(admin, "checkin_planned") == [(me["name"], uid, {})]


def test_transcript_edits_are_audited(client, admin):
    me = signup(client)
    uid = insert(client, account(me["name"]))
    assert correct(client, uid, 1, (0, "Today we meet water.")).status_code == 200
    assert correct(client, uid, 1, (0, "Stale edit.")).status_code == 409
    assert audited(admin, "transcript_edited") == [(me["name"], uid, {"lines": 1})]


def test_dismissing_and_restoring_a_flag_is_audited(client, admin):
    me = signup(client)
    uid = insert(client, account(me["name"]))
    cache_flag(client, admin, uid)
    flag = flagged(client, uid)["flag"]
    url = f"/api/lesson/{uid}/dismissed/{flag}"
    client.put(url)
    client.delete(url)
    assert audited(admin, "flag_dismissed") == [(me["name"], uid, {"flag": flag})]
    assert audited(admin, "flag_restored") == [(me["name"], uid, {"flag": flag})]


def test_importing_notes_is_audited_without_the_file_name(client, admin):
    me = signup(client)
    r = client.post(
        "/api/notes", files={"file": ("Ms Smith 7B.txt", "\n".join(LINES).encode())}
    )
    assert r.status_code == 200
    client.post("/api/notes", files={"file": ("x.exe", b"nope")})
    assert audited(admin, "notes_imported") == [(me["name"], None, {"kind": ".txt"})]


def test_saving_simplify_notes_is_an_export(client, admin):
    me = signup(client)
    uid = insert(client, account(me["name"]))
    r = client.post(f"/api/lesson/{uid}/export", json={"kind": "notes"})
    assert r.status_code == 200
    assert audited(admin, "export") == [(me["name"], uid, {"kind": "notes"})]


def test_a_lesson_view_is_audited_once_per_ten_minutes(client, admin):
    me = signup(client)
    uid = check_in(client).json()["id"]
    for _ in range(3):
        assert client.get(f"/api/lesson/{uid}/setup").status_code == 200
    assert len(audited(admin, "lesson_viewed")) == 1
    admin.execute("update audit set at=at-interval '11 minutes'")
    client.get(f"/api/lesson/{uid}/setup")
    assert len(audited(admin, "lesson_viewed")) == 2
    other = insert(client, account(me["name"]))
    client.get("/api/lesson/" + other)
    client.get("/api/lesson/" + other)
    assert len(audited(admin, "lesson_viewed")) == 3
