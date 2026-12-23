import json

import psycopg
import pytest
from psycopg.rows import dict_row

from service import data, live, main
from tests.conftest import TABLES
from tests.test_studio import client as client  # noqa: PLC0414 - expose the shared pytest fixture
from tests.test_studio import insert, play, register

REPLY = {"id": "reply-1", "clarity": 4, "feeling": "Neutral"}


@pytest.fixture
def pair(client):
    """Tenant A owns a ready lesson and an open upload; the client is signed in as B."""
    a = register(client)
    uid = insert(client, a)
    start = client.post("/api/uploads", json={"bytes": 100, "type": "video/mp4"})
    assert start.status_code == 200
    b = register(client)
    return a, b, uid, start.json()["upload"]


def test_other_tenant_gets_404_from_every_lesson_endpoint(
    client, pair, admin, monkeypatch
):
    monkeypatch.setattr(live, "interfaces", lambda: {"127.0.0.1": "Test"})
    a, _, uid, upload = pair
    base = "/api/lesson/" + uid
    profile = main.demo()["profile"]
    form = {"profile": json.dumps(profile), "consent": "yes", "etags": "[]"}
    calls = [
        ("GET", base, {}),
        ("PATCH", base, {"json": {"profile": profile, "rev": 1}}),
        ("PUT", base + "/vote", {"json": {"item": "x", "value": 1}}),
        ("POST", base + "/responses", {"json": {"rev": 1, "items": [REPLY]}}),
        ("DELETE", base + "/responses", {}),
        ("POST", base + "/retry", {}),
        ("DELETE", base, {}),
        ("GET", base + "/simplify?rev=1", {}),
        ("GET", "/api/video/" + uid, {}),
        ("POST", base + "/live", {"json": {"address": "127.0.0.1", "rev": 1}}),
        ("DELETE", base + "/live", {}),
        (
            "POST",
            f"/api/uploads/{upload}/complete",
            {
                "data": {**form, "etags": '[{"n":1,"etag":"x"}]'},
                "headers": {"Idempotency-Key": "other-tenant-key"},
            },
        ),
        ("DELETE", f"/api/uploads/{upload}", {}),
        ("GET", base + "/setup", {}),
        ("PUT", base + "/dismissed/" + "0" * 64, {}),
        ("DELETE", base + "/dismissed/" + "0" * 64, {}),
        (
            "PATCH",
            base + "/transcript",
            {"json": {"rev": 1, "items": [{"index": 0, "text": "Not yours."}]}},
        ),
        (
            "POST",
            base + "/recording",
            {
                "data": {"profile": form["profile"], "consent": "yes"},
                "files": {"recording": ("clip.mp4", b"not read")},
                "headers": {"Idempotency-Key": "other-tenant-recording"},
            },
        ),
    ]
    for method, url, extra in calls:
        r = client.request(method, url, **extra)
        assert r.status_code == 404, (method, url, r.status_code, r.text)
    assert client.get("/api/lessons").json() == {"items": [], "more": False}
    after = admin.execute("select id::text,state from lessons").fetchall()
    assert {r["id"]: r["state"] for r in after} == {
        uid: "ready",
        upload: "uploading",
    }
    assert data.store.size(play(uid, a)) is not None


def raw(database, tenant=None):
    c = psycopg.connect(database.app, autocommit=True, row_factory=dict_row)
    if tenant:
        c.execute("select set_config('cadence.tenant',%s,false)", (str(tenant),))
    return c


def test_app_role_sees_nothing_of_another_tenant_in_raw_queries(pair, clean):
    a, b, uid, _ = pair
    for tenant in (None, b["tenant"]):
        with raw(clean, tenant) as c:
            for table in TABLES.split(","):
                column = "id" if table == "tenants" else "tenant_id"
                n = c.execute(
                    f"select count(*) n from {table} where {column}=%s",
                    (a["tenant"],),
                ).fetchone()["n"]
                assert n == 0, (tenant, table)
            assert not c.execute(
                "update lessons set rev=99 where id=%s", (uid,)
            ).rowcount
            assert not c.execute("delete from lessons where id=%s", (uid,)).rowcount
            with pytest.raises(psycopg.errors.InsufficientPrivilege):
                c.execute(
                    "insert into replies(lesson_id,tenant_id,id,body) values(%s,%s,'r','{}')",
                    (uid, a["tenant"]),
                )
    with raw(clean, a["tenant"]) as c:
        assert c.execute("select rev from lessons where id=%s", (uid,)).fetchone() == {
            "rev": 1
        }


def test_app_role_cannot_bypass_row_level_security(clean):
    with raw(clean) as c:
        me = c.execute(
            "select rolsuper,rolbypassrls from pg_roles where rolname=current_user"
        ).fetchone()
        assert me == {"rolsuper": False, "rolbypassrls": False}
        tables = c.execute(
            "select relname,relrowsecurity,pg_get_userbyid(relowner) owner from pg_class"
            " where relkind='r' and relnamespace='public'::regnamespace"
        ).fetchall()
        user = c.execute("select current_user u").fetchone()["u"]
    owned = {t["relname"]: t for t in tables}
    assert set(TABLES.split(",")) <= set(owned)
    assert all(t["owner"] != user for t in tables)
    assert all(owned[t]["relrowsecurity"] for t in TABLES.split(","))


def test_app_role_cannot_choose_the_sweeper_clock(pair, clean):
    with raw(clean) as c, pytest.raises(psycopg.errors.UndefinedFunction):
        c.execute("select * from cadence_sweep(now() + interval '30 days')")
