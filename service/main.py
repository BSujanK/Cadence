import hashlib
import json
import logging
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from collections import deque
from contextlib import asynccontextmanager
from functools import lru_cache
from typing import Annotated, Literal

import markdown
import psycopg
from argon2 import PasswordHasher
from argon2.exceptions import VerificationError
from fastapi import (
    Depends,
    FastAPI,
    File,
    Form,
    Header,
    HTTPException,
    Path,
    Query,
    Request,
    UploadFile,
)
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from psycopg.types.json import Jsonb
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    TypeAdapter,
    ValidationError,
    model_validator,
)
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import data, explain, live, notes, queue, storage
from .coach import LEXICON, enrich, plan
from .data import db, now
from .failures import Failure, message, retryable
from .text import ROOT, sentiment

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("cadence")
ph = PasswordHasher()
attempts = deque()
failures = {}
guard = threading.Lock()
CAP = 2 * 1024**3
PART = 8 * 1024**2
PROBE_SECONDS = 120
NOTES_SECONDS = 30
NO_SPACE = "Free up space for the video plus another 4 GB on this computer."
FAILS_PER_NAME = 10
FAILS_TOTAL = 100
# 20 symbols from 32 (no 0, O, 1 or I) is 100 bits, read aloud or typed in groups of four.
CODE_SYMBOLS = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
WRONG_CODE = "Check your username and recovery code."
# Shown beside the upload checkbox and stored with each lesson, so they cannot drift apart.
CONSENT = "I have permission to process this recording and class data on this computer."


def digest(x):
    return hashlib.sha256(x.encode()).digest()


def fail(n, msg):
    raise HTTPException(n, msg)


def record(c, person, action, target=None, **detail):
    """The actor's name is copied, so the entry still says who acted after their account is deleted."""
    c.execute(
        "insert into audit(tenant_id,user_id,actor,action,target,detail) values(%s,%s,%s,%s,%s,%s)",
        (person["tenant"], person["id"], person["name"], action, target, Jsonb(detail)),
    )


def recent(q):
    while q and q[0] < now() - 60:
        q.popleft()
    return len(q)


def reserve(name, stamp):
    for k in [k for k, q in failures.items() if not recent(q)]:
        del failures[k]
    attempts.append(stamp)
    failures.setdefault(name, deque()).append(stamp)


def release(name, stamp):
    with guard:
        attempts.remove(stamp)
        failures[name].remove(stamp)


def throttle(name, stamp):
    """Count an attempt as failed until the caller releases it on success."""
    with guard:
        if (
            recent(attempts) >= FAILS_TOTAL
            or recent(failures.get(name, deque())) >= FAILS_PER_NAME
        ):
            fail(429, "Wait a minute before trying again.")
        reserve(name, stamp)


def recovery_code():
    code = "".join(secrets.choice(CODE_SYMBOLS) for _ in range(20))
    return "-".join(code[i : i + 4] for i in range(0, 20, 4))


def plain(code):
    return re.sub(r"[\s-]", "", code).upper()


def free_bytes(path):
    return shutil.disk_usage(path).free


def enough_space(size):
    return all(
        free_bytes(folder) >= 2 * size + 4 * 1024**3
        for folder in (tempfile.gettempdir(), data.HOME)
    )


def cookie(request):
    return "cadence-" + str(request.scope["server"][1])


def token(request):
    return request.cookies.get(cookie(request), "")


@asynccontextmanager
async def lifespan(app):
    data.HOME.mkdir(parents=True, exist_ok=True)
    handle = (data.HOME / "service.lock").open("a+b")
    if sys.platform == "win32":
        import msvcrt

        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        import fcntl

        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    data.init()
    stop = threading.Event()
    w = threading.Thread(target=data.worker, args=(stop,), daemon=True)
    w.start()
    app.state.worker = w
    try:
        yield
    finally:
        live.close()
        stop.set()
        w.join(timeout=12)
        data.close()
        handle.close()


app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)
app.add_middleware(
    TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"]
)


@app.exception_handler(RequestValidationError)
async def invalid(req, exc):
    if any(e["loc"] == ("body", "password") for e in exc.errors()):
        return JSONResponse({"detail": "Use a password of 12 to 128 characters."}, 422)
    if any(e["loc"] == ("body", "temporary") for e in exc.errors()):
        return JSONResponse(
            {"detail": "Use a temporary password of 12 to 128 characters."}, 422
        )
    if any(e["loc"] == ("body", "retention_days") for e in exc.errors()):
        return JSONResponse({"detail": "Choose between 30 and 730 days."}, 422)
    return JSONResponse(
        {
            "detail": "Check that you’ve filled in each required field and selected a supported file."
        },
        422,
    )


@app.middleware("http")
async def boundaries(request, call_next):
    start = time.monotonic()
    rid = secrets.token_hex(6)
    if request.method not in ("GET", "HEAD"):
        path = request.url.path
        recording = path == "/api/upload" or (
            path.startswith("/api/lesson/") and path.endswith("/recording")
        )
        limit = 1500000
        if recording:
            limit = CAP + 100000
        elif path == "/api/notes":
            limit = notes.MAX_BYTES + 100000
        length = request.headers.get(
            "content-length", "0" if "transfer-encoding" not in request.headers else ""
        )
        if len(length) > 12 or not length.isdigit() or int(length) > limit:
            return JSONResponse(
                {"detail": "We couldn’t check the file size or the file is too large."},
                413,
            )
        if (
            request.headers.get("x-cadence") != "studio"
            or request.headers.get("sec-fetch-site") == "cross-site"
        ):
            return JSONResponse({"detail": "Open Cadence directly."}, 403)
        if recording and not enough_space(int(length)):
            return JSONResponse({"detail": NO_SPACE}, 507)
    res = await call_next(request)
    res.headers.update(
        {
            "Cache-Control": "no-store",
            "Referrer-Policy": "no-referrer",
            "X-Content-Type-Options": "nosniff",
            "X-Request-ID": rid,
            "Cross-Origin-Resource-Policy": "same-origin",
            "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
            "Content-Security-Policy": "default-src 'self'; font-src 'self' data:; img-src 'self' data: blob:; style-src 'self' 'unsafe-inline'; media-src 'self' blob: "
            + data.store.origin
            + "; object-src 'none'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'",
        }
    )
    logger.info(
        "id=%s method=%s route=%s status=%d ms=%d",
        rid,
        request.method,
        getattr(request.scope.get("route"), "path", "static"),
        res.status_code,
        (time.monotonic() - start) * 1000,
    )
    return res


class Base(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class Login(BaseModel):
    name: str = Field(pattern=r"^[a-zA-Z0-9_.-]{2,40}$")
    password: str = Field(min_length=12, max_length=128)
    create: bool = False


class Recover(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(pattern=r"^[a-zA-Z0-9_.-]{2,40}$")
    code: str = Field(min_length=1, max_length=64)
    password: str = Field(min_length=12, max_length=128)


class NewMember(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(pattern=r"^[a-zA-Z0-9_.-]{2,40}$")
    password: str = Field(min_length=12, max_length=128)


class Retention(BaseModel):
    model_config = ConfigDict(extra="forbid")
    retention_days: int = Field(ge=30, le=730, strict=True)
    # Needed only to shorten it, since that deletes lessons.
    password: str | None = Field(None, min_length=1, max_length=128)


class MemberReset(BaseModel):
    model_config = ConfigDict(extra="forbid")
    password: str = Field(min_length=1, max_length=128)
    temporary: str = Field(min_length=12, max_length=128)


class Confirm(BaseModel):
    model_config = ConfigDict(extra="forbid")
    password: str = Field(min_length=1, max_length=128)


class NewPassword(BaseModel):
    model_config = ConfigDict(extra="forbid")
    current: str = Field(min_length=1, max_length=128)
    password: str = Field(min_length=12, max_length=128)


class Profile(Base):
    title: str = Field(min_length=1, max_length=120)
    course: str = Field(min_length=1, max_length=80)
    subject: str = Field(min_length=1, max_length=60)
    region: Literal["full", "center", "left", "right", "off"] = "full"
    glossary: str = Field(default="", max_length=8000)
    familiar: str = Field(default="", max_length=3000)
    samples: str = Field(default="", max_length=12000)
    notes: str = Field(default="", max_length=16000)
    question: str = Field(default="", max_length=400)
    checkTerm: str = Field(default="", max_length=90)
    choices: list[str] = Field(default_factory=list, max_length=3)
    correct: int = Field(default=0, ge=0, le=2)

    @model_validator(mode="after")
    def check(self):
        if len(self.glossary.splitlines()) > 80 or any(
            len(x.partition("=")[0]) > 90 for x in self.glossary.splitlines()
        ):
            raise ValueError()
        if self.question and (
            len({x.lower() for x in self.choices}) != 3
            or any(not 1 <= len(x) <= 180 for x in self.choices)
        ):
            raise ValueError()
        if not self.question and (self.choices or self.checkTerm):
            raise ValueError()
        return self


class Reply(Base):
    id: str = Field(pattern="^[a-zA-Z0-9-]{6,80}$")
    clarity: int = Field(ge=1, le=5, strict=True)
    feeling: Literal["Interested", "Unsure", "Frustrated", "Neutral"]
    term: str = Field(default="", max_length=100)
    phrase: str = Field(default="", max_length=180)
    text: str = Field(default="", max_length=500)
    understood: list[str] = Field(default_factory=list, max_length=160)
    answer: int | None = Field(default=None, ge=0, le=2, strict=True)


class Batch(Base):
    items: list[Reply] = Field(max_length=250, min_length=1)
    rev: int


class Settings(Base):
    rev: int
    profile: Profile


class Correction(Base):
    index: int = Field(ge=0)
    text: str = Field(min_length=1, max_length=2000)


class Corrections(Base):
    rev: int
    items: list[Correction] = Field(min_length=1, max_length=20)


class Vote(Base):
    item: str = Field(max_length=150)
    value: Literal[-1, 0, 1]


class NewUpload(Base):
    bytes: int = Field(ge=12, le=CAP)
    type: Literal["video/mp4", "video/quicktime", "video/webm", "video/x-matroska"]


class Part(Base):
    n: int = Field(ge=1, le=10000)
    etag: str = Field(min_length=1, max_length=80)


Flag = Annotated[str, Path(pattern="^[0-9a-f]{64}$")]
PARTS = TypeAdapter(Annotated[list[Part], Field(min_length=1, max_length=10000)])


def session(request: Request):
    with db() as c:
        return c.execute(
            "select * from cadence_session(%s)", (digest(token(request)),)
        ).fetchone()


def signed(request: Request):
    person = session(request)
    if not person:
        fail(401, "Sign in to your private workspace.")
    return person


def auth(request: Request):
    person = signed(request)
    if person["must_change"]:
        fail(403, "Choose a new password first.")
    return person


def lesson(c, uid, owner):
    if not data.is_id(uid):
        fail(404, "Lesson unavailable.")
    # Write transactions lock the row, so a rev check and the update after it cannot interleave.
    r = c.execute(
        "select * from lessons where id=%s and owner_id=%s and state not in ('deleting','uploading')"
        + ("" if c.read_only else " for update"),
        (uid, owner["id"]),
    ).fetchone()
    if not r:
        fail(404, "Lesson unavailable.")
    return r


def pending(c, upload, owner):
    if not data.is_id(upload):
        fail(404, "Upload unavailable.")
    r = c.execute(
        "select media from lessons where id=%s and owner_id=%s and state='uploading' and media ? 'multipart'",
        (upload, owner["id"]),
    ).fetchone()
    if not r:
        fail(404, "Upload unavailable.")
    return r["media"]


@app.get("/api/session")
def me(request: Request):
    p = session(request)
    return {
        "name": p["name"] if p else None,
        "role": p["role"] if p else None,
        "change": bool(p and p["must_change"]),
        "subjects": list(LEXICON),
        "consent": CONSENT,
    }


@app.post("/api/session")
def login(body: Login, request: Request):
    name = body.name.lower()
    stamp = now()
    # A taken name at sign-up counts as a failure too, so names cannot be probed freely.
    throttle(name, stamp)
    extra = {"role": "admin", "change": False}
    if body.create:
        hashed = ph.hash(body.password)
        extra["recovery"] = recovery_code()
        recovery = ph.hash(plain(extra["recovery"]))
        person = {"id": uuid.uuid4(), "tenant": uuid.uuid4(), "name": body.name}
        owner, tenant = person["id"], person["tenant"]
        # A solo teacher is a tenant of one; a taken name rolls the new tenant back.
        with db(True, tenant) as c:
            c.execute("insert into tenants(id,name) values(%s,%s)", (tenant, body.name))
            if not c.execute(
                "insert into users(id,tenant_id,issuer,subject,name,secret,recovery,role) values(%s,%s,'local',%s,%s,%s,%s,'admin') on conflict (issuer,subject) do nothing",
                (owner, tenant, name, body.name, hashed, recovery),
            ).rowcount:
                fail(409, "That username is taken. Try another one.")
        release(name, stamp)
        verified = hashed
    else:
        with db() as c:
            r = c.execute(
                "select * from cadence_local_user(%s)", (body.name,)
            ).fetchone()
        try:
            if not r:
                ph.hash(body.password)
                fail(401, "Check your username and password.")
            ph.verify(r["secret"], body.password)
            person, verified = r, r["secret"]
            release(name, stamp)
            extra = {"role": r["role"], "change": r["must_change"]}
        except VerificationError:
            fail(401, "Check your username and password.")
    return begin(
        request,
        person,
        verified,
        {"name": body.name, **extra},
        "Check your username and password.",
    )


def begin(request, person, verified, body, wrong):
    secret = secrets.token_urlsafe(32)
    with db(True, person["tenant"]) as c:
        # The share lock orders this against a password change: either the change commits
        # first and the hash no longer matches, or it waits and then deletes this session.
        if not c.execute(
            "select 1 from users where id=%s and secret=%s and state='active' for share",
            (person["id"], verified),
        ).fetchone():
            fail(401, wrong)
        c.execute(
            "insert into sessions(digest,user_id,tenant_id,expires) values(%s,%s,%s,now()+interval '12 hours')",
            (digest(secret), person["id"], person["tenant"]),
        )
        record(c, person, "sign_in")
    res = JSONResponse(body)
    res.set_cookie(
        cookie(request), secret, httponly=True, samesite="strict", max_age=43200
    )
    return res


@app.post("/api/session/recover")
def recover(body: Recover, request: Request):
    """One answer for an unknown name, a wrong code and a spent code, at the same cost."""
    name, stamp = body.name.lower(), now()
    throttle(name, stamp)
    with db() as c:
        r = c.execute("select * from cadence_local_user(%s)", (body.name,)).fetchone()
    try:
        if not r or not r["recovery"]:
            ph.hash(plain(body.code))
            fail(401, WRONG_CODE)
        ph.verify(r["recovery"], plain(body.code))
    except VerificationError:
        fail(401, WRONG_CODE)
    release(name, stamp)
    code = recovery_code()
    hashed, rotated = ph.hash(body.password), ph.hash(plain(code))
    with db(True, r["tenant"]) as c:
        if not c.execute(
            "update users set secret=%s,recovery=%s,must_change=false where id=%s and recovery=%s",
            (hashed, rotated, r["id"], r["recovery"]),
        ).rowcount:
            fail(401, WRONG_CODE)
        c.execute("delete from sessions where user_id=%s", (r["id"],))
        record(c, r, "recovery_used")
    return begin(
        request,
        r,
        hashed,
        {"name": r["name"], "role": r["role"], "change": False, "recovery": code},
        WRONG_CODE,
    )


@app.delete("/api/session")
def logout(request: Request):
    person = session(request)
    if person:
        with db(True, person["tenant"]) as c:
            c.execute("delete from sessions where digest=%s", (digest(token(request)),))
            record(c, person, "sign_out")
    live.close(login=digest(token(request)))
    response = JSONResponse({})
    response.delete_cookie(cookie(request))
    return response


def serialize(c, owner):
    """Make one owner's enqueues wait for each other, so two cannot pass the cap together."""
    c.execute("select 1 from users where id=%s for update", (owner["id"],))


def check_queue(c, owner):
    mine = c.execute(
        "select count(*) n from lessons where owner_id=%s and state in ('queued','running')",
        (owner["id"],),
    ).fetchone()["n"]
    total = c.execute("select cadence_load() n").fetchone()["n"]
    if mine >= 3:
        fail(
            429,
            "Three of your lessons are still being analyzed. Try again when one finishes.",
        )
    if total >= 8:
        fail(
            429,
            "Several lessons are still being analyzed. Try again in a few minutes.",
        )


_AUTH = Depends(auth)
_SIGNED = Depends(signed)


def admin(person=_AUTH):
    if person["role"] != "admin":
        fail(403, "Only the workspace admin can do this.")
    return person


_ADMIN = Depends(admin)
_RECORDING = File()
_NOTES = File()


def check_password(person, password, wrong):
    """Throttled like sign-in, so a borrowed session cannot be used to guess the password."""
    name, stamp = person["name"].lower(), now()
    throttle(name, stamp)
    with db(tenant=person["tenant"]) as c:
        r = c.execute(
            "select secret,recovery from users where id=%s", (person["id"],)
        ).fetchone()
    try:
        ph.verify(r["secret"], password)
    except VerificationError:
        fail(403, wrong)
    release(name, stamp)
    return r


@app.post("/api/account/password")
def change_password(body: NewPassword, request: Request, person=_SIGNED):
    if body.password == body.current:
        fail(422, "Choose a password different from your current one.")
    old = check_password(person, body.current, "Check your current password.")
    hashed = ph.hash(body.password)
    # An account an admin created has no code until its owner picks a password.
    code = None if old["recovery"] else recovery_code()
    recovery = ph.hash(plain(code)) if code else old["recovery"]
    with db(True, person["tenant"]) as c:
        # Comparing the old hash makes two concurrent changes settle on one password.
        if not c.execute(
            "update users set secret=%s,recovery=%s,must_change=false where id=%s and secret=%s",
            (hashed, recovery, person["id"], old["secret"]),
        ).rowcount:
            fail(409, "Your password was changed in another window. Sign in again.")
        c.execute(
            "delete from sessions where user_id=%s and digest<>%s",
            (person["id"], digest(token(request))),
        )
        record(c, person, "password_changed")
    return {"recovery": code} if code else {}


def remove_member(c, uid):
    """Sign the member out and hand their lessons to the sweeper, which deletes the account after."""
    removed = c.execute(
        "update users set state='deleting' where id=%s and state='active' returning name",
        (uid,),
    ).fetchone()
    if not removed:
        fail(404, "Member unavailable.")
    c.execute("delete from sessions where user_id=%s", (uid,))
    # Jobs before lessons, the order the worker locks them in.
    c.execute(
        "update jobs set state='cancelled',lease_until=null,updated=now()"
        " where state in ('queued','running') and lesson_id in (select id from lessons where owner_id=%s)",
        (uid,),
    )
    c.execute(
        "update lessons set state='deleting' where owner_id=%s and state<>'deleting'",
        (uid,),
    )
    return removed["name"]


def remove_workspace(c, tenant):
    c.execute("update tenants set state='deleting' where id=%s", (tenant,))
    c.execute(
        "update users set state='deleting' where tenant_id=%s and state='active'",
        (tenant,),
    )
    c.execute("delete from sessions where tenant_id=%s", (tenant,))
    c.execute(
        "update jobs set state='cancelled',lease_until=null,updated=now()"
        " where tenant_id=%s and state in ('queued','running')",
        (tenant,),
    )
    c.execute(
        "update lessons set state='deleting' where tenant_id=%s and state<>'deleting'",
        (tenant,),
    )


def gone(request):
    live.close(login=digest(token(request)))
    response = JSONResponse({"queued": True})
    response.delete_cookie(cookie(request))
    return response


@app.delete("/api/account")
def delete_account(body: Confirm, request: Request, person=_AUTH):
    check_password(person, body.password, "Check your password.")
    with db(True, person["tenant"]) as c:
        if person["role"] != "admin":
            name = remove_member(c, person["id"])
            record(c, person, "account_deleted", person["id"], name=name)
        elif c.execute(
            "select 1 from users where state='active' and id<>%s limit 1",
            (person["id"],),
        ).fetchone():
            fail(
                409,
                "Remove the other members first, or delete the whole workspace.",
            )
        else:
            remove_workspace(c, person["tenant"])
    return gone(request)


@app.delete("/api/workspace")
def delete_workspace(body: Confirm, request: Request, person=_ADMIN):
    check_password(person, body.password, "Check your password.")
    with db(True, person["tenant"]) as c:
        remove_workspace(c, person["tenant"])
    return gone(request)


WORKSPACE = "select name,retention_days,raw_retention_hours from tenants where id=%s"


@app.get("/api/workspace")
def workspace(person=_AUTH):
    with db(tenant=person["tenant"]) as c:
        return c.execute(WORKSPACE, (person["tenant"],)).fetchone()


@app.patch("/api/workspace")
def set_retention(body: Retention, person=_ADMIN):
    if body.password is not None:
        check_password(person, body.password, "Check your password.")
    with db(True, person["tenant"]) as c:
        old = c.execute(
            "select retention_days from tenants where id=%s for update",
            (person["tenant"],),
        ).fetchone()["retention_days"]
        if body.retention_days < old and body.password is None:
            fail(403, "Enter your password to keep lessons for less time.")
        c.execute(
            "update tenants set retention_days=%s where id=%s",
            (body.retention_days, person["tenant"]),
        )
        record(c, person, "retention_changed", before=old, after=body.retention_days)
        return c.execute(WORKSPACE, (person["tenant"],)).fetchone()


MEMBER = "select id::text id,name,role,must_change pending,extract(epoch from created)::bigint created from users"


@app.get("/api/members")
def members(person=_ADMIN, offset: Annotated[int, Query(ge=0, le=1_000_000)] = 0):
    with db(tenant=person["tenant"]) as c:
        rows = c.execute(
            MEMBER
            + " where state='active' order by users.created,users.id limit 51 offset %s",
            (offset,),
        ).fetchall()
    return {"items": rows[:50], "more": len(rows) > 50}


@app.post("/api/members", status_code=201)
def add_member(body: NewMember, person=_ADMIN):
    name, stamp = body.name.lower(), now()
    throttle(name, stamp)
    uid = uuid.uuid4()
    hashed = ph.hash(body.password)
    with db(True, person["tenant"]) as c:
        if not c.execute(
            "insert into users(id,tenant_id,issuer,subject,name,secret,role,must_change) values(%s,%s,'local',%s,%s,%s,'teacher',true) on conflict (issuer,subject) do nothing",
            (uid, person["tenant"], body.name.lower(), body.name, hashed),
        ).rowcount:
            fail(409, "That username is taken. Try another one.")
        record(c, person, "member_created", uid, name=body.name)
    release(name, stamp)
    with db(tenant=person["tenant"]) as c:
        return c.execute(MEMBER + " where id=%s", (uid,)).fetchone()


@app.delete("/api/members/{uid}")
def drop_member(uid: str, body: Confirm, person=_ADMIN):
    if not data.is_id(uid):
        fail(404, "Member unavailable.")
    if uid == str(person["id"]):
        fail(409, "To remove your own account, use Delete account.")
    check_password(person, body.password, "Check your password.")
    with db(True, person["tenant"]) as c:
        record(c, person, "member_removed", uid, name=remove_member(c, uid))
    return {"queued": True}


@app.post("/api/members/{uid}/password")
def reset_member(uid: str, body: MemberReset, person=_ADMIN):
    if not data.is_id(uid):
        fail(404, "Member unavailable.")
    if uid == str(person["id"]):
        fail(409, "To change your own password, use Change password.")
    check_password(person, body.password, "Check your password.")
    hashed = ph.hash(body.temporary)
    with db(True, person["tenant"]) as c:
        # A sign-in in flight with the old password fails begin()'s hash check.
        member = c.execute(
            "update users set secret=%s,must_change=true where id=%s and state='active' and role='teacher' returning name",
            (hashed, uid),
        ).fetchone()
        if not member:
            fail(404, "Member unavailable.")
        c.execute("delete from sessions where user_id=%s", (uid,))
        record(c, person, "member_reset", uid, name=member["name"])
        return c.execute(MEMBER + " where id=%s", (uid,)).fetchone()


@app.get("/api/upload/space")
def upload_space(size: Annotated[int, Query(ge=0, le=CAP)], owner=_AUTH):
    ok = enough_space(size)
    return {"ok": ok, "detail": None if ok else NO_SPACE}


def measure(path):
    """The video's length, read in its own process as analysis is, so a hostile file cannot take the service down."""
    try:
        done = subprocess.run(
            [sys.executable, "-m", "service.signals", "--probe", str(path)],
            capture_output=True,
            cwd=ROOT,
            timeout=PROBE_SECONDS,
            check=False,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    except subprocess.TimeoutExpired:
        fail(
            503,
            "Checking this video took too long. Try again when the computer is less busy.",
        )
    try:
        found = json.loads(done.stdout)
    except ValueError:
        logger.warning("probe_error code=%s", done.returncode)
        found = Failure("unreadable").record()
    if "reason" in found:
        status = 415 if found["reason"] == "unreadable" else 422
        fail(status, message(Failure(**found)))
    return round(found["duration"], 2)


@app.post("/api/upload", status_code=202)
def upload(
    profile: str = Form(),
    consent: Literal["yes"] = Form(),
    recording: UploadFile = _RECORDING,
    key: str = Header(alias="Idempotency-Key", pattern="^[a-z0-9-]{12,64}$"),
    owner=_AUTH,
):
    p = parse_profile(profile)
    tenant = owner["tenant"]
    with db(tenant=tenant) as c:
        r = earlier(c, owner, key)
        if r:
            return r
        check_queue(c, owner)
    uid = uuid.uuid4()
    raw = f"{tenant}/{uid}/upload"
    keep = False
    try:
        size, duration = receive(recording, raw)
        with db(True, tenant) as c:
            serialize(c, owner)
            r = earlier(c, owner, key)
            if r:
                return r
            check_queue(c, owner)
            c.execute(
                "insert into lessons(id,tenant_id,owner_id,request,state,stage,profile,media,consent,consented) values(%s,%s,%s,%s,'queued','Queued',%s,%s,%s,now())",
                (
                    uid,
                    tenant,
                    owner["id"],
                    key,
                    Jsonb(p.model_dump()),
                    Jsonb({"upload": raw, "bytes": size, "duration": duration}),
                    CONSENT,
                ),
            )
            queue.enqueue(c, tenant, uid)
            record(c, owner, "upload", uid)
        keep = True
        return {"id": str(uid)}
    finally:
        if not keep:
            data.store.delete(raw)


def parse_profile(profile):
    try:
        return Profile.model_validate_json(profile)
    except ValidationError:
        fail(422, "Check your course name, glossary and quiz choices.")


def receive(recording, raw):
    """Check an uploaded recording and store it under raw; returns its size and length."""
    size = recording.size or 0
    if size < 12:
        fail(400, "This file is empty.")
    if size > CAP:
        fail(413, "Use a file up to 2 GB.")
    if shutil.disk_usage(data.HOME).free < size + 4 * 1024**3:
        fail(507, NO_SPACE)
    sample = recording.file.read(12)
    recording.file.seek(0)
    if not video_header(sample):
        fail(415, "Use MP4, MOV or WebM.")
    with data.scratch_folder() as folder:
        with open(folder / "input", "wb") as out:
            shutil.copyfileobj(recording.file, out, 1024 * 1024)
        duration = measure(folder / "input")
        with open(folder / "input", "rb") as f:
            data.store.put(raw, f)
    return size, duration


@app.post("/api/notes")
def import_notes(file: UploadFile = _NOTES, owner=_AUTH):
    name = (file.filename or "").lower()
    suffix = next((s for s in notes.SUFFIXES if name.endswith(s)), None)
    if not suffix:
        fail(415, "Use a .txt, .md, .docx or .pdf file.")
    if (file.size or 0) > notes.MAX_BYTES:
        fail(413, "Use a notes file up to 5 MB.")
    with data.scratch_folder() as folder:
        path = folder / ("notes" + suffix)
        path.write_bytes(file.file.read())
        try:
            done = subprocess.run(
                [sys.executable, "-m", "service.notes", str(path)],
                capture_output=True,
                cwd=ROOT,
                timeout=NOTES_SECONDS,
                check=False,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except subprocess.TimeoutExpired:
            fail(422, "Reading this file took too long. Paste the text instead.")
    try:
        found = json.loads(done.stdout)
    except ValueError:
        logger.warning("notes_error code=%s", done.returncode)
        fail(415, notes.UNREADABLE)
    if "error" in found:
        fail(422, found["error"])
    with db(True, owner["tenant"]) as c:
        record(c, owner, "notes_imported", kind=suffix)
    return found


@app.post("/api/checkins", status_code=201)
def plan_checkin(
    p: Profile,
    key: str = Header(alias="Idempotency-Key", pattern="^[a-z0-9-]{12,64}$"),
    owner=_AUTH,
):
    with db(True, owner["tenant"]) as c:
        serialize(c, owner)
        r = earlier(c, owner, key)
        if r:
            return r
        uid = uuid.uuid4()
        c.execute(
            "insert into lessons(id,tenant_id,owner_id,request,state,stage,profile) values(%s,%s,%s,%s,'planned','No recording yet',%s)",
            (uid, owner["tenant"], owner["id"], key, Jsonb(p.model_dump())),
        )
        record(c, owner, "checkin_planned", uid)
    return {"id": str(uid)}


@app.get("/api/lesson/{uid}/setup")
def setup(uid: str, owner=_AUTH):
    """What a lesson without a report can show: its profile and the replies so far."""
    with db(True, owner["tenant"]) as c:
        r = lesson(c, uid, owner)
        replies = lesson_replies(c, uid)
        viewed(c, owner, uid)
    return {"id": uid, "rev": r["rev"], "profile": r["profile"], "replies": replies}


def takes_recording(c, r, p):
    """Fail unless the lesson is waiting for a recording and p keeps any answered question."""
    if r["state"] != "planned" and not (
        r["state"] == "failed" and not retryable(r["failure"])
    ):
        fail(409, "This lesson already has a recording.")
    keep_question(lesson_replies(c, r["id"]), r["profile"], p)


@app.post("/api/lesson/{uid}/recording", status_code=202)
def attach(
    uid: str,
    profile: str = Form(),
    consent: Literal["yes"] = Form(),
    recording: UploadFile = _RECORDING,
    key: str = Header(alias="Idempotency-Key", pattern="^[a-z0-9-]{12,64}$"),
    owner=_AUTH,
):
    p = parse_profile(profile).model_dump()
    tenant = owner["tenant"]
    with db(tenant=tenant) as c:
        r = lesson(c, uid, owner)
        if earlier(c, owner, key) == {"id": uid}:
            return {"id": uid}
        takes_recording(c, r, p)
        check_queue(c, owner)
    # A name of its own, so a second attempt cannot overwrite or delete the first one's file.
    raw = f"{tenant}/{uid}/upload-{secrets.token_hex(8)}"
    keep = False
    try:
        size, duration = receive(recording, raw)
        with db(True, tenant) as c:
            serialize(c, owner)
            r = lesson(c, uid, owner)
            if earlier(c, owner, key) == {"id": uid}:
                return {"id": uid}
            takes_recording(c, r, p)
            check_queue(c, owner)
            c.execute(
                # Retention counts from the recording, as it does for a lesson uploaded directly.
                "update lessons set state='queued',stage='Queued',progress=0,attempt=0,failure=null,created=now(),request=%s,profile=%s,media=%s,consent=%s,consented=now(),rev=rev+1 where id=%s",
                (
                    key,
                    Jsonb(p),
                    Jsonb({"upload": raw, "bytes": size, "duration": duration}),
                    CONSENT,
                    uid,
                ),
            )
            queue.enqueue(c, tenant, uid)
            record(c, owner, "upload", uid)
        keep = True
    finally:
        if not keep:
            data.store.delete(raw)
    if "upload" in r["media"]:
        data.store.delete(r["media"]["upload"])
    live.close(uid=uid)
    return {"id": uid}


def video_header(sample):
    return sample[4:8] == b"ftyp" or sample.startswith(b"\x1aE\xdf\xa3")


def earlier(c, owner, key):
    r = c.execute(
        "select id::text from lessons where owner_id=%s and request=%s",
        (owner["id"], key),
    ).fetchone()
    return r and {"id": r["id"]}


@app.post("/api/uploads")
def start_upload(b: NewUpload, owner=_AUTH):
    tenant = owner["tenant"]
    uid = uuid.uuid4()
    raw = f"{tenant}/{uid}/upload"
    with db(True, tenant) as c:
        serialize(c, owner)
        check_queue(c, owner)
        if (
            c.execute(
                "select count(*) n from lessons where owner_id=%s and state='uploading'",
                (owner["id"],),
            ).fetchone()["n"]
            >= 3
        ):
            fail(
                429,
                "Three of your uploads are still unfinished. Finish or cancel one, then try again.",
            )
        # The row comes first, so the sweeper can always find what the bucket holds.
        c.execute(
            "insert into lessons(id,tenant_id,owner_id,state,stage,media) values(%s,%s,%s,'uploading','Uploading',%s)",
            (uid, tenant, owner["id"], Jsonb({"upload": raw, "bytes": b.bytes})),
        )
    try:
        upload, parts = data.store.start(raw, b.bytes, PART, b.type)
        with db(True, tenant) as c:
            c.execute(
                "update lessons set media=media||%s where id=%s",
                (Jsonb({"multipart": upload}), uid),
            )
    except Exception:
        discard(tenant, uid)
        raise
    return {
        "upload": str(uid),
        "parts": [{"n": n, "url": url} for n, url in parts],
        "part_size": PART,
    }


@app.post("/api/uploads/{upload}/complete", status_code=202)
def complete_upload(
    upload: str,
    profile: str = Form(),
    consent: Literal["yes"] = Form(),
    etags: str = Form(),
    key: str = Header(alias="Idempotency-Key", pattern="^[a-z0-9-]{12,64}$"),
    owner=_AUTH,
):
    try:
        p = Profile.model_validate_json(profile)
    except ValidationError:
        fail(422, "Check your course name, glossary and quiz choices.")
    try:
        parts = sorted((x.n, x.etag) for x in PARTS.validate_json(etags))
    except ValidationError:
        parts = []
    if not parts or len({n for n, _ in parts}) != len(parts):
        fail(
            422,
            "Check that you’ve filled in each required field and selected a supported file.",
        )
    tenant = owner["tenant"]
    with db(tenant=tenant) as c:
        r = earlier(c, owner, key)
        if r:
            return r
        media = pending(c, upload, owner)
    raw = media["upload"]
    try:
        data.store.finish(raw, media["multipart"], parts)
    except storage.Rejected:
        fail(400, "The upload did not finish. Try again.")
    size = data.store.size(raw) or 0
    if size != media["bytes"]:
        discard(tenant, upload)
        fail(400, "The upload did not finish. Try again.")
    if size < 12 or size > CAP or not video_header(data.store.read(raw, 12)):
        discard(tenant, upload)
        if size < 12:
            fail(400, "This file is empty.")
        if size > CAP:
            fail(413, "Use a file up to 2 GB.")
        fail(415, "Use MP4, MOV or WebM.")
    with data.scratch_folder() as folder:
        data.store.get(raw, folder / "input")
        try:
            duration = measure(folder / "input")
        except HTTPException as e:
            # A timed out check says nothing about the file, so completing again may work.
            if e.status_code != 503:
                discard(tenant, upload)
            raise
    with db(True, tenant) as c:
        serialize(c, owner)
        r = earlier(c, owner, key)
        if r:
            return r
        check_queue(c, owner)
        if not c.execute(
            "update lessons set state='queued',stage='Queued',request=%s,profile=%s,created=now(),media=(media-'multipart')||%s,consent=%s,consented=now() where id=%s and owner_id=%s and state='uploading'",
            (
                key,
                Jsonb(p.model_dump()),
                Jsonb({"bytes": size, "duration": duration}),
                CONSENT,
                upload,
                owner["id"],
            ),
        ).rowcount:
            fail(404, "Upload unavailable.")
        queue.enqueue(c, tenant, upload)
        record(c, owner, "upload", upload)
    return {"id": upload}


@app.delete("/api/uploads/{upload}")
def abort_upload(upload: str, owner=_AUTH):
    with db(tenant=owner["tenant"]) as c:
        media = pending(c, upload, owner)
    data.store.abort(media["upload"], media["multipart"])
    discard(owner["tenant"], upload)
    return {"queued": True}


def discard(tenant, upload):
    with db(True, tenant) as c:
        c.execute(
            "update lessons set state='deleting' where id=%s and state='uploading'",
            (upload,),
        )


@app.get("/api/lessons")
def listing(owner=_AUTH, offset: Annotated[int, Query(ge=0, le=1_000_000)] = 0):
    with db(tenant=owner["tenant"]) as c:
        rows = c.execute(
            """select id::text id,extract(epoch from created)::bigint created,state,progress,stage,profile,
            failure,coalesce(report->'duration',media->'duration') duration,report->'voice'->'span' span,report->'rate' rate,report->'visibility' visibility,
            (select count(*) from replies r where r.lesson_id=l.id) replies,
            (select count(*) from replies r where r.lesson_id=l.id and (r.body->>'clarity')::int>=4) clear,
            (select count(*) from replies r where r.lesson_id=l.id and r.body->>'answer' is not null) attempts,
            (select count(*) from replies r where r.lesson_id=l.id and r.body->'answer'=l.profile->'correct') correct
            from lessons l where owner_id=%s and state not in ('deleting','uploading') order by l.created desc,l.id desc limit 51 offset %s""",
            (owner["id"], offset),
        ).fetchall()
    for row in rows:
        row["retryable"] = retryable(row.pop("failure"))
    return {"items": rows[:50], "more": len(rows) > 50}


def build(uid, rev, p, d, replies, votes, prefs):
    cards = plan(d, p, replies, prefs)
    return {
        "id": uid,
        "rev": rev,
        "profile": p,
        "report": d,
        "cards": cards,
        "replies": replies,
        "votes": votes,
    }


@lru_cache(maxsize=1)
def demo():
    p = Profile(
        title="Surface tension in space",
        course="Grade 9",
        subject="Physics",
        familiar="gravity",
        glossary="polar = having slightly positive and negative ends\\nmolecules = groups of atoms joined by chemical bonds".replace(
            "\\n", "\n"
        ),
        question="What helps a water strider stay on the surface?",
        choices=["Surface tension", "Magnetism", "Evaporation"],
    ).model_dump()
    d = enrich(json.loads((ROOT / "assets/example.json").read_text()), p)
    replies = [
        {
            "id": str(i),
            "clarity": 5 if i % 3 else 3,
            "feeling": ["Interested", "Interested", "Neutral", "Unsure"][i % 4],
            "term": "surface tension" if i < 4 else "microgravity" if i < 6 else "",
            "text": "",
            "tone": "",
            "phrase": "skin on water" if i in (0, 2) else "",
            "answer": 1 if i in (0, 5, 7) else 0,
        }
        for i in range(12)
    ]
    return build("example", 1, p, d, replies, {}, {})


@app.get("/api/lesson/{uid}")
def get_lesson(uid: str, request: Request):
    if uid == "example":
        return demo()
    owner = auth(request)
    doc = detail(uid, owner)
    with db(True, owner["tenant"]) as c:
        viewed(c, owner, uid)
    return doc


def viewed(c, owner, uid):
    """Pages refetch a lesson on every live reply; one entry per person per ten minutes."""
    if not c.execute(
        "select 1 from audit where user_id=%s and target=%s and action='lesson_viewed' and at>now()-interval '10 minutes'",
        (owner["id"], uid),
    ).fetchone():
        record(c, owner, "lesson_viewed", uid)


def lesson_replies(c, uid):
    return [
        v["body"]
        for v in c.execute(
            "select body from replies where lesson_id=%s order by seq desc", (uid,)
        )
    ]


def keep_question(replies, old, p):
    if replies and any(
        p[k] != old.get(k, "") for k in ["question", "choices", "correct", "checkTerm"]
    ):
        fail(
            409,
            "This question already has replies. You can change it only after clearing those replies.",
        )


def detail(uid, owner):
    with db(tenant=owner["tenant"]) as c:
        r = lesson(c, uid, owner)
        if r["state"] != "ready":
            fail(409, "Analysis has not finished.")
        replies = lesson_replies(c, uid)
        votes = {
            v["item"]: v["value"]
            for v in c.execute(
                "select item,value from votes where lesson_id=%s", (uid,)
            )
        }
        prefs = {
            v["kind"]: (v["up"], v["down"])
            for v in c.execute(
                "select kind,count(*) filter (where value=1) up,count(*) filter (where value=-1) down from votes join lessons on votes.lesson_id=lessons.id where owner_id=%s group by kind",
                (owner["id"],),
            )
        }
    return build(uid, r["rev"], r["profile"], r["report"], replies, votes, prefs)


def flag_key(item):
    """Names a conflict by what was said and the statement it was checked against."""
    return hashlib.sha256(
        (item["text"] + "\n" + item["reference"]).encode()
    ).hexdigest()


@app.put("/api/lesson/{uid}/dismissed/{flag}")
def dismiss(uid: str, flag: Flag, owner=_AUTH):
    with db(True, owner["tenant"]) as c:
        lesson(c, uid, owner)
        c.execute(
            "update lessons set dismissed=array_append(array_remove(dismissed,%s),%s) where id=%s",
            (flag, flag, uid),
        )
        record(c, owner, "flag_dismissed", uid, flag=flag)
    return {"dismissed": True}


@app.delete("/api/lesson/{uid}/dismissed/{flag}")
def restore(uid: str, flag: Flag, owner=_AUTH):
    with db(True, owner["tenant"]) as c:
        lesson(c, uid, owner)
        c.execute(
            "update lessons set dismissed=array_remove(dismissed,%s) where id=%s",
            (flag, uid),
        )
        record(c, owner, "flag_restored", uid, flag=flag)
    return {"dismissed": False}


@app.get("/api/lesson/{uid}/simplify")
def simplify(uid: str, request: Request, rev: int, start: int = 0):
    # No caller-provided transcript, references, or raw model prompts.
    owner = None if uid == "example" else auth(request)
    doc = demo() if uid == "example" else detail(uid, owner)
    if doc["rev"] != rev:
        fail(
            409, "The lesson has changed. Open it again to get the latest suggestions."
        )
    rows = explain.units(doc["report"])
    if not 0 <= start <= len(rows):
        fail(422, "Unknown passage.")
    response = {
        "total": len(rows),
        "evidence": explain.evidence(doc),
        "uncertain": sum(r["uncertain"] for r in rows),
    }
    if uid == "example":
        cached = json.loads(
            (ROOT / "assets/example-suggestions.json").read_text(encoding="utf8")
        )
        return {
            **response,
            "next": len(rows),
            "items": [a for a in cached[start:] if a],
        }
    with db(tenant=owner["tenant"]) as c:
        cached = {
            r["position"]: r["body"]
            for r in c.execute(
                "select position,body from explanations where lesson_id=%s and position>=%s order by position limit 80",
                (uid, start),
            )
        }
    items = []
    generated = []
    cursor = start
    # Return incremental results so even a long lecture can be opened immediately.
    for index in range(start, min(start + 80, len(rows))):
        if index not in cached:
            if len(generated) >= 4:
                break
            cached[index] = explain.analyze(rows[index], doc["report"], doc["profile"])
            generated.append((uid, owner["tenant"], index, Jsonb(cached[index])))
        if cached[index]:
            items.append(cached[index])
        cursor = index + 1
    with db(True, owner["tenant"]) as c:
        row = lesson(c, uid, owner)
        if row["rev"] != rev:
            fail(409, "The lesson has changed. Open it again.")
        c.cursor().executemany(
            "insert into explanations(lesson_id,tenant_id,position,body) values(%s,%s,%s,%s) on conflict do nothing",
            generated,
        )
    for n, item in enumerate(items):
        if item.get("conflict"):
            key = flag_key(item)
            items[n] = {**item, "flag": key, "dismissed": key in row["dismissed"]}
    return {**response, "items": items, "next": cursor}


@app.get("/api/video/{uid}")
def video(uid: str, request: Request):
    if uid == "example":
        return FileResponse(ROOT / "assets/example.mp4")
    owner = auth(request)
    with db(tenant=owner["tenant"]) as c:
        r = lesson(c, uid, owner)
        if r["state"] != "ready":
            fail(409, "Not ready.")
    play = r["media"].get("play")
    if not play or data.store.size(play) is None:
        fail(404, "The video file is missing.")
    return data.store.serve(play, "video/mp4")


@app.delete("/api/lesson/{uid}")
def remove(uid: str, owner=_AUTH):
    with db(True, owner["tenant"]) as c:
        # Jobs before the lesson, the order the worker locks them in. A 404 below rolls this back.
        if data.is_id(uid):
            queue.cancel(c, uid)
        lesson(c, uid, owner)
        c.execute("update lessons set state='deleting' where id=%s", (uid,))
        record(c, owner, "lesson_deleted", uid)
    live.close(uid=uid)
    return {"queued": True}


@app.post("/api/lesson/{uid}/retry")
def retry(uid: str, owner=_AUTH):
    with db(True, owner["tenant"]) as c:
        serialize(c, owner)
        r = lesson(c, uid, owner)
        if r["state"] != "failed":
            fail(409, "Only failed lessons can be retried.")
        if not retryable(r["failure"]):
            fail(409, "Trying again will not help with this recording. Upload another.")
        check_queue(c, owner)
        c.execute(
            "update lessons set state='queued',stage='Queued',progress=0,attempt=0,failure=null where id=%s",
            (uid,),
        )
        queue.enqueue(c, owner["tenant"], uid)
    return {"id": uid}


@app.patch("/api/lesson/{uid}")
def edit(uid: str, b: Settings, owner=_AUTH):
    original = detail(uid, owner)
    p = b.profile.model_dump()
    old = original["profile"]
    if old["region"] != p["region"]:
        fail(
            409,
            "To change where we look for hands, upload the video again and choose a different area.",
        )
    keep_question(original["replies"], old, p)
    d = original["report"]
    enriched = enrich(d, p)
    with live.lock, db(True, owner["tenant"]) as c:
        if live.current and live.current.uid == uid:
            fail(409, "End the live check-in before changing class settings.")
        if lesson(c, uid, owner)["rev"] != b.rev:
            fail(409, "Another edit was saved. Refresh and retry.")
        c.execute(
            "update lessons set rev=rev+1,profile=%s,report=%s where id=%s",
            (Jsonb(p), Jsonb(enriched), uid),
        )
        c.execute("delete from votes where lesson_id=%s", (uid,))
        c.execute("delete from explanations where lesson_id=%s", (uid,))
    return detail(uid, owner)


@app.patch("/api/lesson/{uid}/transcript")
def correct_transcript(uid: str, b: Corrections, owner=_AUTH):
    original = detail(uid, owner)
    report = original["report"]
    changed = 0
    for item in b.items:
        if item.index >= len(report["segments"]):
            fail(422, "That line is not in this transcript.")
        text = " ".join(item.text.split())
        if not text:
            fail(422, "A line can’t be left empty.")
        line = report["segments"][item.index]
        if text != line["text"].strip():
            # The teacher has read it, so it is no longer in doubt.
            line.update(text=text, edited=True, verify=False)
            changed += 1
    enriched = enrich(report, original["profile"])
    with db(True, owner["tenant"]) as c:
        if lesson(c, uid, owner)["rev"] != b.rev:
            fail(409, "Another edit was saved. Refresh and retry.")
        c.execute(
            "update lessons set rev=rev+1,report=%s where id=%s",
            (Jsonb(enriched), uid),
        )
        # Passages are built from the text, so saved suggestions no longer line up.
        c.execute("delete from explanations where lesson_id=%s", (uid,))
        record(c, owner, "transcript_edited", uid, lines=changed)
    return detail(uid, owner)


@app.post("/api/lesson/{uid}/responses")
def respond(uid: str, b: Batch, owner=_AUTH):
    original = detail(uid, owner)
    if any(
        r.answer is not None and not original["profile"]["question"] for r in b.items
    ):
        fail(422, "Add a question in Class settings before importing answers.")
    allowed = {term["term"] for term in original["report"]["terms"]}
    if any(
        set(r.understood) - allowed or (r.term and r.term not in allowed)
        for r in b.items
    ):
        fail(
            422,
            "This response refers to different lesson vocabulary. Use a new check-in form.",
        )
    texts = [r.text for r in b.items if r.text]
    try:
        tones = iter(sentiment(texts) if texts else [])
    except Exception:  # noqa: BLE001 - isolate failures across native inference and worker boundaries
        logger.warning("sentiment_unavailable")
        tones = iter(["Uncertain"] * len(texts))
    with live.lock:
        with db(True, owner["tenant"]) as c:
            if lesson(c, uid, owner)["rev"] != b.rev:
                fail(409, "Refresh and import the responses again.")
            inserted = 0
            for item in b.items:
                row = {**item.model_dump(), "tone": next(tones) if item.text else ""}
                inserted += c.execute(
                    "insert into replies(lesson_id,tenant_id,id,body) values(%s,%s,%s,%s) on conflict do nothing",
                    (uid, owner["tenant"], item.id, Jsonb(row)),
                ).rowcount
            c.execute("update lessons set rev=rev+1 where id=%s", (uid,))
        if live.current and live.current.uid == uid:
            live.current.sent += inserted
    return detail(uid, owner)


@app.delete("/api/lesson/{uid}/responses")
def erase_replies(uid: str, owner=_AUTH):
    with live.lock, db(True, owner["tenant"]) as c:
        lesson(c, uid, owner)
        live.close(uid=uid)
        c.execute("delete from replies where lesson_id=%s", (uid,))
        c.execute("update lessons set rev=rev+1 where id=%s", (uid,))
    return detail(uid, owner)


@app.put("/api/lesson/{uid}/vote")
def vote(uid: str, b: Vote, owner=_AUTH):
    cards = detail(uid, owner)["cards"]
    kind = next((x["kind"] for x in cards if x["id"] == b.item), None)
    if not kind:
        fail(404, "Review this lesson again.")
    with db(True, owner["tenant"]) as c:
        lesson(c, uid, owner)
        if b.value:
            c.execute(
                "insert into votes(lesson_id,tenant_id,item,kind,value) values(%s,%s,%s,%s,%s) on conflict (lesson_id,item) do update set kind=excluded.kind,value=excluded.value",
                (uid, owner["tenant"], b.item, kind, b.value),
            )
        else:
            c.execute("delete from votes where lesson_id=%s and item=%s", (uid, b.item))
    return detail(uid, owner)


class StartRoom(Base):
    address: str = Field(max_length=15)
    rev: int


@app.get("/api/live/networks")
def networks(owner=_AUTH):
    labels = live.interfaces()
    return {"addresses": list(labels), "labels": labels}


@app.get("/api/live")
def room_status(owner=_AUTH):
    return live.status(owner)


def checking_in(uid):
    room = live.current
    return bool(room and room.uid == uid)


@app.post("/api/lesson/{uid}/live")
def open_room(uid: str, request: Request, body: StartRoom, owner=_AUTH):
    already = checking_in(uid)
    status = live.start(
        owner,
        digest(token(request)),
        uid,
        body.address,
        body.rev,
        Reply,
    )
    if not already:
        with db(True, owner["tenant"]) as c:
            record(c, owner, "checkin_started", uid)
    return status


def room_ended(room):
    """Rooms also end on sign-out, deletion, expiry or a lost session, off any request."""
    try:
        with db(True, room.tenant) as c:
            who = c.execute(
                "select name from users where id=%s", (room.owner,)
            ).fetchone()
            person = {
                "id": room.owner,
                "tenant": room.tenant,
                "name": who and who["name"],
            }
            record(c, person, "checkin_stopped", room.uid)
    except psycopg.Error:
        logger.exception("checkin_audit_failed")


live.ended = room_ended


@app.delete("/api/lesson/{uid}/live")
def close_room(uid: str, owner=_AUTH):
    with db(tenant=owner["tenant"]) as c:
        lesson(c, uid, owner)
    live.close(uid=uid)
    return {"active": False}


class Export(Base):
    kind: Literal["report", "script", "captions", "notes"]


@app.post("/api/lesson/{uid}/export")
def exported(uid: str, b: Export, owner=_AUTH):
    """Exports are built in the browser, which reports each one here for the audit log."""
    with db(True, owner["tenant"]) as c:
        lesson(c, uid, owner)
        record(c, owner, "export", uid, kind=b.kind)
    return {}


@app.get("/api/audit")
def audit(
    person=_ADMIN, before: Annotated[int | None, Query(ge=1, le=2**63 - 1)] = None
):
    with db(tenant=person["tenant"]) as c:
        rows = c.execute(
            """select id,extract(epoch from at)::bigint at,actor,action,target::text target,detail from audit
            where %s::bigint is null or id<%s order by id desc limit 51""",
            (before, before),
        ).fetchall()
    return {"items": rows[:50], "next": rows[49]["id"] if len(rows) > 50 else None}


@app.get("/health")
def health(request: Request):
    with db() as c:
        c.execute("select 1")
    ok = request.app.state.worker.is_alive() and all(
        (ROOT / "weights" / p).is_file()
        for p in json.loads((ROOT / "models.lock").read_text())
    )
    return JSONResponse({"ready": ok, "service": "cadence"}, 200 if ok else 503)


@app.get("/research")
def paper():
    content = markdown.markdown(
        (ROOT / "notes/RESEARCH.md").read_text(encoding="utf8"), extensions=["tables"]
    )
    return HTMLResponse(
        '<!doctype html><html lang="en"><meta charset="UTF-8"><meta name="viewport" content="width=device-width, initial-scale=1"><title>Cadence · Research</title><link rel="stylesheet" href="/paper.css"><main><a href="/">← Cadence</a>'
        + content
        + "</main></html>"
    )


app.mount("/", StaticFiles(directory=ROOT / "ui/dist", html=True, check_dir=False))
