import hashlib
import json
import logging
import secrets
import shutil
import sys
import tempfile
import threading
import time
from collections import deque
from contextlib import asynccontextmanager
from functools import lru_cache
from typing import Annotated, Literal

import markdown
from argon2 import PasswordHasher
from argon2.exceptions import VerificationError
from fastapi import (
    Depends,
    FastAPI,
    File,
    Form,
    Header,
    HTTPException,
    Query,
    Request,
    UploadFile,
)
from fastapi.exceptions import RequestValidationError
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import data, explain, live
from .coach import LEXICON, enrich, plan
from .data import db, now
from .text import ROOT, sentiment

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("cadence")
ph = PasswordHasher()
attempts = deque()
failures = {}
guard = threading.Lock()
CAP = 2 * 1024**3
NO_SPACE = "Free up space for the video plus another 4 GB on this computer."
FAILS_PER_NAME = 10
FAILS_TOTAL = 100


def digest(x):
    return hashlib.sha256(x.encode()).hexdigest()


def fail(n, msg):
    raise HTTPException(n, msg)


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
        handle.close()


app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None, lifespan=lifespan)
app.add_middleware(
    TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost", "testserver"]
)


@app.exception_handler(RequestValidationError)
async def invalid(req, exc):
    if any(e["loc"] == ("body", "password") for e in exc.errors()):
        return JSONResponse({"detail": "Use a password of 12 to 128 characters."}, 422)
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
        length = request.headers.get(
            "content-length", "0" if "transfer-encoding" not in request.headers else ""
        )
        if (
            len(length) > 12
            or not length.isdigit()
            or int(length)
            > (CAP + 100000 if request.url.path == "/api/upload" else 1500000)
        ):
            return JSONResponse(
                {"detail": "We couldn’t check the file size or the file is too large."},
                413,
            )
        if (
            request.headers.get("x-cadence") != "studio"
            or request.headers.get("sec-fetch-site") == "cross-site"
        ):
            return JSONResponse({"detail": "Open Cadence directly."}, 403)
        if request.url.path == "/api/upload" and not enough_space(int(length)):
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
            "Content-Security-Policy": "default-src 'self'; font-src 'self' data:; img-src 'self' data: blob:; style-src 'self' 'unsafe-inline'; media-src 'self' blob:; object-src 'none'; frame-ancestors 'none'; base-uri 'none'; form-action 'self'",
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


class Profile(Base):
    title: str = Field(min_length=1, max_length=120)
    course: str = Field(min_length=1, max_length=80)
    subject: str = Field(max_length=60)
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
        if self.subject not in LEXICON:
            raise ValueError()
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


class Vote(Base):
    item: str = Field(max_length=150)
    value: Literal[-1, 0, 1]


def session(request: Request):
    with db() as c:
        row = c.execute(
            "select teachers.* from sessions join teachers on teachers.id=sessions.owner where digest=? and expires>?",
            (digest(token(request)), now()),
        ).fetchone()
    return row


def auth(request: Request):
    person = session(request)
    if not person:
        fail(401, "Sign in to your private workspace.")
    return person["id"]


def lesson(c, uid, owner):
    r = c.execute(
        "select * from lessons where id=? and owner=? and state!='deleting'",
        (uid, owner),
    ).fetchone()
    if not r:
        fail(404, "Lesson unavailable.")
    return r


@app.get("/api/session")
def me(request: Request):
    p = session(request)
    return {"name": p["name"] if p else None, "subjects": list(LEXICON)}


@app.post("/api/session")
def login(body: Login, request: Request):
    name = body.name.lower()
    stamp = now()
    with guard:
        if (
            recent(attempts) >= FAILS_TOTAL
            or recent(failures.get(name, deque())) >= FAILS_PER_NAME
        ):
            fail(429, "Wait a minute before trying again.")
        if not body.create:
            reserve(name, stamp)
    with db() as c:
        r = c.execute("select * from teachers where name=?", (body.name,)).fetchone()
    if body.create:
        hashed = ph.hash(body.password)
        owner = secrets.token_hex(16)
        with db(True) as c:
            if not c.execute(
                "insert or ignore into teachers values(?,?,?)",
                (owner, body.name, hashed),
            ).rowcount:
                fail(409, "That username is taken. Try another one.")
    else:
        try:
            if not r:
                ph.hash(body.password)
                fail(401, "Check your username and password.")
            ph.verify(r["hashed"], body.password)
            owner = r["id"]
            release(name, stamp)
        except VerificationError:
            fail(401, "Check your username and password.")
    secret = secrets.token_urlsafe(32)
    with db(True) as c:
        c.execute(
            "insert into sessions values(?,?,?)", (digest(secret), owner, now() + 43200)
        )
    res = JSONResponse({"name": body.name})
    res.set_cookie(
        cookie(request), secret, httponly=True, samesite="strict", max_age=43200
    )
    return res


@app.delete("/api/session")
def logout(request: Request):
    with db(True) as c:
        c.execute(
            "delete from sessions where digest=?",
            (digest(token(request)),),
        )
    live.close(login=digest(token(request)))
    response = JSONResponse({})
    response.delete_cookie(cookie(request))
    return response


def check_queue(c, owner):
    total, mine = c.execute(
        "select count(*),coalesce(sum(owner=?),0) from lessons where state in ('queued','running')",
        (owner,),
    ).fetchone()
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
_RECORDING = File()


@app.get("/api/upload/space")
def upload_space(size: Annotated[int, Query(ge=0, le=CAP)], owner=_AUTH):
    ok = enough_space(size)
    return {"ok": ok, "detail": None if ok else NO_SPACE}


@app.post("/api/upload", status_code=202)
def upload(
    profile: str = Form(),
    consent: Literal["yes"] = Form(),
    recording: UploadFile = _RECORDING,
    key: str = Header(alias="Idempotency-Key", pattern="^[a-z0-9-]{12,64}$"),
    owner=_AUTH,
):
    try:
        p = Profile.model_validate_json(profile)
    except ValidationError:
        fail(422, "Check your course name, glossary and quiz choices.")
    with db() as c:
        r = c.execute(
            "select id from lessons where owner=? and request=?", (owner, key)
        ).fetchone()
        if r:
            return {"id": r[0]}
        check_queue(c, owner)
    size = recording.size or 0
    if size < 12:
        fail(400, "This file is empty.")
    if size > CAP:
        fail(413, "Use a file up to 2 GB.")
    if shutil.disk_usage(data.HOME).free < size + 4 * 1024**3:
        fail(507, NO_SPACE)
    sample = recording.file.read(12)
    recording.file.seek(0)
    if sample[4:8] != b"ftyp" and not sample.startswith(b"\x1aE\xdf\xa3"):
        fail(415, "Use MP4, MOV or WebM.")
    uid = secrets.token_hex(16)
    folder = data.HOME / uid
    folder.mkdir()
    (folder / ".cadence").touch()
    keep = False
    try:
        with open(folder / "input", "xb") as target:
            shutil.copyfileobj(recording.file, target, 1024 * 1024)
        with db(True) as c:
            r = c.execute(
                "select id from lessons where owner=? and request=?", (owner, key)
            ).fetchone()
            if r:
                return {"id": r[0]}
            check_queue(c, owner)
            c.execute(
                "insert into lessons(id,owner,request,created,state,stage,profile) values(?,?,?,?,'queued','Queued',?)",
                (uid, owner, key, now(), p.model_dump_json()),
            )
        keep = True
        return {"id": uid}
    finally:
        if not keep:
            shutil.rmtree(folder, ignore_errors=True)


@app.get("/api/lessons")
def listing(owner=_AUTH, offset: Annotated[int, Query(ge=0, le=1_000_000)] = 0):
    with db() as c:
        rows = c.execute(
            """select id,created,state,progress,stage,profile,
            json_extract(report,'$.duration') duration,json_extract(report,'$.voice.span') span,json_extract(report,'$.rate') rate,json_extract(report,'$.visibility') visibility,
            (select count(*) from replies where lesson=lessons.id) replies,
            (select count(*) from replies where lesson=lessons.id and json_extract(body,'$.clarity')>=4) clear,
            (select count(*) from replies where lesson=lessons.id and json_extract(body,'$.answer') is not null) attempts,
            (select count(*) from replies where lesson=lessons.id and json_extract(body,'$.answer')=json_extract(lessons.profile,'$.correct')) correct
            from lessons where owner=? and state!='deleting' order by created desc,id desc limit 51 offset ?""",
            (owner, offset),
        ).fetchall()
    return {
        "items": [{**dict(r), "profile": json.loads(r["profile"])} for r in rows[:50]],
        "more": len(rows) > 50,
    }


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
    return detail(uid, auth(request))


def detail(uid, owner):
    with db() as c:
        r = lesson(c, uid, owner)
        if r["state"] != "ready":
            fail(409, "Analysis has not finished.")
        replies = [
            json.loads(v[0])
            for v in c.execute(
                "select body from replies where lesson=? order by rowid desc", (uid,)
            )
        ]
        votes = dict(c.execute("select item,value from votes where lesson=?", (uid,)))
        prefs = {
            k: (a, b)
            for k, a, b in c.execute(
                "select kind,sum(value=1),sum(value=-1) from votes join lessons on votes.lesson=lessons.id where owner=? group by kind",
                (owner,),
            )
        }
    return build(
        uid,
        r["rev"],
        json.loads(r["profile"]),
        json.loads(r["report"]),
        replies,
        votes,
        prefs,
    )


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
    with db() as c:
        cached = {
            r[0]: json.loads(r[1])
            for r in c.execute(
                "select position,body from explanations where lesson=? and position>=? order by position limit 80",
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
            generated.append((uid, index, json.dumps(cached[index])))
        if cached[index]:
            items.append(cached[index])
        cursor = index + 1
    with db(True) as c:
        if lesson(c, uid, owner)["rev"] != rev:
            fail(409, "The lesson has changed. Open it again.")
        c.executemany("insert or ignore into explanations values (?,?,?)", generated)
    return {**response, "items": items, "next": cursor}


@app.get("/api/video/{uid}")
def video(uid: str, request: Request):
    if uid == "example":
        return FileResponse(ROOT / "assets/example.mp4")
    owner = auth(request)
    with db() as c:
        if lesson(c, uid, owner)["state"] != "ready":
            fail(409, "Not ready.")
    path = data.HOME / uid / "play.mp4"
    if not path.is_file():
        fail(404, "The video file is missing.")
    return FileResponse(path, media_type="video/mp4")


@app.delete("/api/lesson/{uid}")
def remove(uid: str, owner=_AUTH):
    with db(True) as c:
        lesson(c, uid, owner)
        c.execute("update lessons set state='deleting' where id=?", (uid,))
    live.close(uid=uid)
    return {"queued": True}


@app.post("/api/lesson/{uid}/retry")
def retry(uid: str, owner=_AUTH):
    with db(True) as c:
        if lesson(c, uid, owner)["state"] != "failed":
            fail(409, "Only failed lessons can be retried.")
        check_queue(c, owner)
        c.execute(
            "update lessons set state='queued',stage='Queued',progress=0,attempt=0 where id=?",
            (uid,),
        )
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
    if original["replies"] and any(
        p[k] != old.get(k, "") for k in ["question", "choices", "correct", "checkTerm"]
    ):
        fail(
            409,
            "This question already has replies. You can change it only after clearing those replies.",
        )
    d = original["report"]
    enriched = enrich(d, p)
    with live.lock, db(True) as c:
        if live.current and live.current.uid == uid:
            fail(409, "End the live check-in before changing class settings.")
        if lesson(c, uid, owner)["rev"] != b.rev:
            fail(409, "Another edit was saved. Refresh and retry.")
        c.execute(
            "update lessons set rev=rev+1,profile=?,report=? where id=?",
            (json.dumps(p), json.dumps(enriched), uid),
        )
        c.execute("delete from votes where lesson=?", (uid,))
        c.execute("delete from explanations where lesson=?", (uid,))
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
        with db(True) as c:
            if lesson(c, uid, owner)["rev"] != b.rev:
                fail(409, "Refresh and import the responses again.")
            inserted = 0
            for item in b.items:
                row = {**item.model_dump(), "tone": next(tones) if item.text else ""}
                inserted += c.execute(
                    "insert or ignore into replies values(?,?,?)",
                    (uid, item.id, json.dumps(row)),
                ).rowcount
            c.execute("update lessons set rev=rev+1 where id=?", (uid,))
        if live.current and live.current.uid == uid:
            live.current.sent += inserted
    return detail(uid, owner)


@app.delete("/api/lesson/{uid}/responses")
def erase_replies(uid: str, owner=_AUTH):
    with live.lock, db(True) as c:
        lesson(c, uid, owner)
        live.close(uid=uid)
        c.execute("delete from replies where lesson=?", (uid,))
        c.execute("update lessons set rev=rev+1 where id=?", (uid,))
    return detail(uid, owner)


@app.put("/api/lesson/{uid}/vote")
def vote(uid: str, b: Vote, owner=_AUTH):
    cards = detail(uid, owner)["cards"]
    kind = next((x["kind"] for x in cards if x["id"] == b.item), None)
    if not kind:
        fail(404, "Review this lesson again.")
    with db(True) as c:
        lesson(c, uid, owner)
        if b.value:
            c.execute(
                "insert or replace into votes values(?,?,?,?)",
                (uid, b.item, kind, b.value),
            )
        else:
            c.execute("delete from votes where lesson=? and item=?", (uid, b.item))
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


@app.post("/api/lesson/{uid}/live")
def open_room(uid: str, request: Request, body: StartRoom, owner=_AUTH):
    return live.start(
        owner,
        digest(token(request)),
        uid,
        body.address,
        body.rev,
        Reply,
    )


@app.delete("/api/lesson/{uid}/live")
def close_room(uid: str, owner=_AUTH):
    with db() as c:
        lesson(c, uid, owner)
    live.close(uid=uid)
    return {"active": False}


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
