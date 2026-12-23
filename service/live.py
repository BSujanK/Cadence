"""Single, temporary classroom listener. No studio routes on this interface."""

import asyncio
import hmac
import ipaddress
import os
import secrets
import socket
import subprocess
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, field

import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from psycopg.types.json import Jsonb
from pydantic import ValidationError
from uvicorn.protocols.http.h11_impl import H11Protocol

from .coach import glossary
from .data import db, is_id, now
from .text import ROOT, sentiment

lock = threading.RLock()
TTL = 1800
LIMIT = 500
PER_IP = 10
HEAD_TIMEOUT = 10
MAX_LIFETIME = 30
CONNECTIONS_PER_IP = 8
PUBLIC = ROOT / "ui/dist"
NETWORKS = [
    ipaddress.IPv4Network(s) for s in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16")
]


def private_ip(value):
    try:
        return any(ipaddress.IPv4Address(value) in n for n in NETWORKS)
    except ValueError:
        return False


def interfaces():
    """Prefer active Wi-Fi to virtual adapters. Only query local interface metadata."""
    names = {}
    if sys.platform == "win32":
        shell = os.path.join(
            os.environ["SystemRoot"],
            "System32",
            "WindowsPowerShell",
            "v1.0",
            "powershell.exe",
        )
        script = """[Console]::OutputEncoding=[Text.Encoding]::UTF8
        foreach($adapter in [Net.NetworkInformation.NetworkInterface]::GetAllNetworkInterfaces()){
          if($adapter.OperationalStatus -ne 'Up'){continue}
          foreach($a in $adapter.GetIPProperties().UnicastAddresses){
            if($a.Address.AddressFamily -eq 'InterNetwork'){
              [Console]::WriteLine($a.Address.ToString()+'|'+$adapter.NetworkInterfaceType.ToString()+'|'+$adapter.Name)
            }
          }
        }"""
        try:
            result = subprocess.run(
                [shell, "-NoProfile", "-NonInteractive", "-Command", script],
                capture_output=True,
                encoding="utf8",
                errors="replace",
                timeout=5,
                check=True,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
            for line in result.stdout.splitlines():
                fields = line.split("|", 2)
                if len(fields) == 3 and private_ip(fields[0]):
                    ip, kind, label = fields
                    names[ip] = (0 if kind == "Wireless80211" else 1, label)
        except (OSError, subprocess.SubprocessError):
            pass
    if not names:
        try:
            for ip in socket.gethostbyname_ex(socket.gethostname())[2]:
                if private_ip(ip):
                    names[ip] = (1, "")
        except OSError:
            pass
    return {ip: names[ip][1] for ip in sorted(names, key=lambda x: names[x][0])}


def addresses():
    return list(interfaces())


@dataclass
class Room:
    uid: str
    owner: object
    tenant: object
    login: bytes
    host: str
    info: dict
    expires: int
    server: uvicorn.Server
    key: str = field(default_factory=lambda: secrets.token_urlsafe(32))
    sent: int = 0
    attempts: deque = field(default_factory=deque)
    by_ip: dict = field(default_factory=dict)


current: Room | None = None
# Called with each room that ends after it started, however it ends; the service audits it.
ended = None


def stop(room):
    global current
    if room and current is room:
        current = None
        room.server.should_exit = True
        if ended and room.server.started:
            ended(room)


def close(*, login=None, uid=None):
    with lock:
        room = current
        if room and (not login or room.login == login) and (not uid or room.uid == uid):
            stop(room)


def valid(room, c):
    return (
        room is current
        and room.expires > now()
        and c.execute(
            """select 1 from lessons l join sessions s on s.user_id=l.owner_id
        where l.id=%s and l.owner_id=%s and l.state in ('ready','planned') and s.digest=%s and s.expires>now()""",
            (room.uid, room.owner, room.login),
        ).fetchone()
    )


def check(room, c):
    if not valid(room, c):
        stop(room)
        raise HTTPException(410, "This check-in has ended.")


def status(owner):
    with lock:
        room = current
        if room:
            with db(tenant=room.tenant) as c:
                if not valid(room, c):
                    stop(room)
                    room = None
        if not room:
            return {"active": False}
        if room.owner != owner["id"]:
            return {"active": False, "busy": True}
        with db(tenant=room.tenant) as c:
            rev = c.execute(
                "select rev from lessons where id=%s", (room.uid,)
            ).fetchone()["rev"]
        return {
            "active": True,
            "uid": room.uid,
            "rev": rev,
            "sent": room.sent,
            "expires": room.expires,
            "title": room.info["title"],
            "url": "http://" + room.host + "/#" + room.key,
        }


def student_app(room, schema):
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)

    @app.middleware("http")
    async def guard(req, call_next):
        if req.headers.get("host") != room.host:
            return JSONResponse({}, 400)
        origin = req.headers.get("origin")
        if origin and origin != "http://" + room.host:
            return JSONResponse({}, 403)
        if req.url.path in ("/question", "/submit"):
            if not hmac.compare_digest(
                req.headers.get("x-room", "").encode(), room.key.encode()
            ):
                return JSONResponse({}, 410)
            size = req.headers.get("content-length", "0")
            if (
                "transfer-encoding" in req.headers
                or len(size) > 6
                or not size.isdecimal()
                or int(size) > 32768
            ):
                return JSONResponse({}, 413)
        res = await call_next(req)
        res.headers.update(
            {
                "Cache-Control": "no-store",
                "Referrer-Policy": "no-referrer",
                "X-Content-Type-Options": "nosniff",
                "Cross-Origin-Resource-Policy": "same-origin",
                "Content-Security-Policy": "default-src 'self'; frame-ancestors 'none'; object-src 'none'; form-action 'none'; base-uri 'none'",
            }
        )
        return res

    @app.get("/")
    def index():
        return FileResponse(PUBLIC / "checkin.html")

    @app.get("/question")
    def get_form():
        with lock, db(tenant=room.tenant) as c:
            check(room, c)
            return room.info

    @app.post("/submit")
    async def submit(req: Request):
        if req.headers.get("content-type", "").split(";")[0] != "application/json":
            raise HTTPException(415)
        try:
            reply = schema.model_validate_json(await req.body())
        except ValidationError:
            raise HTTPException(422, "Check your answers.") from None
        allowed = room.info["terms"]
        if (
            len(reply.id) != 32
            or (reply.term and reply.term not in allowed)
            or set(reply.understood).difference(allowed)
            or (reply.answer is not None and not room.info["question"])
        ):
            raise HTTPException(422, "Check your answers.")
        return await asyncio.to_thread(save, room, reply, req.client.host)

    @app.get("/{asset}")
    def files(asset: str):
        if asset not in (
            "checkin.css",
            "checkin.js",
            "mark.svg",
            "ribbon.svg",
            "picker.css",
            "picker.js",
            "shoulders.woff2",
            "funnel.woff2",
        ):
            raise HTTPException(404)
        return FileResponse(PUBLIC / asset)

    return app


def save(room, reply, ip):
    rid = "live-" + reply.id
    sql = "select 1 from replies where lesson_id=%s and id=%s"
    with lock, db(tenant=room.tenant) as c:
        check(room, c)
        if c.execute(sql, (room.uid, rid)).fetchone():
            return {"ok": True}
        while room.attempts and room.attempts[0] < now() - 60:
            room.attempts.popleft()
        mine = room.by_ip.setdefault(ip, deque())
        while mine and mine[0] < now() - 60:
            mine.popleft()
        if len(room.attempts) >= 150 or len(mine) >= PER_IP:
            raise HTTPException(429, "Try again shortly.")
        if room.sent >= LIMIT:
            raise HTTPException(409, "This check-in is full.")
        room.attempts.append(now())
        mine.append(now())
    tone = ""
    if reply.text:
        try:
            tone = sentiment([reply.text])[0]
        except Exception:  # noqa: BLE001 - preserve feedback when optional inference fails
            tone = "Uncertain"
    record = {**reply.model_dump(), "id": rid, "tone": tone}
    with lock:
        with db(True, room.tenant) as c:
            check(room, c)
            if c.execute(sql, (room.uid, rid)).fetchone():
                return {"ok": True}
            if room.sent >= LIMIT:
                raise HTTPException(409, "This check-in is full.")
            c.execute(
                "insert into replies(lesson_id,tenant_id,id,body) values(%s,%s,%s,%s)",
                (room.uid, room.tenant, rid, Jsonb(record)),
            )
            c.execute("update lessons set rev=rev+1 where id=%s", (room.uid,))
        room.sent += 1
    return {"ok": True}


class StudentProtocol(H11Protocol):
    def connection_made(self, transport):
        super().connection_made(transport)
        self.head_timer = self.loop.call_later(HEAD_TIMEOUT, self.head_overdue)
        self.life_timer = self.loop.call_later(MAX_LIFETIME, transport.close)
        if self.client is None:
            transport.close()
            return
        ip = self.client[0]
        if (
            sum(1 for c in self.connections if c.client and c.client[0] == ip)
            > CONNECTIONS_PER_IP
        ):
            transport.close()

    def head_overdue(self):
        if self.cycle is None:
            self.transport.close()

    def connection_lost(self, exc):
        self.head_timer.cancel()
        self.life_timer.cancel()
        super().connection_lost(exc)


class StudentServer(uvicorn.Server):
    async def on_tick(self, counter):
        if counter % 20 == 0:
            with lock, db(tenant=self.room.tenant) as c:
                if not valid(self.room, c):
                    stop(self.room)
                    return True
        return await super().on_tick(counter)


def serve(room, sock):
    try:
        room.server.run(sockets=[sock])
    finally:
        sock.close()
        with lock:
            stop(room)


def start(owner, login, uid, ip, rev, schema):
    global current
    if ip not in addresses():
        raise HTTPException(422, "Choose a local network address.")
    with lock:
        if current:
            if current.uid == uid and current.owner == owner["id"]:
                return status(owner)
            raise HTTPException(409, "Close the other check-in on this computer first.")
        if not is_id(uid):
            raise HTTPException(404, "Lesson unavailable.")
        with db(tenant=owner["tenant"]) as c:
            row = c.execute(
                """select l.*,extract(epoch from s.expires)::bigint expires from lessons l join sessions s on l.owner_id=s.user_id
            where l.id=%s and l.owner_id=%s and l.state in ('ready','planned') and s.digest=%s and s.expires>now()""",
                (uid, owner["id"], login),
            ).fetchone()
            if not row:
                raise HTTPException(404, "Lesson unavailable.")
            if row["rev"] != rev:
                raise HTTPException(409, "Reopen the updated lesson first.")
            p = row["profile"]
            info = {k: p[k] for k in ("title", "question", "choices")}
            # A lesson without a recording has no report yet; offer the words the teacher typed.
            info["terms"] = (
                [t["term"] for t in row["report"]["terms"]]
                if row["report"]
                else list(glossary(p["glossary"]))
            )
            sent = c.execute(
                "select count(*) n from replies where lesson_id=%s", (uid,)
            ).fetchone()["n"]
        sock = socket.socket()
        try:
            if sys.platform == "win32":
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            sock.bind((ip, 0))
            sock.listen(64)
        except OSError:
            sock.close()
            raise HTTPException(
                503, "Could not open this network. Try another address."
            ) from None
        host = ip + ":" + str(sock.getsockname()[1])
        cfg = uvicorn.Config(
            None,
            access_log=False,
            log_config=None,
            proxy_headers=False,
            limit_concurrency=256,
            http=StudentProtocol,
            timeout_keep_alive=4,
            timeout_graceful_shutdown=3,
            loop="asyncio:SelectorEventLoop",
            lifespan="off",
        )
        server = StudentServer(cfg)
        room = Room(
            uid,
            owner["id"],
            owner["tenant"],
            login,
            host,
            info,
            min(now() + TTL, row["expires"]),
            server,
            sent=sent,
        )
        server.room = room
        cfg.app = student_app(room, schema)
        current = room
        thread = threading.Thread(target=serve, args=(room, sock), daemon=True)
        thread.start()
        for _ in range(150):
            if server.started:
                return status(owner)
            if not thread.is_alive():
                break
            time.sleep(0.02)
        stop(room)
        raise HTTPException(503, "The student page could not start.")
