"""The analyze job as a graph of stages, resumed from the stages an earlier attempt finished.

A stage is done once its stage_results row exists. Its object is stored first, so a crash
between the two leaves only an object that the next attempt overwrites.
"""

import io
import json
import logging
import os
import secrets
import shutil
import socket
import subprocess
import sys
import threading
import time

from psycopg import OperationalError
from psycopg.types.json import Jsonb

from . import data, queue
from .coach import enrich
from .failures import Failure, message
from .text import ROOT

log = logging.getLogger("cadence")

GRAPH = {
    "probe": (),
    "transcode": ("probe",),
    "audio": ("transcode",),
    "pitch": ("audio",),
    "asr": ("audio",),
    "hands": ("transcode",),
    "enrich": ("pitch", "asr", "hands"),
    "report": ("enrich",),
}
# Each chain runs in one child process; probe to pitch share one so Python starts once for them.
CHAINS = [("probe", "transcode", "audio", "pitch"), ("asr",), ("hands",)]
# Share of the work in each stage, from the measured split of one sequential pass.
WEIGHT = {
    "probe": 1,
    "transcode": 4,
    "audio": 1,
    "pitch": 2,
    "asr": 70,
    "hands": 19,
    "enrich": 2,
    "report": 1,
}
LABEL = {
    "probe": "Checking the video",
    "transcode": "Preparing video",
    "audio": "Measuring voice",
    "pitch": "Measuring voice",
    "asr": "Writing down your lesson",
    "hands": "Tracking hands",
}
NEEDS = {
    "probe": "input",
    "transcode": "input",
    "audio": "play.mp4",
    "pitch": "audio.f32",
    "asr": "audio.f32",
    "hands": "play.mp4",
}
MADE = {"play.mp4": "transcode", "audio.f32": "audio"}
TICK = 0.25
LIMIT = 12 * 3600


def steps(finished, running):
    """Every stage as done, running or waiting. A running job runs each stage whose inputs exist."""
    return [
        {
            "name": s,
            "state": "done"
            if s in finished
            else "running"
            if running and set(GRAPH[s]) <= set(finished)
            else "waiting",
        }
        for s in GRAPH
    ]


def pinned(models):
    """{stage: weights file} as {stage: "file@digest prefix"}, from the digests run.py verified."""
    lock = json.loads((ROOT / "models.lock").read_text(encoding="utf8"))
    return {stage: f"{name}@{lock[name][:12]}" for stage, name in models.items()}


def combine(outputs, region):
    """The signals that coach.enrich reads, from the stage outputs."""
    t = outputs["transcode"]
    result = {
        "duration": round(t["duration"], 2),
        "voice": outputs["pitch"]["voice"],
        "gestures": outputs["hands"]["gestures"],
        "segments": outputs["asr"]["segments"],
        "alerts": [
            a for s in ("audio", "pitch", "asr", "hands") for a in outputs[s]["alerts"]
        ],
    }
    if "speech" in outputs["asr"]:
        result["speech"] = outputs["asr"]["speech"]
    if not (t["audio"] or region == "off" or result["gestures"]["visible"]):
        raise Failure("no_signals")
    return result


def launch(home, stages):
    with open(home / f"{stages[0]}.log", "w", encoding="utf8") as out:
        return subprocess.Popen(
            [sys.executable, "-u", "-m", "service.signals", str(home), *stages],
            stdout=out,
            stderr=subprocess.DEVNULL,
            stdin=subprocess.PIPE,
            cwd=ROOT,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )


def last(path):
    try:
        lines = path.read_text(encoding="utf8").splitlines()
        return json.loads(lines[-1]) if lines else None
    except (OSError, ValueError):
        return None


class Analysis:
    def __init__(self, job, profile, media):
        self.job = job
        self.uid, self.tenant = job["lesson_id"], job["tenant_id"]
        self.prefix = f"{self.tenant}/{self.uid}/"
        self.home = data.HOME / self.uid.hex
        self.profile, self.media = profile, media
        self.outputs, self.ms = {}, {}
        self.children = {}
        self.died = False

    def key(self, name):
        if name == "input":
            return self.media["upload"]
        return self.prefix + ("play.mp4" if name == "play.mp4" else "stages/" + name)

    def prepare(self, rows):
        shutil.rmtree(self.home, ignore_errors=True)
        self.home.mkdir()
        (self.home / ".cadence").touch()
        terms = [
            line.partition("=")[0].strip()
            for line in self.profile.get("glossary", "").splitlines()
        ]
        hints = " ".join(terms)[:300].encode("utf8")[:900].decode("utf8", "ignore")
        (self.home / "job.json").write_text(
            json.dumps({"region": self.profile["region"], "hints": hints}),
            encoding="utf8",
        )
        for r in rows:
            raw = data.store.read(r["output_key"])
            self.outputs[r["stage"]] = json.loads(raw)
            self.ms[r["stage"]] = r["duration_ms"]
            if r["stage"] in NEEDS:
                (self.home / f"{r['stage']}.json").write_bytes(raw)

    def current(self):
        with data.db(tenant=self.tenant) as c:
            return bool(
                c.execute(
                    "select 1 from jobs j join lessons l on l.id=j.lesson_id where j.id=%s and j.worker=%s and j.state='running' and j.lease_until>now() and l.state='running'",
                    (self.job["id"], self.job["worker"]),
                ).fetchone()
            )

    def record(self, stage, out, then=None):
        """Store a stage's output, then mark it done. False once this worker lost the job."""
        seconds = out.pop("seconds")
        made = next((f for f, s in MADE.items() if s == stage), None)
        if made and (self.home / made).exists():
            with open(self.home / made, "rb") as f:
                data.store.put(self.key(made), f)
        key = self.prefix + f"stages/{stage}.json"
        data.store.put(key, io.BytesIO(json.dumps(out).encode("utf8")))
        ms = int(1000 * seconds)
        with data.db(True, self.tenant) as c:
            if not queue.hold(c, self.job):
                return False
            c.execute(
                "insert into stage_results(lesson_id,tenant_id,stage,model,output_key,duration_ms) values(%s,%s,%s,%s,%s,%s) on conflict do nothing",
                (
                    self.uid,
                    self.tenant,
                    stage,
                    " ".join(pinned(out.get("models", {})).values()),
                    key,
                    ms,
                ),
            )
            if stage == "transcode":
                c.execute(
                    "update lessons set media=media||%s where id=%s",
                    (Jsonb({"play": self.key("play.mp4")}), self.uid),
                )
            if then:
                then(c)
        self.outputs[stage], self.ms[stage] = out, ms
        return True

    def start(self):
        for chain in CHAINS:
            todo = [s for s in chain if s not in self.outputs]
            if (
                not todo
                or chain in self.children
                or not set(GRAPH[todo[0]]) <= set(self.outputs)
            ):
                continue
            for stage in todo:
                need = NEEDS[stage]
                if MADE.get(need) in todo or (self.home / need).exists():
                    continue
                if need == "audio.f32" and not self.outputs["audio"]["samples"]:
                    continue
                data.store.get(self.key(need), self.home / need)
            self.children[chain] = (launch(self.home, todo), todo)

    def reap(self):
        """Record what the children finished. False once this worker lost the job."""
        exited = [c for c, (p, _) in self.children.items() if p.poll() is not None]
        for _, todo in self.children.values():
            for stage in todo:
                path = self.home / f"{stage}.json"
                if stage not in self.outputs and path.exists():
                    out = json.loads(path.read_text(encoding="utf8"))
                    if not self.record(stage, out):
                        return False
        for chain in exited:
            proc, todo = self.children.pop(chain)
            proc.stdin.close()
            failure = self.home / f"{todo[0]}.failure"
            if failure.exists():
                raise Failure(**json.loads(failure.read_text(encoding="utf8")))
            if any(s not in self.outputs for s in todo):
                log.warning("stage_died stage=%s code=%s", todo[0], proc.returncode)
                self.died = True
        return True

    def show(self, shown):
        share, labels = 0.0, []
        for stage in GRAPH:
            if stage in self.outputs:
                share += WEIGHT[stage]
        for _, todo in self.children.values():
            stage, label, part = last(self.home / f"{todo[0]}.log") or (todo[0], "", 0)
            if stage in self.outputs or not label:
                stage = next((s for s in todo if s not in self.outputs), None)
                label, part = LABEL.get(stage), 0
            if stage:
                share += WEIGHT[stage] * part
                labels.append(label)
        now = (
            int(100 * share / sum(WEIGHT.values())),
            " · ".join(dict.fromkeys(labels)) or "Finding coaching moments",
        )
        if now != shown:
            with data.db(True, self.tenant) as c:
                if queue.hold(c, self.job):
                    c.execute(
                        "update lessons set progress=%s,stage=%s where id=%s and state='running'",
                        (*now, self.uid),
                    )
        return now

    def defer(self):
        """A stage process died without a reason: keep what finished and let a later attempt go on."""
        if self.job["attempt"] >= queue.ATTEMPTS:
            raise Failure()
        with data.db(True, self.tenant) as c:
            if queue.hold(c, self.job):
                c.execute(
                    "update lessons set state='queued',stage='Queued',progress=0 where id=%s and state='running'",
                    (self.uid,),
                )
                queue.defer(c, self.job)

    def signals(self, stop):
        """Run the child stages to the end. False if the job left this worker first."""
        started = swept = time.monotonic()
        shown = None
        while True:
            if not self.current() or not self.reap():
                data.abandon(self.job)
                return False
            if self.died and not self.children:
                self.defer()
                return False
            if not self.died:
                self.start()
            if not self.children and all(s in self.outputs for s in NEEDS):
                return True
            if stop.wait(TICK):
                data.requeue(self.job)
                return False
            if time.monotonic() - started > LIMIT:
                raise TimeoutError()
            if time.monotonic() - swept >= data.SWEEP:
                data.sweep()
                swept = time.monotonic()
            shown = self.show(shown)

    def publish(self, c):
        c.execute(
            "update lessons set report=%s,progress=100,state='ready',stage='Ready' where id=%s and state='running'",
            (Jsonb(self.outputs["report"]), self.uid),
        )
        queue.finish(c, self.job, "done")

    def finish(self):
        """Enrich and publish in this process, which keeps the text model loaded between jobs."""
        if "enrich" not in self.outputs:
            self.show(None)
            started = time.monotonic()
            out = enrich(combine(self.outputs, self.profile["region"]), self.profile)
            out["models"] = {"enrich": "text/encoder.onnx"}
            out["seconds"] = time.monotonic() - started
            if not self.record("enrich", out):
                return False
        if "report" in self.outputs:
            with data.db(True, self.tenant) as c:
                if not queue.hold(c, self.job):
                    return False
                self.publish(c)
            return True
        models = {}
        for stage in GRAPH:
            models.update(self.outputs.get(stage, {}).get("models", {}))
        report = {
            **self.outputs["enrich"],
            "models": pinned(models),
            "runtime": {s: round(self.ms[s] / 1000, 2) for s in GRAPH if s in self.ms},
            "seconds": 0,
        }
        self.outputs["report"] = report
        return self.record("report", report, self.publish)

    def close(self):
        for proc, _ in self.children.values():
            if proc.poll() is None:
                data.terminate(proc)
            proc.stdin.close()
        shutil.rmtree(self.home, ignore_errors=True)


def run(job, stop):
    uid, tenant = job["lesson_id"], job["tenant_id"]
    started = time.monotonic()
    settled = threading.Event()
    threading.Thread(target=data.heartbeat, args=(job, settled), daemon=True).start()
    analysis = None
    try:
        with data.db(tenant=tenant) as c:
            row = c.execute(
                "select profile,media from lessons where id=%s", (uid,)
            ).fetchone()
            rows = c.execute(
                "select stage,output_key,duration_ms from stage_results where lesson_id=%s",
                (uid,),
            ).fetchall()
        if not row:
            return
        analysis = Analysis(job, row["profile"], row["media"])
        analysis.prepare(rows)
        if not analysis.signals(stop):
            return
        if not analysis.finish():
            return data.abandon(job)
        log.info(
            "analysis_complete elapsed=%.2f alerts=%d",
            time.monotonic() - started,
            len(analysis.outputs["report"]["alerts"]),
        )
    except Exception as e:  # noqa: BLE001 - persist failure without leaking recording details
        if isinstance(e, Failure):
            failure = e
        else:
            failure = Failure("timeout" if isinstance(e, TimeoutError) else "unknown")
        log.warning(
            "analysis_error type=%s reason=%s", type(e).__name__, failure.reason
        )
        for tries in range(3):
            try:
                with data.db(True, tenant) as c:
                    if queue.hold(c, job):
                        c.execute(
                            "update lessons set state='failed',stage=%s,failure=%s where id=%s and state='running'",
                            (message(failure), failure.reason, uid),
                        )
                        queue.finish(
                            c,
                            job,
                            "failed",
                            e.reason if isinstance(e, Failure) else type(e).__name__,
                        )
                break
            except OperationalError:
                if tries == 2:
                    raise
                time.sleep(1)
    finally:
        settled.set()
        if analysis:
            analysis.close()


def worker(stop):
    me = f"{socket.gethostname()}:{os.getpid()}:{secrets.token_hex(3)}"
    while not stop.is_set():
        try:
            data.sweep()
            with data.db(True) as c:
                job = queue.claim(c, me)
            if job:
                run(job, stop)
            else:
                stop.wait(1)
        except Exception:  # noqa: BLE001 - isolate failures across native inference and worker boundaries
            log.error("worker_failure")
            stop.wait(2)
