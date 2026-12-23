import io
import re
import subprocess
import sys
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

import pytest
from psycopg import OperationalError
from psycopg.types.json import Jsonb

from service import coach, data, queue, signals

PROFILE = {
    "subject": "Physics",
    "glossary": "",
    "familiar": "",
    "samples": "",
    "notes": "",
    "correct": "A",
    "region": "full",
}


def make(path, seconds, audio=None, codec=("libx264", "-pix_fmt", "yuv420p"), extra=()):
    """Tiny synthetic clip. audio is None or (kind, seconds) with kind "sine" or "silence"."""
    cmd = [
        signals.FF,
        "-loglevel",
        "error",
        "-y",
        "-f",
        "lavfi",
        "-t",
        str(seconds),
        "-i",
        "testsrc=size=320x240:rate=30",
    ]
    if audio:
        kind, length = audio
        src = "sine=frequency=220" if kind == "sine" else "anullsrc=r=16000:cl=mono"
        cmd += ["-f", "lavfi", "-t", str(length), "-i", src]
    cmd += ["-c:v", *codec]
    if audio:
        cmd += ["-c:a", "aac" if str(path).endswith("mp4") else "libvorbis"]
    subprocess.run([*cmd, *extra, str(path)], check=True)
    return path


def report(
    segments=(), track=(), median=None, visible=(), motion=(), events=(), duration=60
):
    voice = {"track": list(track)}
    if median:
        voice["median"] = median
    return {
        "duration": duration,
        "voice": voice,
        "gestures": {
            "visible": list(visible),
            "motion": list(motion),
            "events": list(events),
        },
        "segments": [dict(s) for s in segments],
        "alerts": [],
    }


def seg(t, end, text):
    return {"t": t, "end": end, "text": text}


def cards(d, replies=()):
    d = coach.enrich(d, PROFILE)
    return coach.plan(d, PROFILE, list(replies), {})


TENANT, OWNER = uuid.uuid4(), uuid.uuid4()


@pytest.fixture
def home(clean, tmp_path, monkeypatch):
    monkeypatch.setattr(data, "HOME", tmp_path)
    data.init()
    with data.db(True, TENANT) as c:
        c.execute("insert into tenants(id,name) values(%s,'n')", (TENANT,))
        c.execute(
            "insert into users(id,tenant_id,issuer,subject,name,secret,role) values(%s,%s,'local','n','n','h','admin')",
            (OWNER, TENANT),
        )
    return tmp_path


def lesson(state, attempt=1):
    """A lesson with its upload stored; a running one is claimed and at the given attempt."""
    uid = uuid.uuid4()
    raw = f"{TENANT}/{uid}/upload"
    data.store.put(raw, io.BytesIO(b"recording"))
    with data.db(True, TENANT) as c:
        c.execute(
            "insert into lessons(id,tenant_id,owner_id,request,state,stage,profile,media) values(%s,%s,%s,%s,%s,'x',%s,%s)",
            (
                uid,
                TENANT,
                OWNER,
                str(uid),
                "queued" if state == "running" else state,
                Jsonb({"region": "full"}),
                Jsonb({"upload": raw}),
            ),
        )
        if state == "running":
            c.execute(
                "insert into jobs(tenant_id,lesson_id,kind,attempt) values(%s,%s,'analyze',%s)",
                (TENANT, uid, attempt - 1),
            )
    if state == "running":
        with data.db(True) as c:
            assert queue.claim(c, "test")["lesson_id"] == uid
    return uid


def row(uid):
    with data.db(tenant=TENANT) as c:
        return c.execute("select * from lessons where id=%s", (uid,)).fetchone()


def job(uid):
    with data.db(tenant=TENANT) as c:
        return c.execute(
            "select * from jobs where lesson_id=%s order by id desc limit 1", (uid,)
        ).fetchone()


class Child:
    pid = 0
    returncode = None
    killed = False

    def __init__(self):
        self.stdin = io.BytesIO()

    def poll(self):
        return self.returncode

    def kill(self):
        self.killed = True
        self.returncode = -9

    def wait(self, timeout=None):
        return self.returncode


def stub_child(monkeypatch):
    child = Child()
    monkeypatch.setattr(data.subprocess, "Popen", lambda *a, **k: child)
    monkeypatch.setattr(data, "terminate", lambda proc: proc.kill())
    return child


def alive(pid):
    out = subprocess.run(
        ["tasklist", "/FI", f"PID eq {pid}", "/NH", "/FO", "CSV"],
        capture_output=True,
        check=False,
        text=True,
    ).stdout
    return f'"{pid}"' in out


@pytest.fixture(scope="module")
def clips(tmp_path_factory):
    d = tmp_path_factory.mktemp("clips")
    return {
        "live": make(
            d / "live.webm", 3, ("sine", 3), ("libvpx",), extra=("-live", "1")
        ),
        "mismatch": make(d / "mismatch.mp4", 10, ("sine", 13)),
        "short": make(d / "short.mp4", 1, ("sine", 1)),
        "silent": make(d / "silent.mp4", 3, ("silence", 3)),
        "mute": make(d / "mute.mp4", 3),
        "tone": make(d / "tone.mp4", 4, ("sine", 4)),
    }


def test_probe_reads_duration_of_webm_without_container_duration(clips):
    _, length, has_audio, _ = signals.probe(clips["live"])
    assert 2.5 < length < 3.5 and has_audio


def test_gesture_channel_survives_audio_longer_than_video(clips, tmp_path):
    play = tmp_path / "play.mp4"
    signals.convert(clips["mismatch"], play)
    _, length, _, video = signals.probe(play)
    assert length > video + 2
    visible = signals.hands(play, video, "full", lambda *a: None)["visible"]
    assert len(visible) >= 47


def test_gesture_channel_accepts_one_second_clip(clips, tmp_path):
    play = tmp_path / "play.mp4"
    signals.convert(clips["short"], play)
    _, _, _, video = signals.probe(play)
    assert signals.hands(play, video, "full", lambda *a: None)["visible"]


def test_audio_reads_whole_track_and_leaves_no_temp_file(clips, tmp_path):
    play = tmp_path / "play.mp4"
    signals.convert(clips["tone"], play)
    samples = signals.audio(play)
    assert abs(len(samples) / 16000 - 4) < 0.3
    assert [p.name for p in tmp_path.iterdir()] == ["play.mp4"]


def test_audio_removes_temp_file_when_ffmpeg_fails(tmp_path):
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"not media")
    with pytest.raises(subprocess.CalledProcessError):
        signals.audio(bad)
    assert [p.name for p in tmp_path.iterdir()] == ["bad.mp4"]


def stubbed_run(monkeypatch, speech=None):
    monkeypatch.setattr(
        signals, "transcribe", lambda *a: ([], speech or {"model": "x", "changes": 0})
    )

    def no_hands(*a):
        raise RuntimeError

    monkeypatch.setattr(signals, "hands", no_hands)


def test_video_without_sound_and_hands_off_returns_report(clips, monkeypatch):
    stubbed_run(monkeypatch)
    r = signals.run(clips["mute"], "off", lambda *a: None)
    assert any(a.startswith("No speech was detected") for a in r["alerts"])


def test_video_with_nothing_to_read_still_raises(clips, monkeypatch):
    stubbed_run(monkeypatch)
    with pytest.raises(ValueError):
        signals.run(clips["mute"], "full", lambda *a: None)


def test_empty_pitch_track_adds_alert(clips, monkeypatch):
    stubbed_run(monkeypatch)
    r = signals.run(clips["silent"], "off", lambda *a: None)
    assert any("voice suggestions are unavailable" in a for a in r["alerts"])


def test_non_english_speech_adds_alert(clips, monkeypatch):
    stubbed_run(monkeypatch, {"language": {"code": "hi", "probability": 0.93}})
    r = signals.run(clips["tone"], "off", lambda *a: None)
    assert any("may not be in English" in a for a in r["alerts"])


@pytest.mark.skipif(sys.platform != "win32", reason="Windows process trees")
def test_terminate_kills_grandchildren(home):
    code = (
        "import subprocess,sys;"
        f"p=subprocess.Popen([{signals.FF!r},'-nostdin','-loglevel','error','-re','-f','lavfi','-i','testsrc=size=160x120:rate=30','-t','40','-f','null','-']);"
        "print(p.pid,flush=True);p.wait()"
    )
    proc = subprocess.Popen(
        [sys.executable, "-u", "-c", code],
        stdout=subprocess.PIPE,
        text=True,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )
    grandchild = int(proc.stdout.readline())
    try:
        assert alive(grandchild)
        data.terminate(proc)
        for _ in range(20):
            if not alive(grandchild):
                break
            time.sleep(0.1)
        assert not alive(grandchild)
    finally:
        subprocess.run(
            ["taskkill", "/F", "/PID", str(grandchild)],
            capture_output=True,
            check=False,
        )
        proc.kill()


def test_shutdown_returns_running_lesson_to_queue_without_an_attempt(home, monkeypatch):
    uid = lesson("running", attempt=2)
    child = stub_child(monkeypatch)
    stop = threading.Event()
    stop.set()
    data.process(job(uid), stop)
    r = row(uid)
    assert (r["state"], r["attempt"], r["stage"]) == ("queued", 1, "Queued")
    assert (job(uid)["state"], job(uid)["attempt"]) == ("queued", 1)
    assert child.killed


def test_deleted_lesson_is_cleaned_during_another_analysis(home, monkeypatch):
    running = lesson("running")
    deleted = lesson("deleting")
    raw = f"{TENANT}/{deleted}/upload"
    stub_child(monkeypatch)
    monkeypatch.setattr(data, "SWEEP", 0.3, raising=False)
    stop = threading.Event()
    worker = threading.Thread(target=data.process, args=(job(running), stop))
    worker.start()
    try:
        for _ in range(50):
            if row(deleted) is None:
                break
            time.sleep(0.1)
        assert data.store.size(raw) is None
        assert row(deleted) is None
    finally:
        stop.set()
        worker.join(10)


def test_failure_update_survives_a_busy_database(home, monkeypatch):
    uid = lesson("running")

    def no_process(*a, **k):
        raise OSError

    monkeypatch.setattr(data.subprocess, "Popen", no_process)
    monkeypatch.setattr(data.time, "sleep", lambda s: None)
    real = data.db
    busy = [2]

    @contextmanager
    def flaky(write=False, tenant=None):
        if write and busy[0]:
            busy[0] -= 1
            raise OperationalError("the server closed the connection")
        with real(write, tenant) as c:
            yield c

    monkeypatch.setattr(data, "db", flaky)
    data.process(job(uid), threading.Event())
    assert row(uid)["state"] == "failed"
    assert job(uid)["state"] == "failed"


def test_slow_pace_card_needs_a_clearly_fast_passage():
    slow = seg(0, 6.6, "one two three four five six seven eight nine ten")
    titles = [c["title"] for c in cards(report([slow]))]
    assert "Slow down at this point" not in titles


def test_slow_pace_card_flags_a_fast_passage():
    calm = seg(0, 10, "one two three four five six seven eight nine ten")
    rushed = seg(12, 18, " ".join(["word"] * 24))
    titles = [c["title"] for c in cards(report([calm, rushed]))]
    assert "Slow down at this point" in titles


def test_question_in_last_segment_is_not_denied():
    d = report([seg(0, 4, "Today we look at motion."), seg(5, 9, "What is velocity?")])
    got = cards(d)
    assert not any("couldn’t spot a question" in c["why"] for c in got)
    assert not any(c["kind"] == "Practice" for c in got)


def test_missing_question_falls_back_to_check_card():
    d = report(
        [seg(0, 4, "Today we look at motion."), seg(5, 9, "Velocity has direction.")]
    )
    assert any("couldn’t spot a question" in c["why"] for c in cards(d))


def test_still_hands_give_no_biggest_movement_card():
    d = report([seg(0, 4, "hello there")], visible=[1] * 100, motion=[0.0] * 100)
    assert not any(c["title"] == "Check what students can see" for c in cards(d))


def test_moving_hands_give_biggest_movement_card():
    motion = [0.0] * 100
    motion[40] = 0.9
    d = report([seg(0, 4, "hello there")], visible=[1] * 100, motion=motion)
    got = [c for c in cards(d) if c["title"] == "Check what students can see"]
    assert got and got[0]["t"] == 7.0


def voice_cards(track, median, start=5.0):
    d = report(
        [seg(start, start + 4, "velocity changes quickly here")],
        track=track,
        median=median,
    )
    return [c for c in cards(d) if "Your voice sounded much" in c["why"]]


def track_with(before, around):
    track = [0.0] * 100
    track[10:23] = [before] * 13
    track[23:30] = around
    return track


def test_big_pitch_jump_needs_enough_voiced_audio():
    thin = track_with(150.0, [290.0, 290.0, 0, 0, 0, 0, 0])
    assert not voice_cards(thin, 150)


def test_big_pitch_jump_with_enough_voiced_audio_is_flagged():
    solid = track_with(150.0, [290.0] * 7)
    assert voice_cards(solid, 150)


def test_pitch_jump_is_measured_against_the_speakers_own_median():
    habitually_high = track_with(100.0, [290.0] * 7)
    assert not voice_cards(habitually_high, 280)


def test_no_words_means_no_rate_or_word_count():
    d = coach.enrich(report(duration=30), PROFILE)
    assert d["rate"] is None and d["wordCount"] is None


def test_card_ids_are_unique():
    d = report([seg(0, 3, "Is that clear?"), seg(3.2, 6, "Okay moving on")])
    replies = [{"term": "", "phrase": "", "answer": "B", "clarity": 5}]
    ids = [c["id"] for c in cards(d, replies)]
    assert len(ids) == len(set(ids)) and len(ids) > 1


def about(got, term):
    return [c for c in got if c["term"] == term]


def quiet_on(text):
    """A term said at a flat pitch with a hand in view: Voice and Gesture evidence."""
    return report(
        [seg(5, 9, text)],
        track=[150.0] * 100,
        median=150,
        visible=[1] * 100,
        motion=[0.0] * 100,
    )


def ask(term):
    return {"term": term, "phrase": "", "answer": None, "clarity": 3}


def test_term_defined_nearby_gets_a_language_card_only_when_asked_about():
    d = report([seg(0, 3, "Velocity means speed with a direction")])
    assert not about(cards(d), "velocity")
    assert [c["kind"] for c in about(cards(d, [ask("velocity")]), "velocity")] == [
        "Language"
    ]


def test_observations_about_one_term_share_one_language_card():
    [card] = about(cards(quiet_on("velocity changes quickly here")), "velocity")
    assert card["id"] == "Language-5.00-velocity" and card["t"] == 5
    assert "definition near this word" in card["why"]
    assert "same pitch" in card["why"] and "hand was visible" in card["why"]
    assert "Say, “Velocity means" in card["action"]
    assert "Point to one example" in card["action"]


def test_merged_card_carries_every_kind_it_holds():
    got = cards(quiet_on("velocity changes quickly here"))
    [card] = about(got, "velocity")
    assert card["kinds"] == ["Language", "Voice", "Gesture"]
    assert all(c["kinds"] == [c["kind"]] for c in got if c is not card)


def test_votes_on_a_merged_card_do_not_change_its_id():
    d = coach.enrich(quiet_on("velocity is like a speedometer"), PROFILE)
    [before] = about(coach.plan(d, PROFILE, [], {}), "velocity")
    [after] = about(coach.plan(d, PROFILE, [], {"Voice": (0, 20)}), "velocity")
    assert before["id"] == after["id"] == "Voice-5.00-velocity"
    assert after["rank"] < before["rank"]


@pytest.mark.parametrize(("uses", "expected"), [(1, 0), (2, 1)])
def test_suffix_candidate_needs_to_be_used_twice(uses, expected):
    d = report([seg(0, 3, "evaporation " * uses)])
    assert len(about(cards(d), "evaporation")) == expected


def test_only_the_five_highest_ranked_cards_are_marked_top():
    words = [
        "velocity",
        "inertia",
        "momentum",
        "frequency",
        "refraction",
        "gravity",
        "cohesion",
    ]
    got = cards(report([seg(i * 20, i * 20 + 3, w) for i, w in enumerate(words)]))
    assert len(got) > 5
    assert [c["rank"] for c in got] == sorted((c["rank"] for c in got), reverse=True)
    assert [c["top"] for c in got] == [True] * 5 + [False] * (len(got) - 5)


def test_card_copy_speaks_as_we():
    got = cards(quiet_on("velocity changes quickly here"))
    copy = " ".join(c[k] for c in got for k in ("title", "why", "action"))
    assert "We couldn’t find" in copy and "We couldn’t spot" in copy
    assert not re.search(r"\bI\b", copy)


def busy_db(monkeypatch, writes=True):
    real = data.db

    @contextmanager
    def busy(write=False, tenant=None):
        if write and writes:
            raise OperationalError("the server closed the connection")
        with real(write, tenant) as c:
            yield c

    monkeypatch.setattr(data, "db", busy)


def test_busy_database_during_a_sweep_does_not_fail_the_running_job(home, monkeypatch):
    running = lesson("running")
    lesson("deleting")
    stub_child(monkeypatch)
    monkeypatch.setattr(data, "SWEEP", 0.1)
    calls = []

    def locked(target):
        calls.append(target)
        raise OperationalError("the server closed the connection")

    monkeypatch.setattr(data, "cleanup", locked)
    stop = threading.Event()
    worker = threading.Thread(target=data.process, args=(job(running), stop))
    worker.start()
    try:
        for _ in range(50):
            if len(calls) >= 2:
                break
            time.sleep(0.1)
        assert len(calls) >= 2 and worker.is_alive()
        assert row(running)["state"] == "running"
    finally:
        stop.set()
        worker.join(10)


def test_busy_database_at_shutdown_leaves_the_job_unfailed_and_kills_the_child(
    home, monkeypatch
):
    uid = lesson("running")
    child = stub_child(monkeypatch)
    sleeps = []
    monkeypatch.setattr(data.time, "sleep", sleeps.append)
    busy_db(monkeypatch)
    stop = threading.Event()
    stop.set()
    data.process(job(uid), stop)
    assert row(uid)["state"] == "running"
    assert child.killed and not sleeps


@pytest.mark.skipif(sys.platform != "win32", reason="Windows process trees")
def test_terminate_calls_taskkill_by_full_path(monkeypatch):
    calls = []
    monkeypatch.setattr(data.subprocess, "run", lambda argv, **k: calls.append(argv))
    data.terminate(Child())
    exe = calls[0][0]
    assert Path(exe).is_absolute() and exe.lower().endswith("system32\\taskkill.exe")
