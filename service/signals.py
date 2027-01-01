"""Isolated media process. Relative times use seconds on the canonical playback file."""

import json
import math
import os
import re
import subprocess
import sys
import threading
import time
from difflib import SequenceMatcher
from pathlib import Path

import av
import imageio_ffmpeg
import numpy as np

from .failures import MAX_PIXELS, MAX_SECONDS, Failure
from .text import ROOT

FF = imageio_ffmpeg.get_ffmpeg_exe()
FPS = 5


def probe(src):
    try:
        return measure(src)
    except Failure:
        raise
    except (av.error.FFmpegError, ValueError):
        raise Failure("unreadable") from None


def measure(src):
    with open(src, "rb") as fh:
        magic = fh.read(12)
    fmt = (
        "mov"
        if magic[4:8] == b"ftyp"
        else "matroska"
        if magic.startswith(b"\x1aE\xdf\xa3")
        else None
    )
    if not fmt:
        raise Failure("unreadable")
    with av.open(
        str(src), format=fmt, options={"protocol_whitelist": "file"}
    ) as stream:
        if not stream.streams.video:
            raise Failure("unreadable")
        v = stream.streams.video[0]
        d = stream.duration / av.time_base if stream.duration else 0
        video = float(v.duration * v.time_base) if v.duration else d
        d = d or video
        if not d:
            # Browser-recorded WebM often has no duration anywhere in its headers.
            end = 0
            for packet in stream.demux(v):
                if packet.pts is not None:
                    end = max(end, packet.pts + (packet.duration or 0))
            d = video = float(end * v.time_base)
        if not d or v.width * v.height <= 0:
            raise Failure("unreadable")
        if d > MAX_SECONDS:
            raise Failure("too_long", seconds=round(float(d)))
        if d < 1:
            raise Failure("too_short")
        if v.width * v.height > MAX_PIXELS:
            raise Failure("too_large", width=v.width, height=v.height)
        return fmt, float(d), bool(stream.streams.audio), float(video)


def convert(src, dest):
    fmt, length, *_ = probe(src)
    tmp = dest.with_suffix(".tmp.mp4")
    command = [
        FF,
        "-nostdin",
        "-loglevel",
        "error",
        "-y",
        "-protocol_whitelist",
        "file",
        "-f",
        fmt,
        "-i",
        str(src),
        "-map",
        "0:v:0",
        "-map",
        "0:a:0?",
        "-map_metadata",
        "-1",
        "-sn",
        "-dn",
        "-t",
        str(min(MAX_SECONDS, length + 0.25)),
        "-vf",
        "scale=1280:720:force_original_aspect_ratio=decrease:force_divisible_by=2:reset_sar=1",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-threads",
        "3",
        "-crf",
        "22",
        "-preset",
        "veryfast",
        "-r",
        "24",
        "-c:a",
        "aac",
        "-ac",
        "1",
        "-ar",
        "44100",
        "-movflags",
        "+faststart",
        str(tmp),
    ]
    try:
        subprocess.run(command, check=True, timeout=5400)
    except subprocess.CalledProcessError:
        raise Failure("unreadable") from None
    if abs(probe(tmp)[1] - length) > 2:
        raise Failure("unreadable")
    tmp.replace(dest)


def audio(path, raw):
    """Write the sound track to raw as 16 kHz mono float32 samples and return their count."""
    try:
        subprocess.run(
            [
                FF,
                "-nostdin",
                "-loglevel",
                "error",
                "-y",
                "-i",
                str(path),
                "-vn",
                "-af",
                "aresample=async=1:first_pts=0",
                "-f",
                "f32le",
                "-ac",
                "1",
                "-ar",
                "16000",
                str(raw),
            ],
            check=True,
            timeout=600,
        )
    except BaseException:
        raw.unlink(missing_ok=True)
        raise
    return raw.stat().st_size // 4


def pitch(samples):
    import parselmouth
    from scipy.ndimage import gaussian_filter1d

    # Gaussian amplitude response of 0.03 at 700 Hz. Estimate F0 every 10 ms.
    sigma = 16000 * math.sqrt(-2 * math.log(0.03)) / (2 * math.pi * 700)
    result = []
    valid = []
    for offset in range(0, len(samples), 480000):
        signal = samples[offset : offset + 480000]
        if len(signal) < 1600:
            break
        filtered = gaussian_filter1d(signal, sigma)
        sound = parselmouth.Sound(filtered, sampling_frequency=16000)
        p = sound.to_pitch_ac(
            time_step=0.01, pitch_floor=60, pitch_ceiling=550, voicing_threshold=0.5
        )
        hz = p.selected_array["frequency"]
        group = (p.xs() * FPS).astype(int)
        valid.extend(hz[hz > 0].tolist())
        for i in range(math.ceil(len(signal) / 3200)):
            a = hz[(group == i) & (hz > 0)]
            result.append(round(float(np.median(a)), 1) if len(a) >= 5 else 0)
    if len(valid) < 60:
        return {"track": []}
    low, med, high = np.percentile(valid, [10, 50, 90])
    return {
        "track": result,
        "low": round(float(low)),
        "median": round(float(med)),
        "high": round(float(high)),
        "span": round(12 * math.log2(high / low), 1),
        "seconds": round(len(valid) / 100, 1),
    }


def token(word):
    return re.sub(r"[^\w'’-]", "", word).casefold()


def reconcile(rows, alternate, hints):
    """Align hypotheses by time and neighboring words. Grammar changes never belong here."""
    preferred = {token(x) for x in hints.split()}
    fixes = 0
    for row in rows:
        if not row["verify"]:
            continue
        words = row["words"]
        others = [
            w
            for w in alternate
            if row["t"] - 0.4 <= (w[0] + w[1]) / 2 <= row["end"] + 0.4
        ]
        a, b = ([token(w[2]) for w in src] for src in (words, others))
        confirmed = set()
        disputed = set()
        for op, i, j, k, l in SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
            if op == "equal":
                for ix in range(i, j):
                    other = others[k + ix - i]
                    if abs(other[0] - words[ix][0]) < 0.6 and other[3] >= 0.65:
                        confirmed.add(ix)
                continue
            disputed.update(range(i, j))
            if (
                op != "replace"
                or j - i != 1
                or l - k != 1
                or not i
                or not k
                or j >= len(a)
                or l >= len(b)
            ):
                continue
            orig, candidate = words[i], others[k]
            if (
                a[i - 1] != b[k - 1]
                or a[j] != b[l]
                or abs(orig[0] - candidate[0]) > 0.45
            ):
                continue
            if (
                orig[3] >= 0.4
                or candidate[3] < 0.9
                or b[k] not in preferred
                or a[i] in preferred
            ):
                continue
            if (
                not (a[i].isalpha() and b[k].isalpha())
                or len(b[k]) < 4
                or {a[i], b[k]} & {"not", "never", "no", "none", "without"}
            ):
                continue
            if SequenceMatcher(None, a[i], b[k]).ratio() < 0.65:
                continue
            old = orig[2]
            if row["text"].count(old) != 1 or not re.fullmatch(
                r"[A-Za-z]+[.,?!]?", old
            ):
                continue
            letters = "".join(c for c in candidate[2] if c.isalpha())
            base = re.match(r"[A-Za-z]+", old).group()
            if base.isupper() and len(base) > 1:
                letters = letters.upper()
            elif base[0].isupper():
                letters = letters.capitalize()
            else:
                letters = letters.lower()
            new = letters + old[len(base) :]
            updated = re.sub(
                r"(?<!\w)" + re.escape(old) + r"(?!\w)",
                lambda m, word=new: word,
                row["text"],
                count=1,
            )
            if updated == row["text"]:
                continue
            row["text"] = updated
            words[i] = (orig[0], orig[1], new, candidate[3])
            fixes += 1
            confirmed.add(i)
        if (
            all(w[3] >= 0.4 or ix in confirmed for ix, w in enumerate(words))
            and len(confirmed) >= 0.8 * len(words)
            and disputed <= confirmed
        ):
            row["verify"] = False
    return fixes


def transcribe(samples, length, progress, hints=""):
    from faster_whisper import WhisperModel

    # Keep two cores for the studio; past 8 threads ml/asr_bench.py measured no further gain worth it.
    threads = min(8, max(2, os.cpu_count() - 2)) if os.cpu_count() else 4

    def load(name):
        return WhisperModel(
            str(ROOT / "weights" / name),
            device="cpu",
            compute_type="int8",
            cpu_threads=threads,
            local_files_only=True,
        )

    model = load("turbo")
    language, probability, _ = model.detect_language(
        samples[: 30 * 16000], vad_filter=True
    )
    rows = []
    parts, _ = model.transcribe(
        samples,
        language="en",
        beam_size=5,
        word_timestamps=True,
        hotwords=hints or None,
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 550},
        condition_on_previous_text=False,
        temperature=0.0,
        hallucination_silence_threshold=2.0,
    )

    def timed(s, offset=0):
        return [
            (
                round(offset + w.start, 2),
                round(offset + w.end, 2),
                w.word.strip(),
                round(float(w.probability), 2),
            )
            for w in s.words or []
        ]

    for s in parts:
        words = timed(s)
        if words and s.text.strip() and s.start < length:
            rows.append(
                {
                    "t": round(float(s.start), 2),
                    "end": round(float(min(length, s.end)), 2),
                    "text": s.text.strip(),
                    "words": words,
                    "verify": bool(
                        s.avg_logprob < -0.65 or any(w[3] < 0.4 for w in words)
                    ),
                }
            )
        progress("Writing down your lesson", 0.8 * min(1, s.end / length))
    del model, parts
    stats = {
        "model": "large-v3-turbo",
        "checked": sum(r["verify"] for r in rows),
        "changes": 0,
    }
    if language != "en" or probability < 0.8:
        stats["language"] = {
            "code": language,
            "probability": round(float(probability), 2),
        }
    # Merge neighboring uncertain spans so we listen to the audio only once per window.
    windows = []
    for i, r in enumerate(rows):
        if not r["verify"]:
            continue
        start, stop = max(0, r["t"] - 2), min(length, r["end"] + 2)
        if windows and start <= windows[-1][1] and stop - windows[-1][0] < 29:
            windows[-1][1] = stop
            windows[-1][2].append(i)
        else:
            windows.append([start, stop, [i]])
    if windows:
        try:
            second = load("asr")
            for n, (start, stop, ids) in enumerate(windows):
                progress(
                    "Listening again to unclear words", 0.8 + 0.2 * n / len(windows)
                )
                parts, _ = second.transcribe(
                    samples[int(start * 16000) : int(stop * 16000)],
                    language="en",
                    word_timestamps=True,
                    temperature=0.0,
                    beam_size=5,
                    condition_on_previous_text=False,
                )
                alternate = [w for s in parts for w in timed(s, start)]
                stats["changes"] += reconcile([rows[i] for i in ids], alternate, hints)
        except (RuntimeError, ValueError, OSError):
            stats["partial"] = True
    return rows, stats


def hands(path, duration, region, progress):
    import mediapipe as mp

    v = mp.tasks.vision
    opts = v.GestureRecognizerOptions(
        base_options=mp.tasks.BaseOptions(
            model_asset_path=str(ROOT / "weights/gesture.task")
        ),
        num_hands=2,
        running_mode=v.RunningMode.VIDEO,
        min_hand_detection_confidence=0.55,
        min_tracking_confidence=0.55,
    )
    # Restrict analysis to the teaching area selected by the instructor.
    crop = {
        "left": "crop=iw*0.6:ih:0:0,",
        "right": "crop=iw*0.6:ih:iw*0.4:0,",
        "center": "crop=iw*0.6:ih:iw*0.2:0,",
    }.get(region, "")
    vf = (
        f"fps={FPS},"
        + crop
        + "scale=608:608:force_original_aspect_ratio=decrease,pad=608:608:(ow-iw)/2:(oh-ih)/2"
    )
    cmd = [
        FF,
        "-loglevel",
        "error",
        "-nostdin",
        "-i",
        str(path),
        "-an",
        "-vf",
        vf,
        "-pix_fmt",
        "rgb24",
        "-f",
        "rawvideo",
        "-",
    ]
    frames = []
    previous = []
    with (
        v.GestureRecognizer.create_from_options(opts) as model,
        subprocess.Popen(cmd, stdout=subprocess.PIPE) as pipe,
    ):
        try:
            while True:
                raw = pipe.stdout.read(608 * 608 * 3)
                if len(raw) != 608 * 608 * 3:
                    break
                frame = mp.Image(
                    image_format=mp.ImageFormat.SRGB,
                    data=np.frombuffer(raw, np.uint8).reshape(608, 608, 3),
                )
                output = model.recognize_for_video(frame, len(frames) * 200)
                wrists = []
                poses = []
                speed = 0
                for hand, classes in zip(output.hand_landmarks, output.gestures):
                    wrist = np.array([hand[0].x, hand[0].y])
                    scale = max(
                        0.035, math.hypot(hand[9].x - hand[0].x, hand[9].y - hand[0].y)
                    )
                    wrists.append(wrist)
                    if previous:
                        dist = min(np.linalg.norm(p - wrist) for p in previous)
                        if dist < 0.25:
                            speed = max(speed, dist / scale)
                    if (
                        classes
                        and classes[0].score >= 0.65
                        and classes[0].category_name != "None"
                    ):
                        poses.append(classes[0].category_name.replace("_", " ").lower())
                previous = wrists
                frames.append(
                    (len(wrists), round(float(speed), 2), poses[0] if poses else "")
                )
                if len(frames) % 50 == 0:
                    progress("Tracking hands", min(1, len(frames) / (FPS * duration)))
        finally:
            if pipe.poll() is None:
                pipe.kill()
    if len(frames) < max(1, int(duration * FPS * 0.94)):
        raise ValueError("Incomplete gesture coverage")
    events = []
    for i, (_, _, pose) in enumerate(frames):
        if not pose:
            continue
        if events and events[-1]["pose"] == pose and i - events[-1]["last"] <= 2:
            events[-1]["last"] = i
            events[-1]["hits"] += 1
        else:
            events.append({"pose": pose, "t": i / FPS, "last": i, "hits": 1})
    return {
        "visible": [a for a, b, c in frames],
        "motion": [b for a, b, c in frames],
        "events": [
            {"pose": e["pose"], "t": e["t"], "end": (e["last"] + 1) / FPS}
            for e in events
            if e["hits"] >= 3
        ],
    }


def read(folder, stage):
    return json.loads((folder / f"{stage}.json").read_text(encoding="utf8"))


def samples(folder):
    return np.fromfile(folder / "audio.f32", np.float32)


def check(folder, job, progress):
    progress("Checking the video", 0)
    return {"duration": probe(folder / "input")[1]}


def transcode(folder, job, progress):
    progress("Preparing video", 0)
    convert(folder / "input", folder / "play.mp4")
    _, length, has_audio, video = probe(folder / "play.mp4")
    return {"duration": length, "audio": has_audio, "video": video}


def sound(folder, job, progress):
    if not read(folder, "transcode")["audio"]:
        return {
            "samples": 0,
            "alerts": [
                "This video has no sound. We can only check hand movements."
                if job["region"] != "off"
                else "No speech was detected. This video has no sound and hand tracking is off, so there is nothing to check."
            ],
        }
    progress("Measuring voice", 0)
    return {"samples": audio(folder / "play.mp4", folder / "audio.f32"), "alerts": []}


def voice(folder, job, progress):
    out = {"voice": {"track": []}, "alerts": []}
    if not read(folder, "audio")["samples"]:
        return out
    progress("Measuring voice", 0)
    try:
        out["voice"] = pitch(samples(folder))
    except Exception:  # noqa: BLE001 - isolate failures across native inference and worker boundaries
        out["alerts"].append(
            "We couldn’t measure changes in your voice. Check whether the audio is clear."
        )
    else:
        if not out["voice"]["track"]:
            out["alerts"].append(
                "There wasn’t enough clear speech to measure your voice, so voice suggestions are unavailable."
            )
    return out


def speech(folder, job, progress):
    out = {"segments": [], "alerts": [], "models": {}}
    if not read(folder, "audio")["samples"]:
        return out
    progress("Writing down your lesson", 0)
    length = read(folder, "transcode")["duration"]
    try:
        out["segments"], out["speech"] = transcribe(
            samples(folder), length, progress, job["hints"]
        )
        out["models"]["asr"] = "turbo/model.bin"
        if out["speech"]["checked"]:
            out["models"]["asr_glossary"] = "asr/model.bin"
        if out["speech"].get("partial"):
            out["alerts"].append(
                "We transcribed the lesson, but couldn’t finish the second listen."
            )
        if out["speech"].get("language"):
            out["alerts"].append(
                "This recording may not be in English. Transcripts and suggestions assume English speech."
            )
    except Exception:  # noqa: BLE001 - isolate failures across native inference and worker boundaries
        out["alerts"].append(
            "We couldn’t write down the speech. If this keeps happening, run Setup.cmd again."
        )
    if not out["segments"]:
        out["alerts"].append(
            "We need a clear English transcript to check your vocabulary."
        )
    return out


def movement(folder, job, progress):
    out = {
        "gestures": {"visible": [], "events": [], "motion": []},
        "alerts": [],
        "models": {},
    }
    if job["region"] == "off":
        return out
    progress("Tracking hands", 0)
    try:
        out["gestures"] = hands(
            folder / "play.mp4",
            read(folder, "transcode")["video"],
            job["region"],
            progress,
        )
        out["models"]["hands"] = "gesture.task"
    except Exception:  # noqa: BLE001 - isolate failures across native inference and worker boundaries
        out["alerts"].append(
            "We couldn’t check hand movements. If this keeps happening, run Setup.cmd again."
        )
    return out


STAGES = {
    "probe": check,
    "transcode": transcode,
    "audio": sound,
    "pitch": voice,
    "asr": speech,
    "hands": movement,
}


def run(folder, names):
    """Run stages in order. Each output lands whole in <stage>.json, which the worker watches for."""
    job = json.loads((folder / "job.json").read_text(encoding="utf8"))
    for name in names:

        def progress(label, share, name=name):
            print(json.dumps([name, label, round(share, 3)]), flush=True)

        started = time.monotonic()
        out = STAGES[name](folder, job, progress)
        out["seconds"] = round(time.monotonic() - started, 3)
        part = folder / f"{name}.json.part"
        part.write_text(json.dumps(out), encoding="utf8")
        part.replace(folder / f"{name}.json")


def orphaned():
    # The worker holds this pipe open; end of input means it died, so stop rather than run unseen.
    sys.stdin.buffer.read()
    os._exit(1)


if __name__ == "__main__":
    if sys.argv[1] == "--probe":
        try:
            print(json.dumps({"duration": probe(sys.argv[2])[1]}))
        except Failure as e:
            print(json.dumps(e.record()))
        sys.exit()
    threading.Thread(target=orphaned, daemon=True).start()
    folder, names = Path(sys.argv[1]), sys.argv[2:]
    try:
        run(folder, names)
    except (Failure, subprocess.TimeoutExpired) as e:
        failure = e if isinstance(e, Failure) else Failure("timeout")
        (folder / f"{names[0]}.failure").write_text(
            json.dumps(failure.record()), encoding="utf8"
        )
        sys.exit(1)


