"""Compare Whisper decoding settings on public long-form talks (TED-LIUM 3 test, via distil-whisper/tedlium-long-form).

Run from the repo root with the project venv: python -m ml.asr_bench <bench dir> [config ...]
The bench dir holds <talk>.wav files and refs.json ({id, text}). Results are appended per (config, talk) to
<bench dir>/results.jsonl, so an interrupted run resumes where it stopped. WER uses a simple normaliser
(lowercase, letters/digits/apostrophes, fillers removed); TED-LIUM spells numbers as words, so absolute WER is
inflated by digit output. Compare configs with each other, not with published WER figures.
"""

import json
import re
import sys
import time
from pathlib import Path

from faster_whisper import BatchedInferencePipeline, WhisperModel, decode_audio

from service.text import ROOT

TALKS = ["RobertGupta", "GaryFlake", "EricMead_2009P_EricMead", "DanBarber"]
FILLERS = {"uh", "um", "hum", "ah", "er", "mm", "hmm"}
CONFIGS = {
    "turbo-beam5-t4": {"model": "turbo", "beam_size": 5, "threads": 4},
    "turbo-beam1-t4": {"model": "turbo", "beam_size": 1, "threads": 4},
    "turbo-beam5-t8": {"model": "turbo", "beam_size": 5, "threads": 8},
    "turbo-batched8-t8": {"model": "turbo", "beam_size": 1, "threads": 8, "batch": 8},
    "small-beam5-t4": {"model": "asr", "beam_size": 5, "threads": 4},
}


def words(text):
    return [w for w in re.findall(r"[a-z0-9']+", text.lower()) if w not in FILLERS]


def wer(ref, hyp):
    prev = list(range(len(hyp) + 1))
    for i, r in enumerate(ref, 1):
        cur = [i] + [0] * len(hyp)
        for j, h in enumerate(hyp, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (r != h))
        prev = cur
    return prev[-1] / max(1, len(ref))


def main():
    bench = Path(sys.argv[1])
    names = sys.argv[2:] or list(CONFIGS)
    refs = {r["id"]: r["text"] for r in json.loads((bench / "refs.json").read_text())}
    out = bench / "results.jsonl"
    done = set()
    if out.exists():
        done = {(r["config"], r["talk"]) for r in map(json.loads, out.read_text().splitlines())}
    for name in names:
        cfg = CONFIGS[name]
        model = WhisperModel(
            str(ROOT / "weights" / cfg["model"]),
            device="cpu",
            compute_type="int8",
            cpu_threads=cfg["threads"],
            local_files_only=True,
        )
        runner = BatchedInferencePipeline(model) if cfg.get("batch") else model
        for talk in TALKS:
            if (name, talk) in done:
                continue
            audio = decode_audio(str(bench / f"{talk}.wav"))
            kw = {
                "language": "en",
                "beam_size": cfg["beam_size"],
                "word_timestamps": True,
                "vad_filter": True,
                "condition_on_previous_text": False,
                "temperature": 0.0,
            }
            if cfg.get("batch"):
                kw["batch_size"] = cfg["batch"]
            else:
                kw.update(vad_parameters={"min_silence_duration_ms": 550}, hallucination_silence_threshold=2.0)
            start = time.perf_counter()
            parts, _ = runner.transcribe(audio, **kw)
            hyp = " ".join(s.text for s in parts)
            seconds = time.perf_counter() - start
            row = {
                "config": name,
                "talk": talk,
                "audio_s": round(len(audio) / 16000, 1),
                "seconds": round(seconds, 1),
                "rtf": round(seconds / (len(audio) / 16000), 3),
                "wer": round(wer(words(refs[talk]), words(hyp)), 4),
            }
            with out.open("a") as f:
                f.write(json.dumps(row) + "\n")
            print(json.dumps(row), flush=True)
        del runner, model


if __name__ == "__main__":
    main()
