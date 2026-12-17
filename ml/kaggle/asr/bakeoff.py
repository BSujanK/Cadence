"""Kaggle (T4 GPU): speech-recognition bake-off for Cadence on public English speech. Nothing is trained.

Models: Cohere Transcribe 2.0 (2B) and its Nano (450M) via transformers >= 5.27; NVIDIA Parakeet TDT 0.6B v3
via NeMo, plain and with GPU phrase boosting (per-recording term list); faster-whisper large-v3-turbo as the
baseline (the model Cadence ships today, here on CUDA fp16, beam 5, vad_filter).
Data (evaluation only): TED-LIUM 3 test whole talks (distil-whisper/tedlium-long-form, CC BY-NC-ND 3.0),
AMI IHM test (edinburghcstr/ami, CC-BY-4.0) and Earnings-22 test (distil-whisper/earnings22 chunked,
CC-BY-SA-4.0): about one hour of utterances each, a seed-0 random sample.
Per model and dataset: WER (Whisper EnglishTextNormalizer) with a 1,000-resample bootstrap, RTFx and peak GPU
memory with word timestamps on (TED also without), word-timestamp consistency against Whisper-turbo (not ground
truth), and glossary-term recall on TED-LIUM. The boost list comes from the reference, so boosted recall is
optimistic. Hypotheses and per-variant results are written to /kaggle/working/asr/. A model that fails to
install or run is recorded and the others continue.
"""

import glob
import io
import json
import os
import random
import shutil
import site
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SMOKE = False
WORKERS = ["whisper", "cohere-2b", "cohere-nano", "parakeet"]
SEED = 0
HOURS_BUDGET = 8.5
ROOT = Path("/kaggle/working/asr")
DATA = Path("/tmp/asr_data")
SAMPLE_RATE = 16000
MAX_UTTERANCE_S = 35.0
SAMPLE_HOURS_S = 3600.0
SMOKE_TALKS = ["RobertGupta", "GaryFlake"]
SMOKE_UTTERANCES = {"ami": 50, "earnings22": 30}
SCORE_ONLY = os.environ.get("CADENCE_ASR_SCORE")
STARTED = time.time()

WORKER_SRC = r"""__INLINE:asr/worker.py__"""


def pip(*args):
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", *args], check=True)


if not SCORE_ONLY:
    pip(
        "faster-whisper",
        "transformers>=5.27",
        "accelerate",
        "soundfile",
        "whisper_normalizer",
        "wordfreq",
        "jiwer",
        "nvidia-ml-py",
    )

import numpy as np
import pyarrow.parquet as pq
import soundfile as sf
from huggingface_hub import HfApi, HfFileSystem
from jiwer import process_words
from whisper_normalizer.english import EnglishTextNormalizer
from wordfreq import top_n_list

NORM = EnglishTextNormalizer()
COMMON = set(top_n_list("en", 20000))


def tokens(text):
    return NORM(text).split()


def to_wav(blob, path):
    y, sr = sf.read(io.BytesIO(blob), dtype="float32")
    if y.ndim > 1:
        y = y.mean(axis=1)
    if sr != SAMPLE_RATE:
        from math import gcd

        from scipy.signal import resample_poly

        g = gcd(SAMPLE_RATE, sr)
        y = resample_poly(y, SAMPLE_RATE // g, sr // g).astype("float32")
    sf.write(path, y, SAMPLE_RATE, subtype="PCM_16")
    return len(y) / SAMPLE_RATE


def terms_for(ref_tokens):
    counts = {}
    for t in ref_tokens:
        counts[t] = counts.get(t, 0) + 1
    return sorted(t for t, n in counts.items() if n <= 3 and len(t) >= 7 and t.isalpha() and t not in COMMON)


def parquet_files(repo, prefix):
    files = sorted(f for f in HfApi().list_repo_files(repo, repo_type="dataset") if f.startswith(prefix))
    if not files:
        raise RuntimeError(f"no parquet files under {prefix} in {repo}")
    return files


def prepare_tedlium():
    repo = "distil-whisper/tedlium-long-form"
    fs = HfFileSystem()
    items = []
    for f in parquet_files(repo, "data/test-"):
        with fs.open(f"datasets/{repo}/{f}", "rb") as fh:
            rows = pq.ParquetFile(fh).read(columns=["audio", "text", "speaker_id"]).to_pylist()
        for r in rows:
            if SMOKE and r["speaker_id"] not in SMOKE_TALKS:
                continue
            path = DATA / "tedlium" / f"{r['speaker_id']}.wav"
            path.parent.mkdir(parents=True, exist_ok=True)
            ref_tokens = tokens(r["text"])
            items.append(
                {
                    "id": r["speaker_id"],
                    "wav": str(path),
                    "ref": " ".join(ref_tokens),
                    "terms": terms_for(ref_tokens),
                    "dur": to_wav(r["audio"]["bytes"], path),
                }
            )
    return items


SEGMENT_SETS = {
    "ami": {
        "repo": "edinburghcstr/ami",
        "prefix": "ihm/test-",
        "meta": ["audio_id", "text", "begin_time", "end_time"],
        "id": lambda r: r["audio_id"],
        "text": lambda r: r["text"],
        "dur": lambda r: r["end_time"] - r["begin_time"],
        "audio_col": "audio",
    },
    "earnings22": {
        "repo": "distil-whisper/earnings22",
        "prefix": "chunked/test-",
        "meta": ["file_id", "segment_id", "transcription", "start_ts", "end_ts"],
        "id": lambda r: f"{r['file_id']}_{r['segment_id']}",
        "text": lambda r: r["transcription"],
        "dur": lambda r: r["end_ts"] - r["start_ts"],
        "audio_col": "audio",
    },
}


def prepare_segments(name):
    spec = SEGMENT_SETS[name]
    repo, fs = spec["repo"], HfFileSystem()
    files = parquet_files(repo, spec["prefix"])[: 4 if SMOKE else None]

    def read_meta(f):
        with fs.open(f"datasets/{repo}/{f}", "rb") as fh:
            return pq.ParquetFile(fh).read(columns=spec["meta"]).to_pylist()

    with ThreadPoolExecutor(8) as pool:
        shards = list(pool.map(read_meta, files))
    rows = []
    for fi, shard in enumerate(shards):
        for ri, r in enumerate(shard):
            ref = " ".join(tokens(spec["text"](r)))
            if ref and 0.5 <= spec["dur"](r) <= MAX_UTTERANCE_S:
                rows.append((fi, ri, spec["id"](r), ref, spec["dur"](r)))
    print(f"{name}: {len(rows)} usable utterances in {len(files)} shards", flush=True)
    random.Random(SEED).shuffle(rows)
    picked, total = [], 0.0
    for row in rows:
        if SMOKE and len(picked) >= SMOKE_UTTERANCES[name]:
            break
        if not SMOKE and total >= SAMPLE_HOURS_S:
            break
        picked.append(row)
        total += row[4]
    if len({p[2] for p in picked}) != len(picked):
        raise RuntimeError(f"{name}: duplicate utterance ids in the sample")
    by_file = {}
    for fi, ri, uid, ref, _ in picked:
        by_file.setdefault(fi, {})[ri] = (uid, ref)
    items = []
    for fi, wanted in by_file.items():
        with fs.open(f"datasets/{repo}/{files[fi]}", "rb") as fh:
            pf = pq.ParquetFile(fh)
            start = 0
            for g in range(pf.num_row_groups):
                size = pf.metadata.row_group(g).num_rows
                hit = [ri for ri in wanted if start <= ri < start + size]
                if hit:
                    col = pf.read_row_group(g, columns=[spec["audio_col"]]).column(spec["audio_col"])
                    for ri in hit:
                        uid, ref = wanted[ri]
                        path = DATA / name / f"{uid}.wav"
                        path.parent.mkdir(parents=True, exist_ok=True)
                        dur = to_wav(col[ri - start].as_py()["bytes"], path)
                        items.append({"id": uid, "wav": str(path), "ref": ref, "dur": dur})
                start += size
    items.sort(key=lambda it: it["id"])
    print(f"{name}: {len(items)} utterances, {sum(i['dur'] for i in items) / 3600:.2f} h", flush=True)
    return items


def prepare():
    DATA.mkdir(parents=True, exist_ok=True)
    manifest = {"tedlium": prepare_tedlium(), "ami": prepare_segments("ami"), "earnings22": prepare_segments("earnings22")}
    for name, items in manifest.items():
        print(f"{name}: {len(items)} units, {sum(i['dur'] for i in items) / 3600:.2f} h", flush=True)
    (DATA / "manifest.json").write_text(json.dumps(manifest), encoding="utf8")
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / "manifest_refs.json").write_text(
        json.dumps({k: [{x: v for x, v in it.items() if x != "wav"} for it in items] for k, items in manifest.items()}),
        encoding="utf8",
    )
    return DATA / "manifest.json"


def worker_env(model):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="0")
    if model != "parakeet":
        # ctranslate2 does not find the CUDA libraries that the image's torch ships unless they are on the path.
        libs = [d for sp in site.getsitepackages() for d in glob.glob(f"{sp}/nvidia/*/lib")]
        env["LD_LIBRARY_PATH"] = ":".join(libs + [env.get("LD_LIBRARY_PATH", "")])
    return env


def run_worker(python, model, manifest):
    log = ROOT / "logs" / f"{model}.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    script = DATA / "worker.py"
    script.write_text(WORKER_SRC, encoding="utf8")
    proc = subprocess.Popen(
        [python, str(script), model, str(manifest), str(ROOT / "hyp")],
        env=worker_env(model),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )
    with log.open("w", encoding="utf8") as out:
        for line in proc.stdout:
            out.write(line)
            if line.startswith(f"[{model}]") or "Error" in line or "Traceback" in line:
                print(line.rstrip(), flush=True)
    code = proc.wait()
    print(f"worker {model} exited {code} after {(time.time() - STARTED) / 3600:.2f} h", flush=True)
    return code


def nemo_python():
    # NeMo pins older lightning/omegaconf than the rest of the stack and pulls its own torch, so it gets an isolated
    # venv (the image's torchvision does not match that torch). The image's Python has no ensurepip, so uv makes it.
    venv = DATA / "nemo_venv"
    py = str(venv / "bin" / "python")
    try:
        pip("uv")
        subprocess.run([sys.executable, "-m", "uv", "venv", "--python", sys.executable, str(venv)], check=True)
        subprocess.run(
            [sys.executable, "-m", "uv", "pip", "install", "--python", py, "nemo_toolkit[asr]==3.0.0", "torch==2.12.0", "nvidia-ml-py"],
            check=True,
        )
        check = "import torch, nemo.collections.asr; assert torch.cuda.is_available(), 'no CUDA in the NeMo venv'"
        subprocess.run([py, "-c", check], check=True)
        return py
    except subprocess.CalledProcessError as e:
        print(f"NeMo install failed: {e}", flush=True)
        return None


def wer_counts(ref, hyp):
    out = process_words(ref, hyp)
    return out.substitutions, out.deletions, out.insertions, len(ref.split())


def bootstrap(pairs, n=1000):
    # pairs: (numerator, denominator) per recording or utterance; returns the 95% interval of the pooled ratio.
    arr = np.array(pairs, dtype=float)
    rng = np.random.default_rng(SEED)
    idx = rng.integers(0, len(arr), size=(n, len(arr)))
    sums = arr[idx].sum(axis=1)
    ratios = sums[:, 0] / np.maximum(sums[:, 1], 1)
    return float(np.percentile(ratios, 2.5)), float(np.percentile(ratios, 97.5))


def word_starts(words):
    out = []
    for w, start, _ in words or []:
        out += [(t, start) for t in tokens(w)]
    return out


def start_diffs(ours, reference):
    from difflib import SequenceMatcher

    a, b = word_starts(ours), word_starts(reference)
    match = SequenceMatcher(None, [t for t, _ in a], [t for t, _ in b], autojunk=False)
    diffs = []
    for block in match.get_matching_blocks():
        for k in range(block.size):
            diffs.append(abs(a[block.a + k][1] - b[block.b + k][1]))
    return diffs, len(a)


def term_hits(terms, ref_tokens, hyp_tokens):
    ref_counts, hyp_counts = {}, {}
    for t in ref_tokens:
        ref_counts[t] = ref_counts.get(t, 0) + 1
    for t in hyp_tokens:
        hyp_counts[t] = hyp_counts.get(t, 0) + 1
    return sum(min(ref_counts[t], hyp_counts.get(t, 0)) for t in terms), sum(ref_counts[t] for t in terms)


def score(manifest, root):
    refs = {k: {it["id"]: it for it in v} for k, v in manifest.items()}
    hyps = {}
    for f in sorted((root / "hyp").glob("*.json")):
        p = json.loads(f.read_text(encoding="utf8"))
        hyps[(p["variant"], p["dataset"])] = p
    reference = hyps.get(("whisper-large-v3-turbo", "tedlium"))
    ref_words = {r["id"]: r["words"] for r in reference["items"]} if reference and not reference["error"] else {}
    rows = []
    for (variant, dataset), p in sorted(hyps.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        row = {"variant": variant, "dataset": dataset, "audio_s": p["audio_s"], "error": p["error"]}
        if p["error"]:
            rows.append(row)
            continue
        per_unit, term_pairs, diffs, timed_words, all_words = [], [], [], 0, 0
        for r in p["items"]:
            item = refs[dataset][r["id"]]
            hyp_tokens = tokens(r["text"])
            s, d, i, n = wer_counts(item["ref"], " ".join(hyp_tokens))
            per_unit.append({"id": r["id"], "sub": s, "del": d, "ins": i, "n": n})
            if r["words"]:
                timed_words += sum(1 for w in r["words"] if w[1] is not None and w[2] is not None)
                all_words += len(r["words"])
            if dataset == "tedlium":
                term_pairs.append(term_hits(item["terms"], item["ref"].split(), hyp_tokens))
                if variant != "whisper-large-v3-turbo" and r["words"] and r["id"] in ref_words:
                    unit_diffs, _ = start_diffs(r["words"], ref_words[r["id"]])
                    diffs += unit_diffs
        errors = [(u["sub"] + u["del"] + u["ins"], u["n"]) for u in per_unit]
        lo, hi = bootstrap(errors)
        row.update(
            n_units=len(per_unit),
            n_ref_words=sum(u["n"] for u in per_unit),
            wer=sum(e for e, _ in errors) / sum(n for _, n in errors),
            wer_lo=lo,
            wer_hi=hi,
            substitutions=sum(u["sub"] for u in per_unit),
            deletions=sum(u["del"] for u in per_unit),
            insertions=sum(u["ins"] for u in per_unit),
            wall_s=p["wall_s"],
            rtf=p["wall_s"] / p["audio_s"],
            rtfx=p["audio_s"] / p["wall_s"],
            peak_gpu_mib=p["peak_mib"],
            nots_rtfx=p["audio_s"] / p["nots"]["wall_s"] if p["nots"] else None,
            nots_peak_gpu_mib=p["nots"]["peak_mib"] if p["nots"] else None,
            word_timestamps=timed_words > 0,
            timed_word_share=timed_words / all_words if all_words else 0.0,
        )
        if dataset == "tedlium":
            hits = sum(h for h, _ in term_pairs)
            total = sum(t for _, t in term_pairs)
            tlo, thi = bootstrap(term_pairs) if total else (None, None)
            row.update(
                term_occurrences=total,
                term_recall=hits / total if total else None,
                term_recall_lo=tlo,
                term_recall_hi=thi,
            )
            if diffs:
                row.update(
                    ts_matched_words=len(diffs),
                    ts_mean_abs_diff_s=float(np.mean(diffs)),
                    ts_median_abs_diff_s=float(np.median(diffs)),
                )
        row["per_unit"] = per_unit
        rows.append(row)
    return rows


def environment():
    info = {"python": sys.version}
    smi = subprocess.run(["nvidia-smi"], capture_output=True, text=True)
    info["nvidia_smi"] = smi.stdout
    freeze = subprocess.run([sys.executable, "-m", "pip", "list", "--format=freeze"], capture_output=True, text=True)
    keep = ("torch", "transformers", "faster-whisper", "ctranslate2", "nemo", "numpy", "jiwer", "whisper")
    info["packages"] = [line for line in freeze.stdout.splitlines() if line.lower().startswith(keep)]
    return info


def main():
    root = Path(SCORE_ONLY) if SCORE_ONLY else ROOT
    root.mkdir(parents=True, exist_ok=True)
    if SCORE_ONLY:
        manifest = json.loads((root / "manifest_refs.json").read_text(encoding="utf8"))
    else:
        manifest_path = prepare()
        manifest = json.loads(manifest_path.read_text(encoding="utf8"))
        (ROOT / "env.json").write_text(json.dumps(environment(), indent=1), encoding="utf8")
        for model in WORKERS:
            if (time.time() - STARTED) / 3600 > HOURS_BUDGET:
                print(f"time budget reached, skipping {model}", flush=True)
                continue
            python = nemo_python() if model == "parakeet" else sys.executable
            if python:
                run_worker(python, model, manifest_path)
        shutil.rmtree(DATA / "nemo_venv", ignore_errors=True)
    rows = score(manifest, root)
    (root / "results.json").write_text(json.dumps(rows), encoding="utf8")
    with (root / "rows.jsonl").open("w", encoding="utf8") as out:
        for row in rows:
            out.write(json.dumps({k: v for k, v in row.items() if k != "per_unit"}) + "\n")
    for row in rows:
        if row["error"]:
            print(f"{row['variant']} / {row['dataset']}: FAILED", flush=True)
        else:
            print(
                f"{row['variant']} / {row['dataset']}: WER {row['wer']:.4f} [{row['wer_lo']:.4f}, {row['wer_hi']:.4f}] "
                f"RTFx {row['rtfx']:.1f} peak {row['peak_gpu_mib']} MiB ts={row['word_timestamps']}",
                flush=True,
            )
    if not SCORE_ONLY:
        shutil.rmtree(DATA, ignore_errors=True)


main()
