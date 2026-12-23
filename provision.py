"""Fetch immutable model snapshots with verified digests. No user media is transmitted."""

import hashlib
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

BASE = Path(__file__).resolve().parent
WHISPER = "https://huggingface.co/Systran/faster-whisper-small.en/resolve/d1d751a5f8271d482d14ca55d9e2deeebbae577f/"
MINI = "https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/resolve/1110a243fdf4706b3f48f1d95db1a4f5529b4d41/"
SOURCES = {
    "asr/" + n: WHISPER + n
    for n in ("model.bin", "config.json", "tokenizer.json", "vocabulary.txt")
}
SOURCES.update(
    {
        "text/tokenizer.json": MINI + "tokenizer.json",
        "text/encoder.onnx": MINI + "onnx/model_quint8_avx2.onnx",
        "gesture.task": "https://storage.googleapis.com/mediapipe-models/gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task",
    }
)
SST = "https://huggingface.co/Xenova/distilbert-base-uncased-finetuned-sst-2-english/resolve/0b6928efcb76139cae2c6881d49cda67fe119f42/"
SOURCES.update(
    {
        "polarity/encoder.onnx": SST + "onnx/model_quantized.onnx",
        "polarity/tokenizer.json": SST + "tokenizer.json",
    }
)


for family, snapshot, files in [
    (
        "turbo",
        "Zoont/faster-whisper-large-v3-turbo-int8-ct2/resolve/846f74797293e5f605d509a6ab5395a1f2f2874e",
        [
            "config.json",
            "model.bin",
            "preprocessor_config.json",
            "tokenizer.json",
            "vocabulary.json",
        ],
    ),
    (
        "nli",
        "Xenova/nli-deberta-v3-xsmall/resolve/2a4f614a701367a02d51389039afc998faeda637",
        ["config.json", "tokenizer.json", "onnx/model_quantized.onnx"],
    ),
]:
    for file in files:
        SOURCES[family + "/" + file.split("/")[-1]] = (
            "https://huggingface.co/" + snapshot + "/" + file
        )
# Trained for Cadence and published nowhere, so there is no address to fetch: the files are copied into
# weights/ by hand and must match models.lock like the downloaded ones.
for family, files in [
    ("tagger", ["config.json", "tokenizer.json", "tagger_quantized.onnx"]),
]:
    for file in files:
        SOURCES[family + "/" + file] = None


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def download(name, temp):
    with requests.get(SOURCES[name], stream=True, timeout=(15, 100)) as r:
        r.raise_for_status()
        with open(temp, "wb") as f:
            f.writelines(r.iter_content(262144))


def fetch(name):
    p = BASE / "weights" / name
    p.parent.mkdir(exist_ok=True, parents=True)
    if p.exists() and sha(p) == expected.get(name):
        return name, expected[name]
    if SOURCES[name] is None:
        raise ValueError(
            "Model missing or changed, and it has no download: copy it to weights/"
            + name
        )
    temp = p.with_suffix(".part")
    mismatched = False
    for i in range(3):
        try:
            download(name, temp)
        except requests.RequestException as e:
            print(
                name,
                type(e).__name__,
                getattr(e.response, "status_code", None),
                flush=True,
            )
            time.sleep(2**i)
            continue
        digest = sha(temp)
        if name in expected and digest != expected[name]:
            temp.unlink()
            if mismatched:
                raise ValueError("Model failed verification: " + name)
            mismatched = True
            print("Digest mismatch, retrying", name, flush=True)
            continue
        temp.replace(p)
        print("Verified", name, p.stat().st_size, flush=True)
        return name, digest
    raise RuntimeError("Download failed: " + name)


if __name__ == "__main__":
    lock = BASE / "models.lock"
    expected = json.loads(lock.read_text()) if lock.exists() else {}
    if set(expected) != set(SOURCES) and "--record" not in sys.argv:
        raise ValueError("Model manifest missing")
    with ThreadPoolExecutor(4) as pool:
        result = dict(pool.map(fetch, SOURCES))
    if "--record" in sys.argv:
        lock.write_text(json.dumps(result, indent=2))
    print(len(result), "weights verified")
