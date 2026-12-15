"""Inference shared with training. NumPy-only classifier weights, no pickle loader."""

import json
import re
from functools import lru_cache
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[1]


def clean(s):
    return " ".join(re.findall(r"[a-z0-9']+", s.lower()))


@lru_cache(maxsize=1)
def encoder():
    p = ROOT / "weights/text"
    t = Tokenizer.from_file(str(p / "tokenizer.json"))
    t.enable_truncation(max_length=160)
    t.enable_padding(pad_id=0, pad_token="[PAD]")
    o = ort.SessionOptions()
    o.intra_op_num_threads = 3
    return t, ort.InferenceSession(
        str(p / "encoder.onnx"), sess_options=o, providers=["CPUExecutionProvider"]
    )


def embed(texts):
    tokenizer, model = encoder()
    batches = []
    for i in range(0, len(texts), 1):
        tokens = tokenizer.encode_batch(texts[i : i + 1])
        inputs = {
            name: np.array([getattr(t, field) for t in tokens], np.int64)
            for name, field in [
                ("input_ids", "ids"),
                ("attention_mask", "attention_mask"),
                ("token_type_ids", "type_ids"),
            ]
        }
        states = model.run(None, inputs)[0]
        mask = inputs["attention_mask"][:, :, None]
        vectors = (states * mask).sum(axis=1) / mask.sum(axis=1)
        batches.append(
            vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-9)
        )
    return np.vstack(batches) if batches else np.empty((0, 384))


@lru_cache(maxsize=1)
def head():
    return json.loads((ROOT / "ml/sentiment.json").read_text())


def sentiment(texts):
    h = head()
    if not h["enabled"]:
        return ["Uncertain"] * len(texts)
    raw = features([clean(t) for t in texts]) @ np.asarray(h["weights"]).T + h["bias"]
    out = []
    for text, row in zip(texts, raw):
        score = np.exp(row - row.max())
        score /= score.sum()
        label = h["labels"][int(score.argmax())]
        allowed = score.max() >= h["threshold"] and len(clean(text).split()) >= 3
        out.append(label if allowed and label not in h["hidden"] else "Uncertain")
    return out


@lru_cache(maxsize=1)
def polarity():
    p = ROOT / "weights/polarity"
    t = Tokenizer.from_file(str(p / "tokenizer.json"))
    t.enable_truncation(max_length=128)
    o = ort.SessionOptions()
    o.intra_op_num_threads = 3
    return t, ort.InferenceSession(
        str(p / "encoder.onnx"), sess_options=o, providers=["CPUExecutionProvider"]
    )


def features(texts):
    t, m = polarity()
    more = []
    for s in texts:
        tokens = t.encode(s)
        logits = m.run(
            None,
            {
                "input_ids": np.array([tokens.ids], np.int64),
                "attention_mask": np.array([tokens.attention_mask], np.int64),
            },
        )[0][0]
        margin = float(logits[1] - logits[0]) / 8
        more.append(
            [margin, abs(margin), min(1, len(s.split()) / 24)]
            + [
                0.65 * bool(re.search(r"\b(" + p + r")\b", s))
                for p in [
                    "should|could|must|ought|please|request|suggest",
                    "not|never|no|cannot|hardly|lack|less|too",
                    "but|however|although|except",
                    "why|what|how|when|where",
                ]
            ]
        )
    return np.column_stack([embed(texts), more])
