"""CPU inference for note matching and comment tone. ONNX weights only, no pickle loader."""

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


# A deberta-v3-base classifier fine-tuned on DynaSent and synthetic lesson comments (ml/kaggle/tone/train.py).
SHOWN_AT = 0.75


@lru_cache(maxsize=1)
def classifier():
    p = ROOT / "weights/tone"
    t = Tokenizer.from_file(str(p / "tokenizer.json"))
    t.enable_truncation(max_length=128)
    o = ort.SessionOptions()
    o.intra_op_num_threads = 3
    o.enable_cpu_mem_arena = False
    names = json.loads((p / "config.json").read_text())["id2label"]
    return (
        t,
        ort.InferenceSession(
            str(p / "model_quantized.onnx"),
            sess_options=o,
            providers=["CPUExecutionProvider"],
        ),
        [names[str(i)].capitalize() for i in range(len(names))],
    )


def tone(text):
    """Probability of each tone for one comment."""
    t, m, labels = classifier()
    tokens = t.encode(text)
    logits = m.run(
        None,
        {
            "input_ids": np.array([tokens.ids], np.int64),
            "attention_mask": np.array([tokens.attention_mask], np.int64),
        },
    )[0][0]
    prob = np.exp(logits - logits.max())
    prob /= prob.sum()
    return dict(zip(labels, prob.tolist()))


def sentiment(texts):
    out = []
    for text in texts:
        scores = tone(text)
        label = max(scores, key=scores.get)
        shown = scores[label] >= SHOWN_AT and len(clean(text).split()) >= 3
        out.append(label if shown and label != "Neutral" else "Uncertain")
    return out
