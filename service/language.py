"""Private CPU inference. Never send lecture or class data to a model provider."""

import json
import re
from functools import lru_cache
from threading import Lock

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from .text import ROOT

inference = Lock()


def load(name, files):
    path = ROOT / "weights" / name
    t = Tokenizer.from_file(str(path / "tokenizer.json"))
    t.no_truncation()  # length limits are enforced by the callers
    o = ort.SessionOptions()
    o.intra_op_num_threads = 3
    o.log_severity_level = 3
    o.enable_cpu_mem_arena = False
    return (
        t,
        *(
            ort.InferenceSession(
                str(path / file), sess_options=o, providers=["CPUExecutionProvider"]
            )
            for file in files
        ),
    )


@lru_cache(1)
def entailment():
    t, m = load("nli", ["model_quantized.onnx"])
    labels = json.loads((ROOT / "weights/nli/config.json").read_text())["id2label"]
    return t, m, labels


def compare(reference, statement):
    t, m, labels = entailment()
    ids = np.array([t.encode(reference, statement).ids], np.int64)
    if ids.shape[1] > 256:
        return None
    logits = m.run(None, {"input_ids": ids, "attention_mask": np.ones_like(ids)})[0][0]
    prob = np.exp(logits - logits.max())
    prob /= prob.sum()
    i = int(prob.argmax())
    return labels[str(i)], float(prob[i])


# An ELECTRA word tagger trained on AMI meeting speech with injected errors (ml/kaggle/grammar/tagger.py).
# It proposes at most one closed-class word swap; explain.grammar_edit still decides whether to accept it.
# The this/these/that/those swaps are switched off: with an earlier tagger they made most of the suggestions
# on correct conversational sentences ("those dancing bears" -> "that"), and EDIT was chosen with them off.
EDIT = 0.8
OFF = {"TO_this", "TO_these", "TO_that", "TO_those"}
WORD = re.compile(r"[\w’'-]+")


@lru_cache(1)
def tagger():
    t, m = load("tagger", ["tagger_quantized.onnx"])
    names = json.loads((ROOT / "weights/tagger/config.json").read_text())["id2label"]
    labels = [names[str(i)] for i in range(len(names))]
    return t, m, labels, np.array([i > 0 and n not in OFF for i, n in enumerate(labels)])


def swap(word, label):
    w = word.lower()
    if label.startswith("TO_"):
        return label[3:]
    if label == "ADD_S":
        return w + "s"
    if label == "ADD_ES":
        return w + "es"
    if label == "DROP_ES" and w.endswith("es"):
        return w[:-2]
    if label == "DROP_S" and w.endswith("s"):
        return w[:-1]
    return None


def grammatical(text):
    t, m, labels, on = tagger()
    enc = t.encode(text)
    if len(enc.ids) > 128:
        return text
    ids = np.array([enc.ids], np.int64)
    logits = m.run(
        None,
        {
            "input_ids": ids,
            "attention_mask": np.ones_like(ids),
            "token_type_ids": np.zeros_like(ids),
        },
    )[0][0]
    prob = np.exp(logits - logits.max(axis=1, keepdims=True))
    prob /= prob.sum(axis=1, keepdims=True)
    first = {}
    for i, (a, b) in enumerate(enc.offsets):
        if b > a:
            first.setdefault(a, i)
    edit = np.where(on, prob, 0)
    best = None
    for w in WORD.finditer(text):
        i = first.get(w.start())
        if i is not None and edit[i].sum() >= EDIT and (best is None or edit[i].sum() > best[0]):
            best = (edit[i].sum(), w, labels[int(edit[i].argmax())])
    if best is None:
        return text
    new = swap(best[1].group(), best[2])
    return text if new is None else text[: best[1].start()] + new + text[best[1].end() :]
