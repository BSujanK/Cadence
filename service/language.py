"""Private CPU inference. Never send lecture or class data to a model provider."""

import json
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


@lru_cache(1)
def grammar_model():
    return load(
        "grammar",
        ["encoder_model_quantized.onnx", "decoder_model_merged_quantized.onnx"],
    )


def grammatical(text):
    t, enc, dec = grammar_model()
    ids = np.array([t.encode("grammar: " + text).ids], np.int64)
    if ids.shape[1] > 90:
        return text
    mask = np.ones_like(ids)
    hidden = enc.run(None, {"input_ids": ids, "attention_mask": mask})[0]
    past = [i.name for i in dec.get_inputs() if i.name.startswith("past_key_values")]
    feed = {k: np.empty((1, 12, 0, 64), dtype=np.float32) for k in past}
    feed.update(encoder_hidden_states=hidden, encoder_attention_mask=mask)
    toks = []
    current = 0
    for _ in range(ids.shape[1] + 8):
        feed.update(
            input_ids=np.array([[current]], dtype=np.int64),
            use_cache_branch=np.array([bool(toks)], dtype=bool),
        )
        scores, *present = dec.run(None, feed)
        current = int(scores[0, -1].argmax())
        if current == 1:
            return t.decode(toks, skip_special_tokens=True).strip()
        for key, v in zip(past, present, strict=True):
            if not toks or ".decoder." in key:
                feed[key] = v
        toks.append(current)
    return text
