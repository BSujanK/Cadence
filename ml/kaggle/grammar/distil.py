"""Kaggle GPU: distil "T5 grammar model + Cadence's single-edit filter" into a word-level tagger.

Teacher: vennify/t5-base-grammar-correction (the model Cadence ships as int8 ONNX), greedy decoding with the
runtime's "grammar: " prefix and length cap, followed by service.explain.grammar_edit, which accepts at most one
word swap from a closed set. Student: google/electra-small-discriminator token classifier over the same
closed set of edits. Inputs: synthetic spoken teacher sentences (Qwen2.5-7B), each also shown with one
injected error, so the student sees the teacher's behaviour on clean and faulty speech.
Input sentences: premises from MNLI's "telephone" genre (transcribed conversation) and "fiction" genre
(nyu-mll/multi_nli train), deduplicated, 4-45 words; split 85/15 by a hash of the sentence.
Split by concept: 85% train, 15% validation. Outputs in /kaggle/working/grammar/.
"""

import subprocess
import sys

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "onnxruntime", "onnx"], check=True)

import json  # noqa: E402
import random
import re
import time
from difflib import SequenceMatcher

import numpy as np
import torch
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoModelForTokenClassification,
    AutoTokenizer,
)

random.seed(11)
torch.manual_seed(11)
OUT = "/kaggle/working/grammar/"
import os  # noqa: E402

os.makedirs(OUT, exist_ok=True)
WORD = re.compile(r"[\w’'-]+")
__FUNC:../../service/explain.py:grammar_edit__

CLOSED = ["am", "is", "are", "was", "were", "has", "have", "do", "does", "a", "an",
          "this", "these", "that", "those"]
LABELS = ["KEEP"] + ["TO_" + w for w in CLOSED] + ["ADD_S", "ADD_ES", "DROP_S", "DROP_ES"]
GROUPS = [{"am", "is", "are"}, {"was", "were"}, {"has", "have"}, {"do", "does"}, {"a", "an"},
          {"this", "these"}, {"that", "those"}]


def edit_label(before, after):
    if after in CLOSED and any({before, after} <= g for g in GROUPS):
        return "TO_" + after
    for suffix in ("es", "s"):
        if after == before + suffix:
            return "ADD_" + suffix.upper()
        if before == after + suffix:
            return "DROP_" + suffix.upper()
    return None


def corrupt(text):
    words = list(WORD.finditer(text))
    options = []
    for m in words:
        w = m.group().lower()
        for g in GROUPS:
            if w in g:
                options += [(m, o) for o in g - {w}]
        if w.isalpha() and len(w) > 3 and w not in CLOSED:
            if w.endswith("s") and not w.endswith("ss"):
                options.append((m, w[:-1]))
            elif not w.endswith("s"):
                options.append((m, w + "s"))
    if not options:
        return None
    m, new = random.choice(options)
    if m.group()[0].isupper():
        new = new.capitalize()
    return text[: m.start()] + new + text[m.end():]


import hashlib  # noqa: E402
import io  # noqa: E402

import pandas as pd  # noqa: E402
import requests  # noqa: E402

DEV = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_num_threads(os.cpu_count() or 4)
mnli = pd.read_parquet(io.BytesIO(requests.get(
    "https://huggingface.co/datasets/nyu-mll/multi_nli/resolve/main/data/train-00000-of-00001.parquet",
    timeout=300).content))
pool = []
for genre, n in (("telephone", 9000), ("fiction", 4000)):
    texts = mnli[mnli.genre == genre].premise.drop_duplicates()
    texts = [t.strip() for t in texts if 4 <= len(t.split()) <= 45]
    random.shuffle(texts)
    pool += texts[:n]
rows = []
for text in pool:
    split = "valid" if int(hashlib.sha1(text.encode()).hexdigest(), 16) % 100 < 15 else "train"
    s = {"text": text}
    rows.append({"text": s["text"], "split": split, "kind": "natural"})
    bad = corrupt(s["text"])
    if bad:
        rows.append({"text": bad, "split": split, "kind": "corrupted"})
print("rows", len(rows), flush=True)

t0 = time.time()
ttok = AutoTokenizer.from_pretrained("vennify/t5-base-grammar-correction")
teacher = AutoModelForSeq2SeqLM.from_pretrained("vennify/t5-base-grammar-correction").to(DEV).eval()
if DEV == "cuda":
    teacher = teacher.half()
order = sorted(rows, key=lambda r: len(r["text"]))
for i in range(0, len(order), 64):
    group = order[i : i + 64]
    if i % 1280 == 0:
        print("teacher", i, len(order), round(time.time() - t0), flush=True)
    enc = ttok(["grammar: " + r["text"] for r in group], return_tensors="pt", padding=True).to(DEV)
    with torch.no_grad():
        out = teacher.generate(**enc, max_new_tokens=int(enc.input_ids.shape[1]) + 8, num_beams=1, do_sample=False)
    for r, o, n in zip(group, out, enc.attention_mask.sum(1).tolist()):
        r["proposed"] = ttok.decode(o, skip_special_tokens=True).strip()
        r["too_long"] = n > 90
del teacher
torch.cuda.empty_cache()
print("teacher", round(time.time() - t0), flush=True)


def word_labels(r):
    words = [m.group().lower() for m in WORD.finditer(r["text"])]
    labels = ["KEEP"] * len(words)
    r["teacher_edit"] = None
    if r["too_long"] or not 3 <= len(words) <= 55 or re.search(r"[={}<>]|https?://", r["text"]):
        return labels
    if grammar_edit(r["text"], r["proposed"]) is None:
        return labels
    new = [m.group().lower() for m in WORD.finditer(r["proposed"])]
    op = [e for e in SequenceMatcher(None, words, new, autojunk=False).get_opcodes() if e[0] != "equal"][0]
    lab = edit_label(words[op[1]], new[op[3]])
    if lab:
        labels[op[1]] = lab
        r["teacher_edit"] = [op[1], lab]
    return labels


for r in rows:
    r["labels"] = word_labels(r)
stats = {k: {"n": 0, "edited": 0} for k in ["natural", "corrupted"]}
for r in rows:
    stats[r["kind"]]["n"] += 1
    stats[r["kind"]]["edited"] += r["teacher_edit"] is not None
print("teacher edits", stats, flush=True)

NAME = "google/electra-small-discriminator"
tok = AutoTokenizer.from_pretrained(NAME)
L2I = {k: i for i, k in enumerate(LABELS)}


def encode(r):
    spans = [m.span() for m in WORD.finditer(r["text"])]
    enc = tok(r["text"], return_offsets_mapping=True, truncation=True, max_length=128)
    y = [-100] * len(enc["input_ids"])
    w = 0
    for t, (a, b) in enumerate(enc["offset_mapping"]):
        if a == b:
            continue
        while w < len(spans) and spans[w][1] <= a:
            w += 1
        if w < len(spans) and spans[w][0] <= a < spans[w][1] and spans[w][0] == a:
            y[t] = L2I[r["labels"][w]]
    return enc["input_ids"], y


data = {s: [encode(r) for r in rows if r["split"] == s] for s in ("train", "valid")}
model = AutoModelForTokenClassification.from_pretrained(
    NAME, num_labels=len(LABELS), id2label=dict(enumerate(LABELS)), label2id=L2I
).to(DEV)
opt = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.01)
EPOCHS, BATCH = (4, 64) if DEV == "cuda" else (3, 32)
steps = EPOCHS * (len(data["train"]) // BATCH + 1)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-4, total_steps=steps, pct_start=0.1)


def collate(batch):
    n = max(len(x) for x, _ in batch)
    ids = torch.tensor([x + [tok.pad_token_id] * (n - len(x)) for x, _ in batch])
    y = torch.tensor([v + [-100] * (n - len(v)) for _, v in batch])
    return ids.to(DEV), (ids != tok.pad_token_id).long().to(DEV), y.to(DEV)


for epoch in range(EPOCHS):
    model.train()
    random.shuffle(data["train"])
    for i in range(0, len(data["train"]), BATCH):
        ids, mask, y = collate(data["train"][i : i + BATCH])
        loss = model(input_ids=ids, attention_mask=mask, labels=y).loss
        loss.backward()
        opt.step()
        sched.step()
        opt.zero_grad()
    print("epoch", epoch, float(loss), flush=True)

model.eval()
valid_rows = [r for r in rows if r["split"] == "valid"]
probs = []
with torch.no_grad():
    for i in range(0, len(data["valid"]), BATCH):
        ids, mask, y = collate(data["valid"][i : i + BATCH])
        p = model(input_ids=ids, attention_mask=mask).logits.float().softmax(-1).cpu().numpy()
        for j in range(len(ids)):
            keep = (y[j] != -100).cpu().numpy()
            probs.append(p[j][keep])


def student_edit(p, thr):
    if not len(p):
        return None
    edit_p = 1 - p[:, 0]
    w = int(edit_p.argmax())
    if edit_p[w] < thr:
        return None
    return [w, LABELS[int(p[w, 1:].argmax()) + 1]]


report = {"labels": LABELS, "teacher": stats, "valid_rows": len(valid_rows), "thresholds": {}}
for thr in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]:
    agree = tp = fp = fn = 0
    for r, p in zip(valid_rows, probs):
        s = student_edit(p, thr) if len(p) == len(r["labels"]) else None
        t = r["teacher_edit"]
        agree += s == t
        tp += s is not None and s == t
        fp += s is not None and s != t
        fn += t is not None and s != t
    report["thresholds"][thr] = {
        "agreement": round(agree / len(valid_rows), 4),
        "precision_vs_teacher": round(tp / max(1, tp + fp), 4),
        "recall_vs_teacher": round(tp / max(1, tp + fn), 4),
        "tp": tp, "fp": fp, "fn": fn,
    }
print(json.dumps(report["thresholds"], indent=1), flush=True)
json.dump(report, open(OUT + "report.json", "w"), indent=1)
json.dump(
    [{k: r[k] for k in ("text", "split", "kind", "proposed", "teacher_edit")} for r in rows],
    open(OUT + "teacher_labels.json", "w"),
)

model.cpu().float()
tok.save_pretrained(OUT + "student")
model.save_pretrained(OUT + "student")
dummy = tok("This is a test sentence.", return_tensors="pt")
torch.onnx.export(
    model,
    (dummy["input_ids"], dummy["attention_mask"], dummy["token_type_ids"]),
    OUT + "tagger.onnx",
    input_names=["input_ids", "attention_mask", "token_type_ids"],
    output_names=["logits"],
    dynamic_axes={k: {0: "batch", 1: "seq"} for k in ["input_ids", "attention_mask", "token_type_ids", "logits"]},
    opset_version=17,
    dynamo=False,
)
from onnxruntime.quantization import QuantType, quantize_dynamic  # noqa: E402

quantize_dynamic(OUT + "tagger.onnx", OUT + "tagger_quantized.onnx", weight_type=QuantType.QInt8, per_channel=True, reduce_range=True)
os.remove(OUT + "tagger.onnx")
print("exported", os.path.getsize(OUT + "tagger_quantized.onnx"), flush=True)
