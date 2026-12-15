"""Kaggle GPU: which teacher reads classroom definitions correctly? Run via ml/kaggle/push.py nli/probe.py."""

import json
import time
from pathlib import Path

import torch
from transformers import (
    AutoModelForCausalLM,
    AutoModelForSequenceClassification,
    AutoTokenizer,
)

DATA = json.loads(r"""__INLINE:nli/validation.json__""")["pairs"]
LABELS = ["contradiction", "entailment", "neutral"]
DEV = "cuda" if torch.cuda.is_available() else "cpu"
DTYPE = torch.float16 if DEV == "cuda" else torch.float32


def classifier(name):
    tok = AutoTokenizer.from_pretrained(name)
    m = AutoModelForSequenceClassification.from_pretrained(
        name, torch_dtype=DTYPE
    ).to(DEV).eval()
    names = {int(k): v.lower() for k, v in m.config.id2label.items()}
    rows = []
    with torch.no_grad():
        for p, h, _ in DATA:
            enc = tok(p, h, return_tensors="pt", truncation=True).to(DEV)
            prob = m(**enc).logits.float().softmax(-1)[0].tolist()
            by = {names[i]: prob[i] for i in range(len(prob))}
            rows.append({k: by.get(k, by.get("not_entailment", 0.0)) for k in LABELS})
    del m
    return rows


PROMPT = (
    "Reference definition: {p}\n"
    "Teacher's statement: {h}\n\n"
    "Compare the statement with the definition only. Answer 'contradiction' if the statement "
    "says something the definition rules out, 'entailment' if the definition implies the statement, "
    "and 'neither' if the statement is consistent with the definition but not implied by it, "
    "for example when it adds other facts or contrasts the term with something else. "
    "Answer with one word."
)


def llm(name):
    tok = AutoTokenizer.from_pretrained(name)
    m = AutoModelForCausalLM.from_pretrained(
        name, torch_dtype=torch.float16, device_map="auto"
    ).eval()
    words = ["contradiction", "entailment", "neither"]
    ids = [tok.encode(w, add_special_tokens=False)[0] for w in words]
    assert len(set(ids)) == 3, ids
    rows = []
    with torch.no_grad():
        for p, h, _ in DATA:
            text = tok.apply_chat_template(
                [{"role": "user", "content": PROMPT.format(p=p, h=h)}],
                tokenize=False,
                add_generation_prompt=True,
            )
            enc = tok(text, return_tensors="pt").to(m.device)
            logits = m(**enc).logits[0, -1, ids].float().softmax(-1).tolist()
            rows.append(dict(zip(LABELS, logits)))
    del m
    torch.cuda.empty_cache()
    return rows


def summary(rows):
    gold = [y for _, _, y in DATA]
    pred = [max(r, key=r.get) for r in rows]
    out = {"accuracy": sum(a == b for a, b in zip(gold, pred)) / len(gold)}
    for thr in (0.5, 0.8, 0.92):
        flag = [r["contradiction"] >= thr for r in rows]
        tp = sum(f and g == "contradiction" for f, g in zip(flag, gold))
        fp = sum(f and g != "contradiction" for f, g in zip(flag, gold))
        fn = sum((not f) and g == "contradiction" for f, g in zip(flag, gold))
        out[f"contra@{thr}"] = {"tp": tp, "fp": fp, "fn": fn}
    out["false_flags"] = [
        DATA[i][1]
        for i, r in enumerate(rows)
        if r["contradiction"] >= 0.92 and gold[i] != "contradiction"
    ]
    out["missed"] = [
        DATA[i][1]
        for i, r in enumerate(rows)
        if r["contradiction"] < 0.5 and gold[i] == "contradiction"
    ]
    return out


report = {}
for kind, name in [
    ("cls", "cross-encoder/nli-deberta-v3-xsmall"),
    ("cls", "cross-encoder/nli-deberta-v3-large"),
    ("cls", "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"),
    ("llm", "Qwen/Qwen2.5-7B-Instruct"),
]:
    if kind == "llm" and DEV == "cpu":
        continue
    t = time.time()
    try:
        rows = classifier(name) if kind == "cls" else llm(name)
        report[name] = summary(rows) | {"seconds": round(time.time() - t, 1)}
        report[name]["rows"] = rows
    except Exception as e:  # noqa: BLE001
        report[name] = {"error": repr(e)}
    print(name, json.dumps({k: v for k, v in report[name].items() if k != "rows"}), flush=True)
Path("/kaggle/working/probe.json").write_text(json.dumps(report, indent=1))
