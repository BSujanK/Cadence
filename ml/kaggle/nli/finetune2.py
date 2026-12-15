"""Kaggle (GPU or CPU): fine-tune Cadence's NLI student on WANLI + an MNLI sample, export int8 ONNX.

Student: cross-encoder/nli-deberta-v3-xsmall, the model Cadence ships (same tokenizer, label order
contradiction/entailment/neutral, inputs input_ids + attention_mask), so the export is a drop-in.
Why: on Cadence's validation pairs the shipped model flags correct contrast/negation statements as
contradictions; MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli, trained with WANLI, does not.
Data: WANLI train (CC BY 4.0, alisawuffles/WANLI) + 20k MNLI train (nyu-mll/multi_nli) to limit forgetting.
Checkpoint selection: WANLI test accuracy (2,000 sampled pairs). ml/kaggle/nli/validation.json is only
reported here, for threshold choice; the final test set is not in this kernel.
Stage 2 (this file, when data/nli.json is inlined): add Qwen2.5-7B-labelled classroom pairs
(ml/kaggle/gen) and train on Qwen's soft labels with a KL loss (distillation), gold labels elsewhere.
Qwen judged the validation set best of all candidates (19/19 contradictions, 0 false flags at 0.92).
Concepts that appear in validation.json or test.json were removed by nli/prepare.py. In-domain pairs are
split by concept; 10% of concepts are held out to measure agreement with the teacher.
Outputs in /kaggle/working/nli/.
"""

import io
import json
import os
import random
import subprocess
import sys
import time

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "onnxruntime", "onnx"], check=True)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import requests  # noqa: E402
import torch  # noqa: E402
from transformers import AutoModelForSequenceClassification, AutoTokenizer  # noqa: E402

random.seed(5)
torch.manual_seed(5)
OUT = "/kaggle/working/nli/"
os.makedirs(OUT, exist_ok=True)
DEV = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_num_threads(os.cpu_count() or 4)
NAME = "cross-encoder/nli-deberta-v3-xsmall"
VALID = json.loads(r"""__INLINE:nli/validation.json__""")["pairs"]


def jsonl(url):
    r = requests.get(url, timeout=120)
    r.raise_for_status()
    return [json.loads(x) for x in r.text.splitlines() if x.strip()]


W = "https://huggingface.co/datasets/alisawuffles/WANLI/resolve/main/"
wanli = [(r["premise"], r["hypothesis"], r["gold"]) for r in jsonl(W + "train.jsonl")]
wtest = [(r["premise"], r["hypothesis"], r["gold"]) for r in jsonl(W + "test.jsonl")]
random.shuffle(wtest)
wtest = wtest[:2000]
mnli = pd.read_parquet(
    io.BytesIO(
        requests.get(
            "https://huggingface.co/datasets/nyu-mll/multi_nli/resolve/main/data/train-00000-of-00001.parquet",
            timeout=300,
        ).content
    )
)
mnli = mnli[mnli.label >= 0].sample(20000, random_state=5)
names = {0: "entailment", 1: "neutral", 2: "contradiction"}
train = wanli + [(p, h, names[y]) for p, h, y in zip(mnli.premise, mnli.hypothesis, mnli.label)]
DOMAIN = json.loads(r"""__INLINE:data/nli.json__""")
concepts = sorted({d["concept"] for d in DOMAIN})
random.shuffle(concepts)
held = set(concepts[: len(concepts) // 10])
ORDER = ["contradiction", "entailment", "neutral"]
domain_train, domain_dev = [], []
for d in DOMAIN:
    q = d.get("qwen")
    if not q or max(q.values()) < 0.6:
        continue
    row = (d["definition"], d["statement"], max(q, key=q.get), [q[k] for k in ORDER])
    (domain_dev if d["concept"] in held else domain_train).append(row)
train = [(p, h, y, None) for p, h, y in train] + domain_train * 3
random.shuffle(train)
print("train", len(train), "domain", len(domain_train), "domain dev", len(domain_dev), "device", DEV, flush=True)

tok = AutoTokenizer.from_pretrained(NAME)
model = AutoModelForSequenceClassification.from_pretrained(NAME).to(DEV)
L2I = {k.lower(): v for k, v in model.config.label2id.items()}
assert set(L2I) == {"contradiction", "entailment", "neutral"}, L2I


def batches(rows, size):
    for i in range(0, len(rows), size):
        part = rows[i : i + size]
        enc = tok([r[0] for r in part], [r[1] for r in part], truncation=True,
                  max_length=128, padding=True, return_tensors="pt")
        enc.pop("token_type_ids", None)
        hard = torch.tensor([L2I[r[2]] for r in part], device=DEV)
        soft = torch.zeros(len(part), 3, device=DEV)
        has = torch.zeros(len(part), dtype=torch.bool, device=DEV)
        for i, r in enumerate(part):
            if len(r) > 3 and r[3] is not None:
                for k, name in enumerate(ORDER):
                    soft[i, L2I[name]] = r[3][k]
                has[i] = True
        yield {k: v.to(DEV) for k, v in enc.items()}, (hard, soft, has)


def predict(rows):
    model.eval()
    out = []
    with torch.no_grad():
        for enc, _ in batches(rows, 64):
            out.append(model(**enc).logits.float().softmax(-1).cpu().numpy())
    model.train()
    return np.vstack(out)


def score(rows, prob):
    gold = np.array([L2I[r[2]] for r in rows])
    pred = prob.argmax(1)
    c = L2I["contradiction"]
    res = {"accuracy": round(float((gold == pred).mean()), 4)}
    for thr in (0.5, 0.7, 0.8, 0.9, 0.92):
        flag = prob[:, c] >= thr
        res[f"contra@{thr}"] = {
            "tp": int((flag & (gold == c)).sum()),
            "fp": int((flag & (gold != c)).sum()),
            "fn": int((~flag & (gold == c)).sum()),
        }
    return res


def evaluate():
    return {
        "wanli_test": score(wtest, predict(wtest)),
        "validation": score(VALID, predict(VALID)),
        "domain_dev_vs_qwen": score(domain_dev, predict(domain_dev)) if domain_dev else None,
    }


report = {"baseline": evaluate()}
print("baseline", json.dumps(report["baseline"]), flush=True)

BATCH = 32 if DEV == "cuda" else 16
EPOCHS = 2 if DEV == "cuda" else 1
steps = EPOCHS * (len(train) // BATCH + 1)
opt = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=0.01)
sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=2e-5, total_steps=steps, pct_start=0.06)
evals = sorted({int(steps * f) for f in (0.25, 0.5, 0.75, 1.0)})
best, step, t0 = -1.0, 0, time.time()
report["checkpoints"] = []
for epoch in range(EPOCHS):
    random.shuffle(train)
    for enc, y in batches(train, BATCH):
        hard, soft, has = y
        logits = model(**enc).logits
        loss = torch.nn.functional.cross_entropy(logits[~has], hard[~has]) if (~has).any() else 0
        if has.any():
            loss = loss + 2.0 * torch.nn.functional.kl_div(
                logits[has].log_softmax(-1), soft[has], reduction="batchmean")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        opt.zero_grad()
        step += 1
        if step % 200 == 0:
            print("step", step, "/", steps, round(float(loss), 4), round(time.time() - t0), flush=True)
        if step in evals:
            point = {"step": step, **evaluate()}
            report["checkpoints"].append(point)
            print("eval", json.dumps(point), flush=True)
            key = (point["domain_dev_vs_qwen"] or point["wanli_test"])["accuracy"]
            if key > best:
                best = key
                model.save_pretrained(OUT + "student")
                tok.save_pretrained(OUT + "student")
            json.dump(report, open(OUT + "report.json", "w"), indent=1)

model = AutoModelForSequenceClassification.from_pretrained(OUT + "student").eval().cpu().float()
DEV = "cpu"
dummy = tok("A premise.", "A hypothesis.", return_tensors="pt")
torch.onnx.export(
    model,
    (dummy["input_ids"], dummy["attention_mask"]),
    OUT + "model.onnx",
    input_names=["input_ids", "attention_mask"],
    output_names=["logits"],
    dynamic_axes={k: {0: "batch", 1: "seq"} for k in ["input_ids", "attention_mask", "logits"]},
    opset_version=17,
    dynamo=False,
)
from onnxruntime.quantization import QuantType, quantize_dynamic  # noqa: E402

quantize_dynamic(OUT + "model.onnx", OUT + "model_quantized.onnx", weight_type=QuantType.QInt8, per_channel=True, reduce_range=True)
import onnxruntime as ort  # noqa: E402

sess = ort.InferenceSession(OUT + "model_quantized.onnx", providers=["CPUExecutionProvider"])
onnx_prob = []
for p, h, _ in VALID:
    e = tok(p, h, return_tensors="np")
    z = sess.run(None, {"input_ids": e["input_ids"].astype(np.int64), "attention_mask": e["attention_mask"].astype(np.int64)})[0][0]
    z = np.exp(z - z.max())
    onnx_prob.append(z / z.sum())
onnx_prob = np.array(onnx_prob)
torch_prob = predict(VALID)
report["selected_dev_accuracy"] = best
report["onnx_int8_validation"] = score(VALID, onnx_prob)
report["onnx_vs_torch_argmax_agreement"] = float((onnx_prob.argmax(1) == torch_prob.argmax(1)).mean())
report["validation_rows"] = onnx_prob.round(4).tolist()
os.remove(OUT + "model.onnx")
json.dump(report, open(OUT + "report.json", "w"), indent=1)
print("done", json.dumps({k: v for k, v in report.items() if k not in ("checkpoints", "validation_rows")}), flush=True)
