"""Kaggle (T4): commercially clean comment-tone candidates for Cadence, scored on validation150.json only.

Candidates
  zero-shot: MoritzLaurer/deberta-v3-base-zeroshot-v2.0-c (MIT; its card: models with "-c" in the title "are guaranteed
    to be trained on only commercially-friendly data"). Each comment is the premise; one hypothesis per tone; the tone
    with the highest entailment probability wins. Hypothesis wordings are compared on validation.
  fine-tuned: microsoft/deberta-v3-base (MIT) with a 3-way head, trained on
    dyna  = DynaSent round 2 train (CC BY 4.0, github.com/cgpotts/dynasent, dynasent-v1.1.zip; gold_label
            positive/negative/neutral, "mixed" and no-majority rows dropped),
    synth = Gemma 4 12B synthetic lesson comments (ml/kaggle/data/tone_synth.json, written by tone/gen.py and filtered
            by tone/prepare.py against test and validation),
    both  = the two together. Two seeds per mix.
Validation picks the mix, the seed and the zero-shot wording. The test set is not in this kernel.
Exports the chosen fine-tuned model and the zero-shot model to ONNX (fp32, then per-channel int8 as the NLI kernels
do) with their tokenizer.json, checks int8 against fp32 on validation, and times fp16 GPU inference per comment.
Outputs in /kaggle/working/tone/.
"""

import subprocess
import sys

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "onnx", "onnxruntime"], check=True)

import hashlib
import io
import json
import os
import random
import time
import zipfile

import numpy as np
import requests
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

START = time.time()
SMOKE = False
OUT = "/kaggle/working/tone/"
os.makedirs(OUT, exist_ok=True)
DEV = "cuda"
ORDER = ["negative", "positive", "neutral"]
BASE = "microsoft/deberta-v3-base"
ZS = "MoritzLaurer/deberta-v3-base-zeroshot-v2.0-c"
SEEDS = [11] if SMOKE else [11, 12]
EPOCHS, BATCH, LR, MAXLEN = (1, 16, 2e-5, 128) if SMOKE else (3, 32, 2e-5, 128)
VALID = json.loads(r"""__INLINE:tone/validation150.json__""")["comments"]
SYNTH = json.loads(r"""__INLINE:data/tone_synth.json__""")
TEST_HASHES = set(json.loads(r"""__INLINE:data/tone_test_hashes.json__"""))
HYPOTHESES = {
    "plain": {"positive": "This comment is positive.", "negative": "This comment is negative.",
              "neutral": "This comment is neutral."},
    "lesson": {"positive": "The student is pleased with the lesson.",
               "negative": "The student is unhappy with the lesson or confused by it.",
               "neutral": "The student gives no opinion about the lesson."},
    "feeling": {"positive": "The writer feels good about the class.",
                "negative": "The writer complains about the class.",
                "neutral": "The writer is just asking or stating a fact."},
}


def norm(text):
    return " ".join("".join(ch if ch.isalnum() else " " for ch in text.lower()).split())


def digest(text):
    return hashlib.sha1(norm(text).encode()).hexdigest()


zipped = zipfile.ZipFile(io.BytesIO(requests.get(
    "https://github.com/cgpotts/dynasent/raw/main/dynasent-v1.1.zip", timeout=300).content))
name = next(n for n in zipped.namelist() if n.endswith("round02-dynabench-train.jsonl"))
dyna = [(r["sentence"], r["gold_label"]) for r in map(json.loads, zipped.read(name).decode().splitlines())
        if r.get("gold_label") in ORDER]
synth = [(t, y) for t, y in SYNTH]
held = {norm(c["text"]) for c in VALID}
dyna = [r for r in dyna if norm(r[0]) not in held and digest(r[0]) not in TEST_HASHES]
assert not {norm(t) for t, _ in synth + dyna} & held
assert not {digest(t) for t, _ in synth + dyna} & TEST_HASHES
if SMOKE:
    random.seed(0)
    dyna, synth = random.sample(dyna, 300), synth[:300]
MIXES = {"dyna": dyna, "synth": synth, "both": dyna + synth}
report = {"smoke": SMOKE, "dynasent_r2_train": len(dyna), "synthetic": len(synth),
          "label_counts": {k: {y: sum(r[1] == y for r in v) for y in ORDER} for k, v in MIXES.items()},
          "runs": [], "label_order": ORDER}
print(json.dumps(report), flush=True)
gold = np.array([ORDER.index(c["label"]) for c in VALID])


def macro_f1(pred, y=gold):
    f = []
    for k in range(3):
        tp, fp, fn = int(((pred == k) & (y == k)).sum()), int(((pred == k) & (y != k)).sum()), int(((pred != k) & (y == k)).sum())
        f.append(2 * tp / max(1, 2 * tp + fp + fn))
    return float(np.mean(f)), [round(x, 4) for x in f]


def save():
    with open(OUT + "report.json", "w") as fh:
        json.dump(report, fh, indent=1)


tok = AutoTokenizer.from_pretrained(BASE)


def batches(texts, bs):
    for i in range(0, len(texts), bs):
        yield tok(texts[i : i + bs], truncation=True, max_length=MAXLEN, padding=True, return_tensors="pt").to(DEV)


def predict(model, texts, bs=64):
    model.eval()
    out = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for enc in batches(texts, bs):
            out.append(model(**enc).logits.float().softmax(-1).cpu().numpy())
    return np.vstack(out)


def train(rows, seed):
    random.seed(seed)
    torch.manual_seed(seed)
    model = AutoModelForSequenceClassification.from_pretrained(
        BASE, num_labels=3, id2label=dict(enumerate(ORDER)), label2id={k: i for i, k in enumerate(ORDER)},
        dtype=torch.float32).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    steps = EPOCHS * ((len(rows) + BATCH - 1) // BATCH)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=LR, total_steps=steps, pct_start=0.1, anneal_strategy="linear")
    scaler = torch.amp.GradScaler("cuda")
    rows = list(rows)
    for epoch in range(EPOCHS):
        model.train()
        random.shuffle(rows)
        for i in range(0, len(rows), BATCH):
            part = rows[i : i + BATCH]
            enc = tok([t for t, _ in part], truncation=True, max_length=MAXLEN, padding=True, return_tensors="pt").to(DEV)
            y = torch.tensor([ORDER.index(l) for _, l in part], device=DEV)
            with torch.autocast("cuda", dtype=torch.float16):
                loss = torch.nn.functional.cross_entropy(model(**enc).logits.float(), y)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            sched.step()
        print("epoch", epoch, "loss", round(float(loss), 4), "elapsed", round(time.time() - START), flush=True)
    return model


texts = [c["text"] for c in VALID]
best = None
for mix, rows in MIXES.items():
    for seed in SEEDS:
        t0 = time.time()
        model = train(rows, seed)
        prob = predict(model, texts)
        f1, per = macro_f1(prob.argmax(1))
        run = {"mix": mix, "seed": seed, "rows": len(rows), "val_macro_f1": round(f1, 4), "val_f1_per_class": per,
               "train_seconds": round(time.time() - t0)}
        report["runs"].append(run)
        print(json.dumps(run), flush=True)
        save()
        if best is None or f1 > best[0]:
            best = (f1, run, model, prob)
        del model
        torch.cuda.empty_cache()
report["chosen"] = best[1]
model, ft_prob = best[2], best[3]

zs_tok = AutoTokenizer.from_pretrained(ZS)
zs = AutoModelForSequenceClassification.from_pretrained(ZS, dtype=torch.float32).to(DEV).eval()
ENTAIL = {k.lower(): v for k, v in zs.config.label2id.items()}["entailment"]
report["zero_shot_labels"] = zs.config.id2label


def zs_probs(texts, hyp, bs=48):
    pairs = [(t, hyp[label]) for t in texts for label in ORDER]
    out = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for i in range(0, len(pairs), bs):
            part = pairs[i : i + bs]
            enc = zs_tok([p for p, _ in part], [h for _, h in part], truncation=True, max_length=MAXLEN, padding=True,
                         return_tensors="pt").to(DEV)
            out.append(zs(**enc).logits.float().softmax(-1)[:, ENTAIL].cpu().numpy())
    score = np.concatenate(out).reshape(len(texts), 3)
    return score / score.sum(1, keepdims=True)


report["zero_shot"] = {}
zs_best = None
for key, hyp in HYPOTHESES.items():
    prob = zs_probs(texts, hyp)
    f1, per = macro_f1(prob.argmax(1))
    report["zero_shot"][key] = {"val_macro_f1": round(f1, 4), "val_f1_per_class": per}
    if zs_best is None or f1 > zs_best[0]:
        zs_best = (f1, key, prob)
report["zero_shot_chosen"] = zs_best[1]
report["zero_shot_hypotheses"] = HYPOTHESES[zs_best[1]]
print("zero-shot", json.dumps(report["zero_shot"]), flush=True)
save()


def sync():
    torch.cuda.synchronize()
    return time.perf_counter()


def gpu_latency(fn):
    result = {}
    for bs, calls in ((1, 100), (32, 10)):
        groups = [[texts[(i * bs + j) % len(texts)] for j in range(bs)] for i in range(calls + 3)]
        for g in groups[:3]:
            fn(g)
        ms = []
        for g in groups[3:]:
            t = sync()
            fn(g)
            ms.append((sync() - t) * 1000 / bs)
        result[f"batch{bs}_median_ms_per_comment"] = round(float(np.median(ms)), 2)
    return result


report["gpu_fp16_latency"] = {"fine_tuned": gpu_latency(lambda g: predict(model, g, bs=len(g))),
                              "zero_shot": gpu_latency(lambda g: zs_probs(g, HYPOTHESES[zs_best[1]], bs=3 * len(g)))}
print("latency", json.dumps(report["gpu_fp16_latency"]), flush=True)
save()

import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic


# DeBERTa loses accuracy under int8 (smoke: 87% agreement with fp16 GPU), so three dynamic-quantisation settings
# are compared with the fp32 export on validation and the closest one ships.
VARIANTS = {"per_channel_reduce_range": {"per_channel": True, "reduce_range": True},
            "per_channel": {"per_channel": True, "reduce_range": False},
            "matmul_only_per_channel": {"per_channel": True, "reduce_range": False, "op_types_to_quantize": ["MatMul"]}}


def onnx_logits(path, t, firsts, seconds=None):
    s = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    out = []
    for i, a in enumerate(firsts):
        enc = t(a, seconds[i], truncation=True, max_length=MAXLEN, return_tensors="np") if seconds else \
            t(a, truncation=True, max_length=MAXLEN, return_tensors="np")
        out.append(s.run(None, {"input_ids": enc["input_ids"].astype(np.int64),
                                "attention_mask": enc["attention_mask"].astype(np.int64)})[0][0])
    return np.array(out)


def export(m, t, folder, pair, predict_onnx):
    os.makedirs(folder, exist_ok=True)
    m = m.cpu().float().eval()
    t.save_pretrained(folder)
    m.config.save_pretrained(folder)
    dummy = t("This is a test.", "It is.", return_tensors="pt") if pair else t("This is a test.", return_tensors="pt")
    torch.onnx.export(m, (dummy["input_ids"], dummy["attention_mask"]), folder + "model.onnx",
                      input_names=["input_ids", "attention_mask"], output_names=["logits"],
                      dynamic_axes={k: {0: "batch", 1: "seq"} for k in ["input_ids", "attention_mask", "logits"]},
                      opset_version=17, dynamo=False)
    ref = predict_onnx(folder + "model.onnx")
    result = {"fp32": {"val_macro_f1": round(macro_f1(ref)[0], 4)}}
    best = None
    for name, kw in VARIANTS.items():
        path = folder + name + ".onnx"
        quantize_dynamic(folder + "model.onnx", path, weight_type=QuantType.QInt8, **kw)
        pred = predict_onnx(path)
        r = {"val_macro_f1": round(macro_f1(pred)[0], 4), "agreement_with_fp32": round(float((pred == ref).mean()), 4),
             "bytes": os.path.getsize(path)}
        result[name] = r
        print(folder, name, json.dumps(r), flush=True)
        if best is None or (r["agreement_with_fp32"], r["val_macro_f1"]) > best[0]:
            best = ((r["agreement_with_fp32"], r["val_macro_f1"]), name)
    os.replace(folder + best[1] + ".onnx", folder + "model_quantized.onnx")
    for name in VARIANTS:
        if os.path.exists(folder + name + ".onnx"):
            os.remove(folder + name + ".onnx")
    os.remove(folder + "model.onnx")
    result["chosen"] = best[1]
    return result


report["onnx_fine_tuned"] = export(model, tok, OUT + "finetuned/", False,
                                   lambda path: onnx_logits(path, tok, texts).argmax(1))
save()
hyp = HYPOTHESES[zs_best[1]]
firsts = [t for t in texts for _ in ORDER]
seconds = [hyp[label] for _ in texts for label in ORDER]
report["onnx_zero_shot"] = export(
    zs, zs_tok, OUT + "zeroshot/", True,
    lambda path: onnx_logits(path, zs_tok, firsts, seconds)[:, ENTAIL].reshape(len(texts), 3).argmax(1))
report["validation_rows"] = [{"id": c["id"], "gold": c["label"], "fine_tuned": ft_prob[i].round(4).tolist(),
                              "zero_shot": zs_best[2][i].round(4).tolist()} for i, c in enumerate(VALID)]
report["total_seconds"] = round(time.time() - START)
save()
print("done", json.dumps({k: v for k, v in report.items() if k not in ("validation_rows",)}), flush=True)
