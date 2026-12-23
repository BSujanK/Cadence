"""Kaggle (T4): QLoRA-tune Gemma 4 12B as a contradiction checker for Cadence's note-versus-speech check.

Model: google/gemma-4-12B-it (Apache 2.0, ungated, 11.96B parameters, "12B Unified"). 4-bit NF4 base, LoRA rank 16
on the attention and MLP projections of the language model, fp16 autocast (T4 has no bf16), gradient checkpointing.
The prompt asks for one label word; the score is the softmax over the first-token logits of
contradiction / entailment / neutral, so the output is a probability that a threshold can be applied to.
Training and the loss use the same three-way restriction, so no 262k-vocabulary logits are built.
Data: WANLI train (CC BY 4.0, alisawuffles/WANLI) + 20k MNLI train (nyu-mll/multi_nli). 2,000 WANLI test pairs
select the checkpoint. ml/kaggle/nli/validation.json is only reported, for threshold choice; the final test set
is not in this kernel and never was.
Baseline in the same kernel: MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli on the same pairs.
Latency is end to end (tokenise, forward, softmax) on the T4, batch 1 and batch 32.
Outputs in /kaggle/working/text/; the adapter is in claim-adapter/.
"""

import json
import math
import os
import random
import subprocess
import sys
import time

os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["HF_HOME"] = "/tmp/hf"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
START = time.time()
SMOKE = False
BATCH, ACCUM = (8, 1) if SMOKE else (8, 2)
STEPS = 200 if SMOKE else 1600
EVAL_N = 100 if SMOKE else 2000
EVAL_AT = [STEPS // 2, STEPS] if SMOKE else [round(STEPS * f / 6) for f in range(1, 7)]
TRAIN_LIMIT_S = 6.5 * 3600
LR, WARMUP = 1e-4, 0.03

subprocess.run(["df", "-h", "/tmp", "/kaggle/working"], check=False)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "transformers", "peft", "bitsandbytes", "accelerate"], check=True)

import io

import numpy as np
import pandas as pd
import requests
import torch
import transformers
from peft import LoraConfig, get_peft_model, set_peft_model_state_dict
from safetensors.torch import load_file
from transformers import (AutoModelForSequenceClassification, AutoTokenizer, BitsAndBytesConfig,
                          Gemma4UnifiedForConditionalGeneration)

print("torch", torch.__version__, "transformers", transformers.__version__, torch.cuda.get_device_name(0), flush=True)
random.seed(5)
np.random.seed(5)
torch.manual_seed(5)
OUT = "/kaggle/working/text/"
os.makedirs(OUT, exist_ok=True)
GEMMA = "google/gemma-4-12B-it"
DEBERTA = "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"
ORDER = ["contradiction", "entailment", "neutral"]
THRESHOLDS = (0.5, 0.7, 0.8, 0.9, 0.92, 0.95)
VALID = json.loads(r"""__INLINE:nli/validation.json__""")["pairs"]
PROMPT = (
    "Reference note: {p}\n"
    "Spoken statement: {h}\n\n"
    "Compared with the note, does the spoken statement contradict it, follow from it (entailment), "
    "or neither (neutral)? Reply with one lowercase word: contradiction, entailment or neutral."
)


def jsonl(url):
    r = requests.get(url, timeout=120)
    r.raise_for_status()
    return [json.loads(x) for x in r.text.splitlines() if x.strip()]


W = "https://huggingface.co/datasets/alisawuffles/WANLI/resolve/main/"
wanli = [(r["premise"], r["hypothesis"], r["gold"]) for r in jsonl(W + "train.jsonl")]
wtest = [(r["premise"], r["hypothesis"], r["gold"]) for r in jsonl(W + "test.jsonl")]
random.shuffle(wtest)
wtest = wtest[:EVAL_N]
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
assert all(y in ORDER for _, _, y in train + wtest + VALID)
held_pairs = {(p, h) for p, h, _ in wtest}
train = [r for r in train if (r[0], r[1]) not in held_pairs]
assert not {(p, h) for p, h, _ in train} & held_pairs
random.shuffle(train)
print("train", len(train), "held-out", len(wtest), "validation", len(VALID), "smoke", SMOKE, flush=True)

tok = AutoTokenizer.from_pretrained(GEMMA)
tok.padding_side = "left"
tok.truncation_side = "left"
LABEL_IDS = [tok(w, add_special_tokens=False)["input_ids"][0] for w in ORDER]
assert len(set(LABEL_IDS)) == 3, LABEL_IDS
print("label first tokens", dict(zip(ORDER, LABEL_IDS)), [tok.decode([i]) for i in LABEL_IDS], flush=True)
rendered = tok.apply_chat_template([{"role": "user", "content": "\x00"}], tokenize=False, add_generation_prompt=True)
PRE, POST = rendered.split("\x00")
print("template", repr(PRE), repr(POST), flush=True)
truncated = 0


def encode(rows):
    global truncated
    texts = [PRE + PROMPT.format(p=" ".join(p.split()[:100]), h=" ".join(h.split()[:50])) + POST for p, h, *_ in rows]
    enc = tok(texts, add_special_tokens=False, padding=True, truncation=True, max_length=256, return_tensors="pt")
    truncated += int((enc["attention_mask"].sum(1) >= 256).sum())
    return {k: v.cuda() for k, v in enc.items() if k in ("input_ids", "attention_mask")}


def gemma_logits(model, enc):
    with torch.autocast("cuda", dtype=torch.float16):
        out = model(**enc, use_cache=False, logits_to_keep=1)
    return out.logits[:, -1, LABEL_IDS].float()


def sync():
    torch.cuda.synchronize()
    return time.perf_counter()


def gemma_probs(model, rows, bs=16):
    model.eval()
    order = sorted(range(len(rows)), key=lambda i: len(rows[i][0]) + len(rows[i][1]))
    out = np.zeros((len(rows), 3), dtype=np.float32)
    with torch.no_grad():
        for i in range(0, len(order), bs):
            idx = order[i : i + bs]
            out[idx] = gemma_logits(model, encode([rows[j] for j in idx])).softmax(-1).cpu().numpy()
    return out


def wilson(k, n, z=1.96):
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [round(centre - half, 4), round(centre + half, 4)]


def score(rows, prob):
    gold = np.array([ORDER.index(r[2]) for r in rows])
    correct = int((prob.argmax(1) == gold).sum())
    res = {"n": len(rows), "contradictions": int((gold == 0).sum()), "accuracy": round(correct / len(rows), 4),
           "accuracy_ci95": wilson(correct, len(rows))}
    for thr in THRESHOLDS:
        flag = prob[:, 0] >= thr
        res[f"@{thr}"] = {"tp": int((flag & (gold == 0)).sum()), "fp": int((flag & (gold != 0)).sum()),
                          "fn": int((~flag & (gold == 0)).sum())}
    return res


def latency(fn, rows):
    """Median and p95 ms per pair for fn(list of pairs), batch 1 over validation pairs and batch 32 over held-out pairs."""
    result = {}
    for bs, calls in ((1, 100), (32, 20)):
        pool = VALID if bs == 1 else wtest
        batches = [[pool[(i * bs + j) % len(pool)] for j in range(bs)] for i in range(calls + 3)]
        for b in batches[:3]:
            fn(b)
        ms = []
        for b in batches[3:]:
            t = sync()
            fn(b)
            ms.append((sync() - t) * 1000 / bs)
        result[f"batch{bs}"] = {"median_ms_per_pair": round(float(np.median(ms)), 2),
                                "p95_ms_per_pair": round(float(np.percentile(ms, 95)), 2)}
    return result


report = {"model": GEMMA, "deberta": DEBERTA, "smoke": SMOKE, "steps": STEPS, "batch": BATCH, "accum": ACCUM, "lr": LR}


def save():
    with open(OUT + "report.json", "w") as f:
        json.dump(report, f, indent=1)


def evaluate(model, tag):
    held, valid = gemma_probs(model, wtest), gemma_probs(model, VALID)
    result = {"wanli_heldout": score(wtest, held), "validation": score(VALID, valid)}
    print(tag, json.dumps(result), flush=True)
    return result, valid


dtok = AutoTokenizer.from_pretrained(DEBERTA)
deb = AutoModelForSequenceClassification.from_pretrained(DEBERTA, dtype=torch.float16).cuda().eval()
deb_cols = [{k.lower(): v for k, v in deb.config.label2id.items()}[w] for w in ORDER]


def deberta_probs(rows, bs=32):
    out = []
    with torch.no_grad():
        for i in range(0, len(rows), bs):
            part = rows[i : i + bs]
            enc = dtok([r[0] for r in part], [r[1] for r in part], truncation=True, max_length=256,
                       padding=True, return_tensors="pt").to("cuda")
            out.append(deb(**enc).logits.float().softmax(-1)[:, deb_cols].cpu().numpy())
    return np.vstack(out)


deb_valid = deberta_probs(VALID)
report["deberta_large"] = {"wanli_heldout": score(wtest, deberta_probs(wtest)), "validation": score(VALID, deb_valid),
                           "latency": latency(deberta_probs, VALID)}
print("deberta", json.dumps(report["deberta_large"]), flush=True)
save()
del deb
torch.cuda.empty_cache()

model = Gemma4UnifiedForConditionalGeneration.from_pretrained(
    GEMMA,
    quantization_config=BitsAndBytesConfig(
        load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True),
    dtype=torch.float16,
    device_map={"": 0},
)
print("loaded", round(time.time() - START), "s; gpu GB", round(torch.cuda.memory_allocated() / 2**30, 2), flush=True)
base, base_valid = evaluate(model, "base zero-shot")
report["base_zero_shot"] = base
save()

model.config.use_cache = False
model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
model = get_peft_model(model, LoraConfig(
    r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
    target_modules=r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"))
model.print_trainable_parameters()
params = [p for p in model.parameters() if p.requires_grad]
assert all(p.dtype == torch.float32 for p in params)
opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
scaler = torch.amp.GradScaler("cuda")
assert STEPS * BATCH * ACCUM <= len(train)


def lr_at(step):
    if step < WARMUP * STEPS:
        return LR * (step + 1) / (WARMUP * STEPS)
    progress = (step - WARMUP * STEPS) / (STEPS - WARMUP * STEPS)
    return LR * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))


report["checkpoints"], report["nonfinite_losses"], report["step_log"] = [], 0, []
best, taken, t_train = -1.0, 0, time.time()
torch.cuda.reset_peak_memory_stats()
for step in range(1, STEPS + 1):
    model.train()
    for g in opt.param_groups:
        g["lr"] = lr_at(step - 1)
    t = sync()
    losses = []
    for _ in range(ACCUM):
        rows = train[taken : taken + BATCH]
        taken += BATCH
        y = torch.tensor([ORDER.index(r[2]) for r in rows], device="cuda")
        loss = torch.nn.functional.cross_entropy(gemma_logits(model, encode(rows)), y) / ACCUM
        if not torch.isfinite(loss):
            report["nonfinite_losses"] += 1
        scaler.scale(loss).backward()
        losses.append(float(loss.detach()) * ACCUM)
    scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_(params, 1.0)
    scaler.step(opt)
    scaler.update()
    opt.zero_grad(set_to_none=True)
    dt = sync() - t
    if step % 10 == 0 or step == 1:
        entry = {"step": step, "loss": round(float(np.mean(losses)), 4), "s_per_step": round(dt, 2),
                 "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2), "scale": scaler.get_scale(),
                 "elapsed_s": round(time.time() - t_train)}
        report["step_log"].append(entry)
        print(json.dumps(entry), flush=True)
    out_of_time = time.time() - START > TRAIN_LIMIT_S
    if step in EVAL_AT or out_of_time or step == STEPS:
        result, _ = evaluate(model, f"step {step}")
        point = {"step": step, "examples": taken, **result}
        report["checkpoints"].append(point)
        if result["wanli_heldout"]["accuracy"] > best:
            best = result["wanli_heldout"]["accuracy"]
            model.save_pretrained(OUT + "claim-adapter")
            report["best_step"] = step
        save()
    if out_of_time:
        report["stopped_early"] = True
        break

report["train_seconds"] = round(time.time() - t_train)
report["peak_train_gb"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
report["truncated_prompts"] = truncated
set_peft_model_state_dict(model, load_file(OUT + "claim-adapter/adapter_model.safetensors"))
final, final_valid = evaluate(model, f"best adapter (step {report['best_step']})")
report["adapter"] = final
model.eval()


def adapter_probs(rows):
    with torch.no_grad():
        return gemma_logits(model, encode(rows)).softmax(-1).cpu().numpy()


report["adapter"]["latency"] = latency(adapter_probs, VALID)
report["validation_rows"] = [
    {"premise": p, "hypothesis": h, "gold": g, "base": base_valid[i].round(4).tolist(),
     "adapter": final_valid[i].round(4).tolist(), "deberta": deb_valid[i].round(4).tolist()}
    for i, (p, h, g) in enumerate(VALID)]
report["label_order"] = ORDER
report["total_seconds"] = round(time.time() - START)
save()
print("done", json.dumps({k: v for k, v in report.items() if k not in ("validation_rows", "step_log", "checkpoints")}), flush=True)
