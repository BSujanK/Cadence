"""Kaggle (T4): export DeBERTa-v3-large NLI for Cadence's note-versus-speech check and measure it.

Model: MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli (MIT). The published weights are fp16; "fp32" here
means those weights run in fp32. ONNX fp16 is traced on the GPU, ONNX int8 is dynamically quantized from an fp32
trace. PyTorch fp32 (CUDA), ONNX fp16 (CUDA EP) and ONNX int8 (CPU EP) are scored at batch 1 without padding, which
is how service/language.py calls a model. Baseline: the shipped xsmall int8 files that models.lock pins, on CPU.
Data: ml/kaggle/nli/validation150.json and the 2,000 WANLI test pairs that text/claim.py holds out. The final test
sets are not in this kernel.
Outputs in /kaggle/working/nli-large/: model_fp16.onnx, model_quantized.onnx, tokenizer.json, config.json,
report.json, predictions.json.
"""

import collections
import gc
import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import sys
import time

os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["HF_HOME"] = "/tmp/hf"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
START = time.time()
SMOKE = False

# The image's CPU onnxruntime and the GPU build install into the same package directory.
subprocess.run([sys.executable, "-m", "pip", "uninstall", "-q", "-y", "onnxruntime", "onnxruntime-gpu"], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==5.27.1", "tokenizers==0.23.3",
                "onnxruntime-gpu==1.32.0", "onnx==1.24.0"], check=True)

import numpy as np
import onnx
import onnxruntime as ort
import requests
import tokenizers
import torch
import transformers
from huggingface_hub import hf_hub_download
from onnxruntime.quantization import QuantType, quantize_dynamic
from transformers import AutoModelForSequenceClassification, AutoTokenizer

LARGE = "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"
REVISION = "b3546ea6b0346eb6f8d5d68b13c7dc6d0376b3d7"
# Same repository and revision as provision.py.
SHIPPED = "Xenova/nli-deberta-v3-xsmall"
SHIPPED_REVISION = "2a4f614a701367a02d51389039afc998faeda637"
SHIPPED_THRESHOLD = 0.92  # service/explain.py
LOCK = json.loads(r"""__INLINE:../../models.lock__""")
ORDER = ["contradiction", "entailment", "neutral"]
THRESHOLDS = (0.5, 0.7, 0.8, 0.9, 0.92, 0.95)
# max_dp is the largest allowed absolute difference of any class probability from PyTorch fp32.
TOLERANCE = {"onnx_fp32": {"max_dp": 1e-3, "argmax_agreement": 1.0},
             "onnx_fp16_cuda": {"max_dp": 0.02, "argmax_agreement": 0.99},
             "onnx_int8_cpu": {"argmax_agreement": 0.98}}
# Quantizing every MatMul breaks DeBERTa-v3-large, so the later schemes keep parts of it in fp32: MatMulConstBOnly
# skips the activation-by-activation attention products, and the pattern drops the feed-forward layers.
CONSTANT_B = {"per_channel": True, "reduce_range": True, "extra_options": {"MatMulConstBOnly": True}}
FFN_OUTPUT = r"layer\.\d+/output/dense/"
FFN = r"layer\.\d+/(intermediate|output)/dense/"
SCHEMES = {  # name: (quantize_dynamic options, pattern of node names left in fp32)
    "per_tensor": ({}, None),
    "per_channel_reduce_range": ({"per_channel": True, "reduce_range": True}, None),
    "weights_only": ({**CONSTANT_B, "op_types_to_quantize": ["MatMul", "Gather"]}, None),
    "weights_only_fp32_ffn_output": ({**CONSTANT_B, "op_types_to_quantize": ["MatMul", "Gather"]}, FFN_OUTPUT),
    "weights_only_fp32_ffn": ({**CONSTANT_B, "op_types_to_quantize": ["MatMul", "Gather"]}, FFN),
    "attention_only_fp32_embeddings": ({**CONSTANT_B, "op_types_to_quantize": ["MatMul"]}, FFN),
}
OUT = "/kaggle/working/nli-large/"
TMP = "/tmp/nli-large/"
os.makedirs(OUT, exist_ok=True)
os.makedirs(TMP, exist_ok=True)

VALID = [(p["note"], p["statement"], p["label"])
         for p in json.loads(r"""__INLINE:nli/validation150.json__""")["pairs"]]
W = "https://huggingface.co/datasets/alisawuffles/WANLI/resolve/main/test.jsonl"
response = requests.get(W, timeout=120)
response.raise_for_status()
wtest = [(r["premise"], r["hypothesis"], r["gold"]) for r in map(json.loads, filter(str.strip, response.text.splitlines()))]
# The same seed and shuffle as text/claim.py, so these are its held-out pairs.
random.seed(5)
random.shuffle(wtest)
wtest = wtest[: 20 if SMOKE else 2000]
if SMOKE:
    VALID = random.sample(VALID, 20)
assert all(r[2] in ORDER for r in VALID + wtest)
SETS = {"validation150": VALID, "wanli_heldout": wtest}


def cpu_info():
    with open("/proc/cpuinfo") as f:
        lines = f.read().splitlines()
    name = next(x.split(":", 1)[1].strip() for x in lines if x.startswith("model name"))
    flags = set(next(x.split(":", 1)[1] for x in lines if x.startswith("flags")).split())
    return {"name": name, "logical_cpus": os.cpu_count(), "vnni": sorted(flags & {"avx_vnni", "avx512_vnni"})}


report = {
    "model": LARGE, "revision": REVISION, "smoke": SMOKE, "label_order": ORDER,
    "versions": {"torch": torch.__version__, "transformers": transformers.__version__,
                 "onnxruntime": ort.__version__, "onnx": onnx.__version__, "tokenizers": tokenizers.__version__},
    "gpu": torch.cuda.get_device_name(0), "cpu": cpu_info(), "cpu_threads": 3,
    "data": {name: {"pairs": len(rows), "statements": len({r[1] for r in rows}),
                    "contradictions": sum(r[2] == "contradiction" for r in rows)} for name, rows in SETS.items()},
    "wanli_test_sha256": hashlib.sha256(response.content).hexdigest(),
    "tolerance": TOLERANCE, "backends": {},
}
print(json.dumps(report), flush=True)


def save():
    with open(OUT + "report.json", "w") as f:
        json.dump(report, f, indent=1)


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load_tokenizer(path):
    t = tokenizers.Tokenizer.from_file(path)
    t.no_truncation()
    return t


def cpu_session(path):
    o = ort.SessionOptions()
    o.intra_op_num_threads = 3
    o.log_severity_level = 3
    o.enable_cpu_mem_arena = False
    return ort.InferenceSession(path, sess_options=o, providers=["CPUExecutionProvider"])


def onnx_forward(session):
    return lambda x, mask: session.run(None, {"input_ids": x, "attention_mask": mask})[0]


def encode(tok, rows):
    ids = [tok.encode(r[0], r[1]).ids for r in rows]
    x = np.zeros((len(ids), max(map(len, ids))), np.int64)  # pad id is 0 in both models
    mask = np.zeros_like(x)
    for i, s in enumerate(ids):
        x[i, : len(s)] = s
        mask[i, : len(s)] = 1
    return x, mask


def predictor(tok, labels, forward):
    """rows -> probabilities in ORDER. labels is the model's id2label, read the way the app reads it."""
    cols = [next(int(i) for i, name in labels.items() if name.lower() == want) for want in ORDER]

    def predict(rows):
        z = forward(*encode(tok, rows)).astype(np.float64)
        p = np.exp(z - z.max(1, keepdims=True))
        return (p / p.sum(1, keepdims=True))[:, cols]

    return predict


def single(predict, rows):
    return np.vstack([predict([r]) for r in rows])


def counts(rows, prob, threshold):
    gold = np.array([r[2] == "contradiction" for r in rows])
    # explain.py flags only when contradiction is the top label and reaches the threshold.
    flag = (prob.argmax(1) == 0) & (prob[:, 0] >= threshold)
    tp, fp, fn = int((flag & gold).sum()), int((flag & ~gold).sum()), int((~flag & gold).sum())
    return {"tp": tp, "fp": fp, "fn": fn, "precision": round(tp / max(tp + fp, 1), 4),
            "recall": round(tp / max(tp + fn, 1), 4)}


def score(rows, prob):
    correct = prob.argmax(1) == np.array([ORDER.index(r[2]) for r in rows])
    # Bootstrap over statements, not pairs: one statement can appear in up to three pairs.
    groups = collections.defaultdict(list)
    for r, c in zip(rows, correct):
        groups[r[1]].append(c)
    hits = np.array([sum(g) for g in groups.values()])
    sizes = np.array([len(g) for g in groups.values()])
    pick = np.random.default_rng(5).integers(0, len(hits), (1000, len(hits)))
    low, high = np.percentile(hits[pick].sum(1) / sizes[pick].sum(1), [2.5, 97.5])
    return {"accuracy": round(float(correct.mean()), 4), "accuracy_ci95": [round(float(low), 4), round(float(high), 4)],
            **{f"@{t}": counts(rows, prob, t) for t in THRESHOLDS}}


def choose(rows, prob, floor):
    """Most true positives with precision >= floor; the highest threshold among equals."""
    best = None
    for t in (i / 100 for i in range(50, 100)):
        c = counts(rows, prob, t)
        if c["tp"] and c["precision"] >= floor and (best is None or c["tp"] >= best["tp"]):
            best = {"threshold": t, **c}
    return best


def latency(predict):
    """End to end ms per pair (tokenise, forward, softmax): batch 1 over validation pairs, batch 32 over WANLI."""
    result = {}
    for bs, calls, pool in ((1, 5 if SMOKE else 100, VALID), (32, 2 if SMOKE else 20, wtest)):
        batches = [[pool[(i * bs + j) % len(pool)] for j in range(bs)] for i in range(calls + 3)]
        for b in batches[:3]:
            predict(b)
        ms = []
        for b in batches[3:]:
            t = time.perf_counter()
            predict(b)
            ms.append((time.perf_counter() - t) * 1000 / bs)
        result[f"batch{bs}"] = {"median_ms_per_pair": round(float(np.median(ms)), 2),
                                "p95_ms_per_pair": round(float(np.percentile(ms, 95)), 2)}
    return result


def parity(prob, reference, limit):
    p = np.vstack([prob[n] for n in SETS])
    r = np.vstack([reference[n] for n in SETS])
    dp = np.abs(p - r)
    result = {"pairs": len(p), "max_dp": float(dp.max()), "mean_dp": float(dp.mean()),
              "argmax_agreement": float((p.argmax(1) == r.argmax(1)).mean())}
    result["passed"] = bool(result["argmax_agreement"] >= limit["argmax_agreement"]
                            and result["max_dp"] <= limit.get("max_dp", 1.0))
    return result


def measure(name, predict):
    prob = {n: single(predict, rows) for n, rows in SETS.items()}
    result = {n: score(rows, prob[n]) for n, rows in SETS.items()}
    result["batch32_vs_batch1_max_dp"] = float(np.abs(predict(VALID[:32]) - prob["validation150"][:32]).max())
    result["latency"] = latency(predict)
    report["backends"][name] = result
    predictions[name] = {n: p.round(5).tolist() for n, p in prob.items()}
    print(name, json.dumps(result), round(time.time() - START), "s", flush=True)
    return prob


def threshold(name, prob, floor):
    result = report["backends"][name]
    result["chosen"] = choose(VALID, prob["validation150"], floor)
    if result["chosen"]:
        result["wanli_at_chosen"] = counts(wtest, prob["wanli_heldout"], result["chosen"]["threshold"])
    save()


def gpu_mb():
    out = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits", "-i", "0"])
    return int(out)


predictions = {}

files = {}
for name in ("config.json", "tokenizer.json", "onnx/model_quantized.onnx"):
    files[name] = hf_hub_download(SHIPPED, name, revision=SHIPPED_REVISION)
    assert sha(files[name]) == LOCK["nli/" + name.split("/")[-1]], name
stok = load_tokenizer(files["tokenizer.json"])
with open(files["config.json"]) as f:
    slabels = json.load(f)["id2label"]
report["data"]["over_256_tokens_shipped"] = {n: sum(len(stok.encode(r[0], r[1]).ids) > 256 for r in rows)
                                             for n, rows in SETS.items()}
shipped = measure("shipped_xsmall_int8_cpu",
                  predictor(stok, slabels, onnx_forward(cpu_session(files["onnx/model_quantized.onnx"]))))
at_current = counts(VALID, shipped["validation150"], SHIPPED_THRESHOLD)
floor = at_current["precision"]
report["shipped_at_current_threshold"] = {"threshold": SHIPPED_THRESHOLD, **at_current}
save()

for name in ("tokenizer.json", "config.json"):
    shutil.copy(hf_hub_download(LARGE, name, revision=REVISION), OUT + name)
tok = load_tokenizer(OUT + "tokenizer.json")
with open(OUT + "config.json") as f:
    labels = json.load(f)["id2label"]
hf_tok = AutoTokenizer.from_pretrained(LARGE, revision=REVISION)
report["data"]["over_256_tokens_large"] = {n: sum(len(tok.encode(r[0], r[1]).ids) > 256 for r in rows)
                                           for n, rows in SETS.items()}
report["tokenizer_mismatches"] = sum(tok.encode(r[0], r[1]).ids != hf_tok(r[0], r[1])["input_ids"]
                                     for r in VALID + wtest)

torch.zeros(1, device="cuda")
base = gpu_mb()
model = AutoModelForSequenceClassification.from_pretrained(LARGE, revision=REVISION, dtype=torch.float32).cuda().eval()


def torch_forward(x, mask):
    with torch.no_grad():
        out = model(input_ids=torch.from_numpy(x).cuda(), attention_mask=torch.from_numpy(mask).cuda())
    return out.logits.float().cpu().numpy()


torch.cuda.reset_peak_memory_stats()
reference = measure("pytorch_fp32_cuda", predictor(tok, labels, torch_forward))
report["backends"]["pytorch_fp32_cuda"]["gpu_mb_reserved"] = gpu_mb() - base
report["backends"]["pytorch_fp32_cuda"]["gpu_mb_allocated_peak"] = round(torch.cuda.max_memory_allocated() / 2**20)
threshold("pytorch_fp32_cuda", reference, floor)


class Logits(torch.nn.Module):
    def __init__(self, inner):
        super().__init__()
        self.inner = inner

    def forward(self, input_ids, attention_mask):
        return self.inner(input_ids=input_ids, attention_mask=attention_mask).logits


def export(path, device):
    x, mask = encode(tok, VALID[:2])
    torch.onnx.export(
        Logits(model).eval(), (torch.from_numpy(x).to(device), torch.from_numpy(mask).to(device)), path,
        input_names=["input_ids", "attention_mask"], output_names=["logits"],
        dynamic_axes={"input_ids": {0: "batch", 1: "seq"}, "attention_mask": {0: "batch", 1: "seq"},
                      "logits": {0: "batch"}},
        opset_version=17, dynamo=False)


model.cpu()
export(TMP + "fp32.onnx", "cpu")
model.half().cuda()
export(OUT + "model_fp16.onnx", "cuda")
model = None
gc.collect()
torch.cuda.empty_cache()

fp32 = predictor(tok, labels, onnx_forward(cpu_session(TMP + "fp32.onnx")))
fp32_valid = single(fp32, VALID)
dp = np.abs(fp32_valid - reference["validation150"])
report["export_fp32_parity"] = {"pairs": len(VALID), "max_dp": float(dp.max()),
                                "argmax_agreement": float((fp32_valid.argmax(1) == reference["validation150"].argmax(1)).mean())}
print("fp32 export", report["export_fp32_parity"], flush=True)
assert dp.max() <= TOLERANCE["onnx_fp32"]["max_dp"], "fp32 ONNX export differs from PyTorch"
del fp32
gc.collect()

ort.preload_dlls()
base = gpu_mb()
session = ort.InferenceSession(OUT + "model_fp16.onnx", providers=["CUDAExecutionProvider"])
assert session.get_providers()[0] == "CUDAExecutionProvider", session.get_providers()
fp16 = measure("onnx_fp16_cuda", predictor(tok, labels, onnx_forward(session)))
report["backends"]["onnx_fp16_cuda"]["gpu_mb_reserved"] = gpu_mb() - base
report["backends"]["onnx_fp16_cuda"]["parity_vs_pytorch"] = parity(fp16, reference, TOLERANCE["onnx_fp16_cuda"])
threshold("onnx_fp16_cuda", fp16, floor)
del session

# The int8 scheme is picked by closeness to PyTorch on the validation pairs, never by gold labels.
report["int8_schemes"] = {}
nodes = [n.name for n in onnx.load(TMP + "fp32.onnx").graph.node if n.op_type == "MatMul"]
for name, (options, keep) in SCHEMES.items():
    path = TMP + name + ".onnx"
    excluded = [n for n in nodes if keep and re.search(keep, n)]
    assert bool(excluded) == bool(keep), (name, nodes[:20])
    quantize_dynamic(TMP + "fp32.onnx", path, weight_type=QuantType.QInt8, nodes_to_exclude=excluded, **options)
    prob = single(predictor(tok, labels, onnx_forward(cpu_session(path))), VALID)
    report["int8_schemes"][name] = {
        "argmax_agreement": float((prob.argmax(1) == reference["validation150"].argmax(1)).mean()),
        "mean_dp": float(np.abs(prob - reference["validation150"]).mean()),
        "matmuls_left_fp32": len(excluded), "bytes": os.path.getsize(path)}
    print(name, report["int8_schemes"][name], flush=True)
chosen = max(report["int8_schemes"], key=lambda n: (report["int8_schemes"][n]["argmax_agreement"],
                                                    -report["int8_schemes"][n]["mean_dp"]))
report["int8_scheme"] = chosen
shutil.move(TMP + chosen + ".onnx", OUT + "model_quantized.onnx")

int8 = measure("onnx_int8_cpu", predictor(tok, labels, onnx_forward(cpu_session(OUT + "model_quantized.onnx"))))
report["backends"]["onnx_int8_cpu"]["parity_vs_pytorch"] = parity(int8, reference, TOLERANCE["onnx_int8_cpu"])
threshold("onnx_int8_cpu", int8, floor)

report["files"] = {n: {"bytes": os.path.getsize(OUT + n), "sha256": sha(OUT + n)}
                   for n in ("model_quantized.onnx", "model_fp16.onnx", "tokenizer.json", "config.json")}
report["total_seconds"] = round(time.time() - START)
save()
with open(OUT + "predictions.json", "w") as f:
    json.dump({"rows": SETS, "probabilities": predictions}, f)
if SMOKE:
    os.remove(OUT + "model_quantized.onnx")
    os.remove(OUT + "model_fp16.onnx")
print("done", json.dumps(report), flush=True)
