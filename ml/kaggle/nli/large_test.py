"""Kaggle (T4): the one look at ml/kaggle/nli/test300.json for replacing the shipped NLI model with DeBERTa-v3-large.

Compares large.py's ONNX fp16 export on the CUDA EP at thresholds 0.56 and 0.92 with the shipped xsmall int8 model
on the CPU EP at 0.92, both at batch 1. Nothing is chosen from this data: log the look in LEDGER.md before pushing.
The export is repeated here and must match the measured file byte for byte before any test pair is scored.
Outputs in /kaggle/working/nli-large/: report.json, predictions.json.
"""

import collections
import hashlib
import json
import os
import subprocess
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = "0"
os.environ["HF_HOME"] = "/tmp/hf"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

# The same pins as large.py, so the export is the same file.
subprocess.run([sys.executable, "-m", "pip", "uninstall", "-q", "-y", "onnxruntime", "onnxruntime-gpu"], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==5.27.1", "tokenizers==0.23.3",
                "onnxruntime-gpu==1.32.0", "onnx==1.24.0"], check=True)

import numpy as np
import onnxruntime as ort
import tokenizers
import torch
from huggingface_hub import hf_hub_download
from transformers import AutoModelForSequenceClassification

LARGE = "MoritzLaurer/DeBERTa-v3-large-mnli-fever-anli-ling-wanli"
REVISION = "b3546ea6b0346eb6f8d5d68b13c7dc6d0376b3d7"
FP16_SHA256 = "e158e5491b52e3ad9262c2db55a7e90c791cf369ef67a19ccded003c624b280e"
SHIPPED = "Xenova/nli-deberta-v3-xsmall"
SHIPPED_REVISION = "2a4f614a701367a02d51389039afc998faeda637"
LOCK = json.loads(r"""__INLINE:../../models.lock__""")
ORDER = ["contradiction", "entailment", "neutral"]
OUT = "/kaggle/working/nli-large/"
TMP = "/tmp/nli-large/"
os.makedirs(OUT, exist_ok=True)
os.makedirs(TMP, exist_ok=True)


def sha(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load_tokenizer(path):  # __FUNC:nli/large.py:load_tokenizer__
    ...


def cpu_session(path):  # __FUNC:nli/large.py:cpu_session__
    ...


def onnx_forward(session):  # __FUNC:nli/large.py:onnx_forward__
    ...


def encode(tok, rows):  # __FUNC:nli/large.py:encode__
    ...


def predictor(tok, labels, forward):  # __FUNC:nli/large.py:predictor__
    ...


def single(predict, rows):  # __FUNC:nli/large.py:single__
    ...


def counts(rows, prob, threshold):  # __FUNC:nli/large.py:counts__
    ...


def compare(rows, probs, systems, baseline):
    """Scores for each system and paired differences from baseline, resampling statements 1,000 times.

    systems maps a name to (key in probs, threshold). Accuracy is the top label and does not depend on the threshold.
    """
    groups = collections.defaultdict(list)
    for i, r in enumerate(rows):
        groups[r[1]].append(i)
    clusters = list(groups.values())
    picks = np.random.default_rng(5).integers(0, len(clusters), (1000, len(clusters)))
    samples = [np.concatenate([clusters[c] for c in pick]) for pick in picks]
    gold = np.array([ORDER.index(r[2]) for r in rows])
    positive = gold == 0
    result, drawn = {}, {}
    for name, (key, threshold) in systems.items():
        prob = probs[key]
        correct = prob.argmax(1) == gold
        flag = (prob.argmax(1) == 0) & (prob[:, 0] >= threshold)
        drawn[name] = {
            "accuracy": np.array([correct[s].mean() for s in samples]),
            "precision": np.array([(flag & positive)[s].sum() / max(flag[s].sum(), 1) for s in samples]),
            "recall": np.array([(flag & positive)[s].sum() / max(positive[s].sum(), 1) for s in samples]),
        }
        result[name] = {"threshold": threshold, "accuracy": round(float(correct.mean()), 4),
                        **counts(rows, prob, threshold),
                        **{f"{m}_ci95": interval(v) for m, v in drawn[name].items()}}
    result["paired_difference_from_" + baseline] = {
        name: {m: {"difference": round(result[name][m] - result[baseline][m], 4),
                   "ci95": interval(drawn[name][m] - drawn[baseline][m])}
               for m in ("accuracy", "recall")}
        for name in systems if name != baseline}
    return result


def interval(values):
    return [round(float(v), 4) for v in np.percentile(values, [2.5, 97.5])]


model = AutoModelForSequenceClassification.from_pretrained(LARGE, revision=REVISION, dtype=torch.float32).cuda().eval()
tok = load_tokenizer(hf_hub_download(LARGE, "tokenizer.json", revision=REVISION))
with open(hf_hub_download(LARGE, "config.json", revision=REVISION)) as f:
    labels = json.load(f)["id2label"]


class Logits(torch.nn.Module):
    def __init__(self, inner):
        super().__init__()
        self.inner = inner

    def forward(self, input_ids, attention_mask):
        return self.inner(input_ids=input_ids, attention_mask=attention_mask).logits


def export(path, device):
    x, mask = encode(tok, [("A cat sleeps.", "An animal rests."), ("The sun rises in the east.", "It sets.")])
    torch.onnx.export(
        Logits(model).eval(), (torch.from_numpy(x).to(device), torch.from_numpy(mask).to(device)), path,
        input_names=["input_ids", "attention_mask"], output_names=["logits"],
        dynamic_axes={"input_ids": {0: "batch", 1: "seq"}, "attention_mask": {0: "batch", 1: "seq"},
                      "logits": {0: "batch"}},
        opset_version=17, dynamo=False)


# The fp32 export first, as large.py did it.
model.cpu()
export(TMP + "fp32.onnx", "cpu")
model.half().cuda()
export(OUT + "model_fp16.onnx", "cuda")
model = None
torch.cuda.empty_cache()
exported = sha(OUT + "model_fp16.onnx")
assert exported == FP16_SHA256, f"export is not the measured fp16 file: {exported}"

ort.preload_dlls()
session = ort.InferenceSession(OUT + "model_fp16.onnx", providers=["CUDAExecutionProvider"])
assert session.get_providers()[0] == "CUDAExecutionProvider", session.get_providers()

files = {}
for name in ("config.json", "tokenizer.json", "onnx/model_quantized.onnx"):
    files[name] = hf_hub_download(SHIPPED, name, revision=SHIPPED_REVISION)
    assert sha(files[name]) == LOCK["nli/" + name.split("/")[-1]], name
stok = load_tokenizer(files["tokenizer.json"])
with open(files["config.json"]) as f:
    slabels = json.load(f)["id2label"]

TEST = [(p["note"], p["statement"], p["label"])
        for p in json.loads(r"""__INLINE:nli/test300.json__""")["pairs"]]
# language.compare skips pairs over 256 tokens, which this scoring does not imitate.
assert all(len(t.encode(r[0], r[1]).ids) <= 256 for t in (tok, stok) for r in TEST)

probs = {
    "large_fp16": single(predictor(tok, labels, onnx_forward(session)), TEST),
    "shipped": single(predictor(stok, slabels, onnx_forward(cpu_session(files["onnx/model_quantized.onnx"]))), TEST),
}
report = {
    "set": "nli/test300.json", "pairs": len(TEST), "statements": len({r[1] for r in TEST}),
    "contradictions": sum(r[2] == "contradiction" for r in TEST), "fp16_sha256": exported,
    "gpu": torch.cuda.get_device_name(0), "onnxruntime": ort.__version__, "tokenizers": tokenizers.__version__,
    **compare(TEST, probs, {"shipped@0.92": ("shipped", 0.92), "large_fp16@0.56": ("large_fp16", 0.56),
                            "large_fp16@0.92": ("large_fp16", 0.92)}, "shipped@0.92"),
}
with open(OUT + "report.json", "w") as f:
    json.dump(report, f, indent=1)
with open(OUT + "predictions.json", "w") as f:
    json.dump({"rows": TEST, "probabilities": {n: p.round(5).tolist() for n, p in probs.items()}}, f)
os.remove(OUT + "model_fp16.onnx")
print("done", json.dumps(report), flush=True)
