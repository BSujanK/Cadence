"""Score comment-tone models on a hand-labelled set (ml/kaggle/tone/validation150.json or test300.json) on this CPU.

Usage, from the checkout root:
  python -m ml.tone_eval <set.json> <out.json> [<cadence-tone-train output dir>]
Always scores the shipped model (service.text features and ml/sentiment.json's head). With a kernel output dir,
also scores its int8 ONNX candidates: finetuned/ (a 3-way classifier) and zeroshot/ (an NLI model asked one
hypothesis per tone, the wording the kernel chose on validation, read from its report.json).
Reported per model: 3-way macro-F1 and per-class F1 with 95% bootstrap intervals (2000 resamples of comments,
seed 0), and what the studio would show under the shipped rule (top tone only if its probability is at least
0.75, the comment has 3+ words and the tone is not Neutral): coverage and accuracy of the shown labels.
Latency is the median wall time per comment, one comment per call, 3 intra-op threads as in service/.
The test set is looked at once per decision; log each look in ml/kaggle/LEDGER.md first.
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from service import text

ORDER = ["negative", "positive", "neutral"]
SHOWN_AT = 0.75


def f1s(gold, pred):
    out = []
    for k in range(3):
        tp = np.sum((pred == k) & (gold == k))
        fp = np.sum((pred == k) & (gold != k))
        fn = np.sum((pred != k) & (gold == k))
        out.append(2 * tp / max(1, 2 * tp + fp + fn))
    return np.array(out)


def summary(comments, prob, ms):
    gold = np.array([ORDER.index(c["label"]) for c in comments])
    pred = prob.argmax(1)
    rng = np.random.default_rng(0)
    boot = np.array([f1s(gold[i], pred[i]) for i in (rng.integers(0, len(gold), len(gold)) for _ in range(2000))])
    point = f1s(gold, pred)

    def interval(values):
        return [round(float(np.percentile(values, 2.5)), 4), round(float(np.percentile(values, 97.5)), 4)]

    words = np.array([len(text.clean(c["text"]).split()) >= 3 for c in comments])
    shown = (prob.max(1) >= SHOWN_AT) & words & (pred != ORDER.index("neutral"))
    return {
        "macro_f1": round(float(point.mean()), 4),
        "macro_f1_ci95": interval(boot.mean(1)),
        "f1": {k: round(float(point[i]), 4) for i, k in enumerate(ORDER)},
        "f1_ci95": {k: interval(boot[:, i]) for i, k in enumerate(ORDER)},
        "accuracy": round(float((pred == gold).mean()), 4),
        "shown_coverage": round(float(shown.mean()), 4),
        "shown_accuracy": round(float((pred[shown] == gold[shown]).mean()), 4) if shown.any() else None,
        "shown_n": int(shown.sum()),
        "ms_per_comment_median": round(float(np.median(ms)), 1),
    }


def timed(fn, texts):
    rows, ms = [], []
    for t in texts:
        start = time.perf_counter()
        rows.append(fn(t))
        ms.append(1000 * (time.perf_counter() - start))
    return np.array(rows), ms


def shipped(t):
    h = text.head()
    raw = text.features([text.clean(t)]) @ np.asarray(h["weights"]).T + h["bias"]
    p = np.exp(raw[0] - raw[0].max())
    p /= p.sum()
    return [p[[x.lower() for x in h["labels"]].index(k)] for k in ORDER]


def session(folder):
    tok = Tokenizer.from_file(str(folder / "tokenizer.json"))
    tok.enable_truncation(max_length=128)
    tok.no_padding()
    o = ort.SessionOptions()
    o.intra_op_num_threads = 3
    m = ort.InferenceSession(str(folder / "model_quantized.onnx"), sess_options=o, providers=["CPUExecutionProvider"])
    labels = json.loads((folder / "config.json").read_text())["id2label"]
    return tok, m, [labels[str(i)].lower() for i in range(len(labels))]


def softmax(x):
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


def run(m, encs):
    n = max(len(e.ids) for e in encs)
    ids = np.array([e.ids + [0] * (n - len(e.ids)) for e in encs], np.int64)
    mask = np.array([[1] * len(e.ids) + [0] * (n - len(e.ids)) for e in encs], np.int64)
    return m.run(None, {"input_ids": ids, "attention_mask": mask})[0]


def finetuned(folder):
    tok, m, labels = session(folder)
    return lambda t: softmax(run(m, [tok.encode(t)])[0])[[labels.index(k) for k in ORDER]]


def zeroshot(folder, hypotheses):
    tok, m, labels = session(folder)
    entail = labels.index("entailment")

    def score(t):
        p = softmax(run(m, [tok.encode(t, hypotheses[k]) for k in ORDER]))[:, entail]
        return p / p.sum()

    return score


if __name__ == "__main__":
    comments = json.loads(Path(sys.argv[1]).read_text(encoding="utf8"))["comments"]
    texts = [c["text"] for c in comments]
    models = {"shipped": shipped}
    if len(sys.argv) > 3:
        out = Path(sys.argv[3])
        hypotheses = json.loads((out / "report.json").read_text())["zero_shot_hypotheses"]
        models["finetuned_int8"] = finetuned(out / "finetuned")
        models["zeroshot_int8"] = zeroshot(out / "zeroshot", hypotheses)
    report = {"set": sys.argv[1], "n": len(comments), "models": {}, "rows": []}
    probs = {}
    for name, fn in models.items():
        fn(texts[0])
        probs[name], ms = timed(fn, texts)
        report["models"][name] = summary(comments, probs[name], ms)
        print(name, json.dumps(report["models"][name]), flush=True)
    for i, c in enumerate(comments):
        report["rows"].append({"id": c["id"], "gold": c["label"],
                               **{k: [round(float(x), 4) for x in p[i]] for k, p in probs.items()}})
    Path(sys.argv[2]).write_text(json.dumps(report, indent=1))
