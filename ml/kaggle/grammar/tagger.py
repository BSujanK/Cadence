"""Kaggle (T4): a grammar tagger for Cadence trained only on commercially usable data, with weights/tagger's interface.

Sentences: the AMI Meeting Corpus manual transcripts (CC BY 4.0), downloaded here from the AMI site and cut into
sentences by ml/kaggle/grammar/ami.py's functions. The series of test300.json and validation150.json are left out
(data/grammar_heldout.json), and no training sentence equals a held-out one.
Labels come from no model. Each sentence is used as written, every word KEEP (the corpus's own slips stay KEEP, a
known source of noise), and once more with one error from noise() below, built from lists written for this task:
  swap   a closed-class word changed inside its agreement group (is/are, was/were, a/an, ...), labelled TO_<original>;
  infl   an -s/-es change between two word forms that both occur at least 3 times in the training sentences,
         labelled ADD_S/ADD_ES/DROP_S/DROP_ES to restore the original;
  other  an error the label set cannot repair (a dropped or doubled word, two neighbours swapped, a preposition
         changed), every word KEEP, so the tagger learns to leave what it cannot fix.
Students: microsoft/deberta-v3-base (MIT) and google/electra-base-discriminator (Apache-2.0, the architecture of the
shipped tagger), token classifiers over the shipped 20 labels. Training encodes with the exact tokenizer.json that
ships, and labels the token that service/language.py reads (the first token starting at each word). DeBERTa-v3's
own pre-tokenizer puts the leading space inside each token's offsets, so that lookup would miss every word after the
first: its tokenizer.json is re-split on whitespace with the same Metaspace pieces, and the kernel asserts the ids
are unchanged. Validation150 picks the epoch; export is ONNX with input_ids, attention_mask and token_type_ids
(DeBERTa ignores the last, so a zero-weighted use keeps it in the graph) and per-channel int8.
Outputs in /kaggle/working/grammar/<student>/: tagger_quantized.onnx, tokenizer.json, config.json, report.json.
"""

import subprocess
import sys

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "onnx", "onnxruntime"], check=True)

import hashlib
import io
import json
import os
import random
import re
import time
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter

import numpy as np
import requests
import torch
from tokenizers import Tokenizer, pre_tokenizers
from transformers import AutoModelForTokenClassification, AutoTokenizer

START = time.time()
SMOKE = False
OUT = "/kaggle/working/grammar/"
DEV = "cuda"
AMI = "https://groups.inf.ed.ac.uk/ami/AMICorpusAnnotations/ami_public_manual_1.6.2.zip"
AMI_SHA256 = "b56e5babb2496b8795deeeda7e71178d7fbc9963f94276cf2a3f4b56ebbc9f9d"
HELD = json.loads(r"""__INLINE:data/grammar_heldout.json__""")
VALID = json.loads(r"""__INLINE:grammar/validation150.json__""")["items"]
STUDENTS = [("microsoft/deberta-v3-base", "deberta", 3e-5), ("google/electra-base-discriminator", "electra", 1e-4)]
EPOCHS, BATCH = (1, 32) if SMOKE else (3, 32)
WORD = re.compile(r"[\w’'-]+")
CLOSED = ["am", "is", "are", "was", "were", "has", "have", "do", "does", "a", "an",
          "this", "these", "that", "those"]
LABELS = ["KEEP"] + ["TO_" + w for w in CLOSED] + ["ADD_S", "ADD_ES", "DROP_S", "DROP_ES"]
L2I = {k: i for i, k in enumerate(LABELS)}
OFF = {"TO_this", "TO_these", "TO_that", "TO_those"}
ON = np.array([i > 0 and n not in OFF for i, n in enumerate(LABELS)])
# Dynamic int8 settings compared against the fp32 export on validation; the closest one ships.
VARIANTS = {"per_channel_reduce_range": {"per_channel": True, "reduce_range": True},
            "per_channel": {"per_channel": True, "reduce_range": False},
            "matmul_only_per_channel": {"per_channel": True, "reduce_range": False, "op_types_to_quantize": ["MatMul"]}}
GROUPS = [{"am", "is", "are"}, {"was", "were"}, {"has", "have"}, {"do", "does"}, {"a", "an"},
          {"this", "these"}, {"that", "those"}]
PREPOSITIONS = ["in", "on", "at", "to", "for", "of", "with", "from", "about", "by", "into", "over"]
# Pairs that differ by -s but are not one word's two forms.
NOT_INFLECTION = {"it", "its", "hi", "his", "her", "hers", "our", "ours", "your", "yours", "their", "theirs",
                  "new", "news", "on", "ons", "u", "us", "ye", "yes", "thu", "thus", "les", "less", "the", "thes"}
# ami.py's constants; the check that every validation sentence comes out of the parser again guards the copy.
FILLERS = {"um", "uh", "mm", "hmm", "mm-hmm", "uh-huh", "er", "erm", "ah", "eh", "uh-uh", "mm-mm", "huh"}
PAUSE_S = 2.0


def _flush(words, out):  # __FUNC:grammar/ami.py:_flush__
    raise NotImplementedError

def speaker_sentences(xml_bytes):  # __FUNC:grammar/ami.py:speaker_sentences__
    raise NotImplementedError

def sentences(zip_path):  # __FUNC:grammar/ami.py:sentences__
    raise NotImplementedError

def swap(word, label):  # __FUNC:../../service/language.py:swap__
    raise NotImplementedError


def norm(text):
    return " ".join("".join(ch if ch.isalnum() else " " for ch in text.lower()).split())


def save(path, obj):
    with open(path, "w") as fh:
        json.dump(obj, fh, indent=1)


os.makedirs(OUT, exist_ok=True)
blob = requests.get(AMI, timeout=900).content
assert hashlib.sha256(blob).hexdigest() == AMI_SHA256
rows = list(sentences(io.BytesIO(blob)))
del blob
extracted = {r["text"] for r in rows}
assert all(x["text"] in extracted for x in VALID), "parser differs from ami.py"
held_series = set(HELD["series"])
# A sentence said anywhere in a held-out series ("I don't know.") is left out even where a training series says it.
held_text = {norm(r["text"]) for r in rows if r["meeting"][:6] in held_series}
held_text |= {norm(x["corrupted"]) for x in VALID if x["corrupted"]}
test_hashes = set(HELD["test_hashes"])
pool = sorted({r["text"] for r in rows if 4 <= len(WORD.findall(r["text"])) <= 45})
pool = [t for t in pool if norm(t) not in held_text and hashlib.sha1(norm(t).encode()).hexdigest() not in test_hashes]
assert not {norm(x["text"]) for x in VALID} & {norm(t) for t in pool}
random.Random(0).shuffle(pool)
if SMOKE:
    pool = pool[:1500]

counts = Counter(w.lower() for t in pool for w in WORD.findall(t))
INFL = {}
for w, n in counts.items():
    if n < 3 or not w.isalpha() or len(w) < 2 or w in CLOSED or w in NOT_INFLECTION:
        continue
    for suffix in ("s", "es"):
        other = w + suffix
        if suffix == "s" and w.endswith("s") or suffix == "es" and not re.search(r"(s|x|z|ch|sh|o)$", w):
            continue
        if counts[other] >= 3 and other not in CLOSED and other not in NOT_INFLECTION:
            INFL.setdefault(w, []).append((other, "DROP_" + suffix.upper()))
            INFL.setdefault(other, []).append((w, "ADD_" + suffix.upper()))


def other_error(text, ms, rng):
    kinds = ["drop", "double", "neighbours"] + ["preposition"] * any(m.group().lower() in PREPOSITIONS for m in ms)
    kind = rng.choice(kinds)
    if kind == "preposition":
        m = rng.choice([m for m in ms if m.group().lower() in PREPOSITIONS])
        return text[: m.start()] + rng.choice([p for p in PREPOSITIONS if p != m.group().lower()]) + text[m.end():]
    n = rng.randrange(1, len(ms) - 1)
    m, nxt = ms[n], ms[n + 1]
    if kind == "drop":
        return text[: m.start()] + text[nxt.start():]
    if kind == "double":
        return text[: m.end()] + " " + m.group() + text[m.end():]
    if text[m.end() : nxt.start()] != " ":
        return None
    return text[: m.start()] + nxt.group() + " " + m.group() + text[nxt.end():]


def noise(text, rng):
    """One error in text: (corrupted text, per-word labels, kind), or None."""
    ms = list(WORD.finditer(text))
    swaps = [(n, o, "TO_" + m.group().lower()) for n, m in enumerate(ms) for g in GROUPS if m.group().lower() in g
             for o in sorted(g - {m.group().lower()})]
    infl = [(n, new, label) for n, m in enumerate(ms) for new, label in INFL.get(m.group().lower(), ())]
    kind = rng.choices(["swap", "infl", "other"], [0.55, 0.3, 0.15])[0]
    if kind == "swap" and not swaps or kind == "infl" and not infl:
        kind = "swap" if swaps else "infl" if infl else "other"
    if kind == "other":
        bad = other_error(text, ms, rng)
        return None if bad is None else (bad, ["KEEP"] * len(WORD.findall(bad)), kind)
    # Choosing the label first stops frequent words (that, the plural -s) from crowding out rare edits.
    pick = swaps if kind == "swap" else infl
    label = rng.choice(sorted({c[2] for c in pick}))
    n, new, label = rng.choice([c for c in pick if c[2] == label])
    m = ms[n]
    if m.group()[0].isupper():
        new = new[0].upper() + new[1:]
    bad = text[: m.start()] + new + text[m.end():]
    labels = ["KEEP"] * len(ms)
    labels[n] = label
    assert len(WORD.findall(bad)) == len(ms)
    return bad, labels, kind


rng = random.Random(7)
data = []
for text in pool:
    data.append((text, ["KEEP"] * len(WORD.findall(text)), "natural"))
    made = noise(text, rng)
    if made:
        data.append(made)
report = {"smoke": SMOKE, "ami_sentences": len(rows), "train_sentences": len(pool), "train_rows": len(data),
          "kinds": dict(Counter(k for _, _, k in data)), "inflection_forms": len(INFL),
          "labels": dict(Counter(l for _, ls, _ in data for l in ls if l != "KEEP")), "students": {}}
print(json.dumps(report), flush=True)
save(OUT + "report.json", report)
items = []
for x in VALID:
    if x["label"] == "error":
        items.append(("real_error", x["text"], x["fix"]))
    else:
        items.append(("natural", x["text"], x["text"]))
        if x["corrupted"]:
            items.append(("corrupted", x["corrupted"], x["text"]))


def shipping_tokenizer(hf, short):
    tk = Tokenizer.from_str(hf.backend_tokenizer.to_str())
    tk.no_truncation()
    tk.no_padding()
    if short == "deberta":
        tk.pre_tokenizer = pre_tokenizers.Sequence([
            pre_tokenizers.WhitespaceSplit(),
            pre_tokenizers.Metaspace(replacement="▁", prepend_scheme="always", split=True)])
    sample = pool + [t for t, _, _ in data[:20000]] + [t for _, t, _ in items]
    differ = [t for t in sample if tk.encode(t).ids != hf(t)["input_ids"]]
    assert not differ, (len(differ), differ[:3])
    return tk


def encode(tk, text, labels=None):
    enc = tk.encode(text)
    first = {}
    for i, (a, b) in enumerate(enc.offsets):
        if b > a:
            first.setdefault(a, i)
    if labels is None:
        return enc.ids, first
    y = [-100] * len(enc.ids)
    for n, m in enumerate(WORD.finditer(text)):
        i = first.get(m.start())
        if i is not None:
            y[i] = L2I[labels[n]]
    return enc.ids, y


def padded(seqs, pad):
    n = max(len(s) for s in seqs)
    ids = torch.tensor([s + [pad] * (n - len(s)) for s in seqs])
    return ids, (torch.arange(n)[None, :] < torch.tensor([len(s) for s in seqs])[:, None]).long()


def word_edits(prob, first, text):
    out = []
    for m in WORD.finditer(text):
        i = first.get(m.start())
        if i is not None:
            e = np.where(ON, prob[i], 0)
            out.append((float(e.sum()), m, LABELS[int(e.argmax())]))
    return out


def apply(text, edits, thr):
    best = None
    for c in edits:
        if c[0] >= thr and (best is None or c[0] > best[0]):
            best = c
    if best is None:
        return text
    new = swap(best[1].group(), best[2])
    return text if new is None else text[: best[1].start()] + new + text[best[1].end() :]


def score(all_edits):
    out = {}
    for thr in (0.5, 0.6, 0.7, 0.8, 0.9):
        s = {"flagged_natural": 0, "fixed": 0, "wrong": 0, "corrupted_fixed": 0, "real_fixed": 0}
        for (kind, text, target), edits in zip(items, all_edits):
            got = apply(text, edits, thr)
            if kind == "natural":
                s["flagged_natural"] += got != text
            else:
                ok = got.lower() == target.lower()
                s["fixed"] += ok
                s["wrong"] += got != text and not ok
                s["corrupted_fixed" if kind == "corrupted" else "real_fixed"] += ok
        s["net"] = s["fixed"] - s["flagged_natural"] - s["wrong"]
        out[thr] = s
    return out


def torch_edits(model, tk, pad):
    model.eval()
    out = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16):
        for i in range(0, len(items), 64):
            part = items[i : i + 64]
            encs = [encode(tk, text) for _, text, _ in part]
            ids, mask = padded([e[0] for e in encs], pad)
            prob = model(input_ids=ids.to(DEV), attention_mask=mask.to(DEV)).logits.float().softmax(-1).cpu().numpy()
            out += [word_edits(prob[j], encs[j][1], part[j][1]) for j in range(len(part))]
    return out


class Exported(torch.nn.Module):
    def __init__(self, model, short):
        super().__init__()
        self.model, self.short = model, short

    def forward(self, input_ids, attention_mask, token_type_ids):
        if self.short == "electra":
            return self.model(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids).logits
        logits = self.model(input_ids=input_ids, attention_mask=attention_mask).logits
        return logits + 0 * token_type_ids.unsqueeze(-1).to(logits.dtype)


def onnx_edits(path, tk):
    import onnxruntime as ort

    s = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    assert [i.name for i in s.get_inputs()] == ["input_ids", "attention_mask", "token_type_ids"]
    out = []
    for _, text, _ in items:
        ids, first = encode(tk, text)
        x = np.array([ids], np.int64)
        logits = s.run(None, {"input_ids": x, "attention_mask": np.ones_like(x), "token_type_ids": np.zeros_like(x)})[0][0]
        p = np.exp(logits - logits.max(1, keepdims=True))
        out.append(word_edits(p / p.sum(1, keepdims=True), first, text))
    return out


for name, short, lr in STUDENTS:
    D = OUT + short + "/"
    os.makedirs(D, exist_ok=True)
    hf = AutoTokenizer.from_pretrained(name)
    tk = shipping_tokenizer(hf, short)
    pad = hf.pad_token_id
    encoded = [encode(tk, t, ls) for t, ls, _ in data]
    encoded = [e for e in encoded if len(e[0]) <= 128]
    torch.manual_seed(11)
    model = AutoModelForTokenClassification.from_pretrained(
        name, num_labels=len(LABELS), id2label=dict(enumerate(LABELS)), label2id=L2I, dtype=torch.float32).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps = EPOCHS * ((len(encoded) + BATCH - 1) // BATCH)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1, anneal_strategy="linear")
    scaler = torch.amp.GradScaler("cuda")
    order = random.Random(11)
    rep = {"base": name, "lr": lr, "train_rows": len(encoded), "epochs": {}}
    best = None
    for epoch in range(EPOCHS):
        model.train()
        order.shuffle(encoded)
        for i in range(0, len(encoded), BATCH):
            part = encoded[i : i + BATCH]
            ids, mask = padded([x for x, _ in part], pad)
            y, _ = padded([v for _, v in part], -100)
            with torch.autocast("cuda", dtype=torch.float16):
                logits = model(input_ids=ids.to(DEV), attention_mask=mask.to(DEV)).logits
            loss = torch.nn.functional.cross_entropy(logits.float().flatten(0, 1), y.to(DEV).flatten(), ignore_index=-100)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            sched.step()
        val = score(torch_edits(model, tk, pad))
        rep["epochs"][epoch] = {"loss": round(float(loss), 4), "validation": val, "elapsed": round(time.time() - START)}
        print(short, epoch, json.dumps(rep["epochs"][epoch]), flush=True)
        save(D + "report.json", rep)
        if best is None or val[0.7]["net"] > best[0]:
            best = (val[0.7]["net"], epoch, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()})
    rep["chosen_epoch"] = best[1]
    model.load_state_dict(best[2])
    del best
    model = model.cpu().float().eval()
    tk.save(D + "tokenizer.json")
    model.config.save_pretrained(D)
    dummy = torch.tensor([tk.encode("This is a test sentence.").ids])
    torch.onnx.export(Exported(model, short), (dummy, torch.ones_like(dummy), torch.zeros_like(dummy)), D + "tagger.onnx",
                      input_names=["input_ids", "attention_mask", "token_type_ids"], output_names=["logits"],
                      dynamic_axes={k: {0: "batch", 1: "seq"} for k in ["input_ids", "attention_mask", "token_type_ids", "logits"]},
                      opset_version=17, dynamo=False)
    from onnxruntime.quantization import QuantType, quantize_dynamic

    fp32 = onnx_edits(D + "tagger.onnx", tk)
    rep["onnx"] = {"fp32_validation": score(fp32), "int8": {}}
    best = None
    for variant, kw in VARIANTS.items():
        path = D + variant + ".onnx"
        quantize_dynamic(D + "tagger.onnx", path, weight_type=QuantType.QInt8, **kw)
        int8 = onnx_edits(path, tk)
        same = sum(apply(t, a, 0.7) == apply(t, b, 0.7) for (_, t, _), a, b in zip(items, fp32, int8))
        val = score(int8)
        rep["onnx"]["int8"][variant] = {"validation": val, "same_output_as_fp32_at_0.7": f"{same}/{len(items)}",
                                        "bytes": os.path.getsize(path)}
        if best is None or (same, val[0.7]["net"]) > best[0]:
            best = ((same, val[0.7]["net"]), variant)
    os.replace(D + best[1] + ".onnx", D + "tagger_quantized.onnx")
    for variant in VARIANTS:
        if os.path.exists(D + variant + ".onnx"):
            os.remove(D + variant + ".onnx")
    rep["onnx"]["chosen"] = best[1]
    os.remove(D + "tagger.onnx")
    print(short, "onnx", json.dumps(rep["onnx"]), flush=True)
    save(D + "report.json", rep)
    report["students"][short] = {"chosen_epoch": rep["chosen_epoch"], "quantisation": best[1],
                                 "int8_at_0.7": rep["onnx"]["int8"][best[1]]["validation"][0.7]}
    del model, opt
    torch.cuda.empty_cache()
report["total_seconds"] = round(time.time() - START)
save(OUT + "report.json", report)
print("done", json.dumps(report), flush=True)
