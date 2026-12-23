"""Score this checkout's grammar suggestion (language.grammatical + explain.grammar_edit) on held-out speech.

Input: teacher_labels.json from the cadence-grammar-distil Kaggle kernel. Its validation rows are MNLI
"telephone" and "fiction" sentences (natural), each followed by a copy with one injected closed-class
error (corrupted). A suggestion on a corrupted row is right only if it restores the original sentence.
Rows are halved by a hash of the natural sentence: --tune sweeps the tagger threshold on half A;
the report uses half B only.

Usage, from the checkout root:
  python -m ml.grammar_eval <teacher_labels.json> <out.json> [--tune]
  python -m ml.grammar_eval <teacher_labels.json> <out.json> --fresh <seen_labels.json> <start:end>
--fresh scores both halves of the sentences absent from seen_labels.json (those from start to end), for a
look at data neither the threshold choice nor an earlier report used.
  python -m ml.grammar_eval --set <ml/kaggle/grammar/validation150.json> <out.json> [--tune]
--set scores a hand-labelled AMI set: "ok" sentences with their corrupted copies, and sentences that already
contain an error (the labelled fix is the sentence to restore), reported separately and together.
  ... --model <dir>   scores the tagger in <dir> (tagger_quantized.onnx, tokenizer.json, config.json) in place of
weights/tagger, through the same language.grammatical code; --edit <threshold> replaces language.EDIT.
"""

import hashlib
import json
import re
import sys
import time
from pathlib import Path

from service import explain, language

if "--model" in sys.argv:
    import numpy as np
    import onnxruntime as ort
    from tokenizers import Tokenizer

    _dir = Path(sys.argv[sys.argv.index("--model") + 1])
    _tok = Tokenizer.from_file(str(_dir / "tokenizer.json"))
    _tok.no_truncation()
    _names = json.loads((_dir / "config.json").read_text())["id2label"]
    _labels = [_names[str(i)] for i in range(len(_names))]
    _loaded = (_tok, ort.InferenceSession(str(_dir / "tagger_quantized.onnx"), providers=["CPUExecutionProvider"]),
               _labels, np.array([i > 0 and n not in language.OFF for i, n in enumerate(_labels)]))
    language.tagger = lambda: _loaded
if "--edit" in sys.argv:
    language.EDIT = float(sys.argv[sys.argv.index("--edit") + 1])

SYMBOLS = re.compile(r"[={}<>]|https?://")


def pairs(rows):
    valid = [r for r in rows if r["split"] == "valid"]
    out = []
    for i, r in enumerate(valid):
        if r["kind"] != "natural":
            continue
        bad = valid[i + 1]["text"] if i + 1 < len(valid) and valid[i + 1]["kind"] == "corrupted" else None
        if bad is not None:
            a, b = explain.WORD.findall(r["text"]), explain.WORD.findall(bad)
            assert len(a) == len(b) and sum(x != y for x, y in zip(a, b)) == 1, (r["text"], bad)
        half = int(hashlib.sha1(r["text"].encode()).hexdigest(), 16) % 2
        out.append((half, r["text"], bad))
    return out


def suggest(text):
    if not 3 <= len(explain.WORD.findall(text)) <= 55 or SYMBOLS.search(text):
        return None
    s = explain.grammar_edit(text, language.grammatical(text))
    return s[0] if s else None


AGREEMENT = {"am", "is", "are", "was", "were", "has", "have", "do", "does", "a", "an",
             "this", "these", "that", "those"}


def kind(good, bad):
    a, b = explain.WORD.findall(good.lower()), explain.WORD.findall(bad.lower())
    x, y = next((x, y) for x, y in zip(a, b) if x != y)
    return "agreement" if x in AGREEMENT and y in AGREEMENT else "plural"


def score(items, rows=None):
    natural = corrupted = flagged = fixed = wrong = 0
    by_kind = {}
    t0 = time.perf_counter()
    for _, good, bad in items:
        natural += 1
        on_good = suggest(good)
        flagged += on_good is not None
        if bad is not None:
            corrupted += 1
            s = suggest(bad)
            ok = s is not None and s.lower() == good.lower()
            fixed += ok
            wrong += s is not None and not ok
            k = by_kind.setdefault(kind(good, bad), {"n": 0, "fixed": 0, "wrong": 0})
            k["n"] += 1
            k["fixed"] += ok
            k["wrong"] += s is not None and not ok
        if rows is not None:
            rows.append({"good": good, "bad": bad, "on_good": on_good, "on_bad": s if bad is not None else None})
    calls = natural + corrupted
    return {
        "by_error_kind": by_kind,
        "natural": natural,
        "flagged_natural": flagged,
        "flag_rate_natural": round(flagged / natural, 4),
        "corrupted": corrupted,
        "fixed": fixed,
        "wrong_edit_on_corrupted": wrong,
        "recall": round(fixed / corrupted, 4),
        "precision_on_corrupted": round(fixed / max(1, fixed + wrong), 4),
        "ms_per_sentence": round(1000 * (time.perf_counter() - t0) / calls, 1),
    }


def set_items(path):
    out = []
    for x in json.loads(Path(path).read_text(encoding="utf8"))["items"]:
        out.append(("real_error", x["fix"], x["text"]) if x["label"] == "error" else ("ok", x["text"], x["corrupted"]))
    return out


def score_set(items, rows=None):
    return {"ok_sentences": score([x for x in items if x[0] == "ok"], rows),
            "real_errors": score([x for x in items if x[0] == "real_error"], rows),
            "all": score(items)}


if __name__ == "__main__" and sys.argv[1] == "--set":
    items = set_items(sys.argv[2])
    report = {"set": sys.argv[2]}
    if "--tune" in sys.argv:
        report["tune"] = {}
        for thr in (0.5, 0.6, 0.7, 0.8, 0.9):
            language.EDIT = thr
            report["tune"][thr] = score_set(items)
            print(thr, report["tune"][thr]["all"], flush=True)
    else:
        report["rows"] = []
        report["result"] = score_set(items, report["rows"])
        report["edit_threshold"] = getattr(language, "EDIT", None)
        print(json.dumps({k: v for k, v in report["result"].items()}), flush=True)
    Path(sys.argv[3]).write_text(json.dumps(report, indent=1))
elif __name__ == "__main__":
    rows = json.loads(Path(sys.argv[1]).read_text(encoding="utf8"))
    items = pairs(rows)
    report = {"half_b": None}
    if "--fresh" in sys.argv:
        i = sys.argv.index("--fresh")
        seen = {r["text"] for r in json.loads(Path(sys.argv[i + 1]).read_text(encoding="utf8"))}
        start, end = map(int, sys.argv[i + 2].split(":"))
        fresh = [x for x in items if x[1] not in seen][start:end]
        report["rows"] = []
        report["fresh"] = score(fresh, report["rows"])
        report["edit_threshold"] = getattr(language, "EDIT", None)
        print(report["fresh"], flush=True)
    elif "--tune" in sys.argv:
        report["tune_half_a"] = {}
        for thr in (0.5, 0.6, 0.7, 0.8, 0.9):
            language.EDIT = thr
            report["tune_half_a"][thr] = score([x for x in items if x[0] == 0])
            print(thr, report["tune_half_a"][thr], flush=True)
    else:
        report["rows"] = []
        report["half_b"] = score([x for x in items if x[0] == 1], report["rows"])
        report["edit_threshold"] = getattr(language, "EDIT", None)
        print(report["half_b"], flush=True)
    Path(sys.argv[2]).write_text(json.dumps(report, indent=1))
