"""Score an NLI model through Cadence's own language.compare on hand-labelled pairs.

Usage, from the checkout root:
  python -m ml.nli_eval <pairs.json> <out.json> [<model.onnx> <dir with tokenizer.json and config.json>]
Without a model, the shipped weights/nli is scored. A contradiction flag is
compare() returning "contradiction" at or above the threshold, as explain.py uses it (0.92).
ml/kaggle/nli/test.json is looked at once per model decision; record each look in notes.
"""

import json
import sys
from pathlib import Path

import onnxruntime as ort
from tokenizers import Tokenizer

from service import language

THRESHOLDS = (0.5, 0.7, 0.8, 0.9, 0.92, 0.95)

if len(sys.argv) > 3:
    folder = Path(sys.argv[4])
    tok = Tokenizer.from_file(str(folder / "tokenizer.json"))
    tok.no_truncation()
    loaded = (
        tok,
        ort.InferenceSession(sys.argv[3], providers=["CPUExecutionProvider"]),
        json.loads((folder / "config.json").read_text())["id2label"],
    )
    language.entailment = lambda: loaded

pairs = json.loads(Path(sys.argv[1]).read_text(encoding="utf8"))["pairs"]
rows = []
for premise, hypothesis, gold in pairs:
    label, p = language.compare(premise, hypothesis)
    rows.append({"premise": premise, "hypothesis": hypothesis, "gold": gold, "label": label.lower(), "p": round(p, 4)})
report = {
    "pairs": len(rows),
    "contradictions": sum(r["gold"] == "contradiction" for r in rows),
    "accuracy": round(sum(r["label"] == r["gold"] for r in rows) / len(rows), 4),
    "contradiction_flags": {},
}
for t in THRESHOLDS:
    flag = [r["label"] == "contradiction" and r["p"] >= t for r in rows]
    report["contradiction_flags"][t] = {
        "tp": sum(f and r["gold"] == "contradiction" for f, r in zip(flag, rows)),
        "fp": sum(f and r["gold"] != "contradiction" for f, r in zip(flag, rows)),
        "fn": sum(not f and r["gold"] == "contradiction" for f, r in zip(flag, rows)),
    }
report["rows"] = rows
Path(sys.argv[2]).write_text(json.dumps(report, indent=1))
print(json.dumps({k: v for k, v in report.items() if k != "rows"}))
