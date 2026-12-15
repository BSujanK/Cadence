"""Build ml/kaggle/data/nli.json from the generator's output, leaving out every concept that
appears in a validation.json or test.json pair, so neither set is seen in training.

Usage: python ml/kaggle/nli/prepare.py <path to cadence-gen-v2 output nli.json>
"""

import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).parent
gen = json.loads(Path(sys.argv[1]).read_text(encoding="utf8"))
held = json.loads((HERE / "test.json").read_text())["pairs"] + json.loads((HERE / "validation.json").read_text())["pairs"]
words = set(re.findall(r"[a-z]+", " ".join(p + " " + h for p, h, _ in held).lower()))


def leaks(concept):
    return any(len(t) > 3 and t in words for t in re.findall(r"[a-z]+", concept.lower()))


FIELDS = ("concept", "definition", "statement")
keep = [
    {**{k: d[k] for k in FIELDS}, "qwen": {k: round(v, 4) for k, v in d["qwen"].items()}}
    for d in gen
    if d.get("qwen") and not leaks(d["concept"])
]
(HERE.parent / "data" / "nli.json").write_text(json.dumps(keep), encoding="utf8")
print(len(gen), "->", len(keep), "pairs;", len({d["concept"] for d in gen if leaks(d["concept"])}), "concepts left out")
