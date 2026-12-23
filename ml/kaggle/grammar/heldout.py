"""Write ml/kaggle/data/grammar_heldout.json: what the tagger kernel must keep out of training without seeing the test text.

It holds the AMI series of test300.json and validation150.json and a sha1 of every normalised test sentence and
corrupted copy. Usage: python ml/kaggle/grammar/heldout.py
"""

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent


def norm(text):
    return " ".join("".join(ch if ch.isalnum() else " " for ch in text.lower()).split())


test = json.loads((HERE / "test300.json").read_text(encoding="utf8"))["items"]
valid = json.loads((HERE / "validation150.json").read_text(encoding="utf8"))["items"]
texts = [x["text"] for x in test] + [x["corrupted"] for x in test if x["corrupted"]]
(HERE.parent / "data" / "grammar_heldout.json").write_text(json.dumps({
    "series": sorted({x["meeting"][:6] for x in test + valid}),
    "test_hashes": sorted({hashlib.sha1(norm(t).encode()).hexdigest() for t in texts}),
}))
