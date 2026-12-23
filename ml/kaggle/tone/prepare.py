"""Filter Gemma's synthetic comments into the training file the tone kernel inlines.

Usage: python ml/kaggle/tone/prepare.py work/kaggle/out/cadence-tone-gen/tone/comments.json
Keeps the comments whose Gemma self-check agreed with the intended tone, drops any comment that is an exact or
near duplicate of a test or validation comment, asserts that none remain, and writes
ml/kaggle/data/tone_synth.json as [[text, label], ...] and tone_test_hashes.json (sha1 of each normalised
test comment).
"""

import hashlib
import json
import sys
from difflib import SequenceMatcher
from pathlib import Path

HERE = Path(__file__).parent
OUT = HERE.parent / "data" / "tone_synth.json"
# The training kernel checks DynaSent against the test comments by hash, so the test text stays out of it.
HASHES = HERE.parent / "data" / "tone_test_hashes.json"


def norm(text):
    return " ".join("".join(ch if ch.isalnum() else " " for ch in text.lower()).split())


def near(a, b):
    """Near duplicate: same normalised text, word-set Jaccard >= 0.7, or character ratio >= 0.8."""
    if a == b:
        return True
    wa, wb = set(a.split()), set(b.split())
    if len(wa & wb) / max(1, len(wa | wb)) >= 0.7:
        return True
    s = SequenceMatcher(None, a, b, autojunk=False)
    return s.real_quick_ratio() >= 0.8 and s.quick_ratio() >= 0.8 and s.ratio() >= 0.8


def held_out():
    texts = []
    for name in ("test300.json", "validation150.json"):
        texts += [norm(c["text"]) for c in json.loads((HERE / name).read_text(encoding="utf8"))["comments"]]
    return texts


def duplicates(candidates, held):
    by_word = {}
    for i, h in enumerate(held):
        for w in set(h.split()):
            by_word.setdefault(w, set()).add(i)
    out = set()
    for k, c in enumerate(candidates):
        pool = set().union(*(by_word.get(w, set()) for w in set(c.split()))) if c else set()
        if any(near(c, held[i]) for i in pool):
            out.add(k)
    return out


if __name__ == "__main__":
    rows = json.loads(Path(sys.argv[1]).read_text(encoding="utf8"))
    kept = [r for r in rows if r["keep"]]
    held = held_out()
    texts = [norm(r["text"]) for r in kept]
    dup = duplicates(texts, held)
    clean = [r for k, r in enumerate(kept) if k not in dup]
    assert not duplicates([norm(r["text"]) for r in clean], held), "near duplicate of a test or validation comment"
    OUT.write_text(json.dumps([[r["text"], r["intended"]] for r in clean], ensure_ascii=False), encoding="utf8")
    test = json.loads((HERE / "test300.json").read_text(encoding="utf8"))["comments"]
    HASHES.write_text(json.dumps(sorted(hashlib.sha1(norm(c["text"]).encode()).hexdigest() for c in test)))
    counts = {lab: sum(r["intended"] == lab for r in clean) for lab in ("positive", "negative", "neutral")}
    print(f"generated {len(rows)}, self-check kept {len(kept)}, near duplicates dropped {len(dup)}, "
          f"written {len(clean)} {counts}, {OUT.stat().st_size} bytes")
    for k in sorted(dup)[:10]:
        print("  dropped:", kept[k]["text"])
