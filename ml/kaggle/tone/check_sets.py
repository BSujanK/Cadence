"""Sanity checks for the tone test300.json and validation150.json. Run: python ml/kaggle/tone/check_sets.py"""
import collections
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).parent
FIELDS = ["id", "text", "label", "topic", "style", "difficulty", "why", "label2", "resolution"]
LABELS = {"positive", "negative", "neutral"}
SETS = {"test300.json": 100, "validation150.json": 50}


def norm(text):
    return " ".join("".join(ch if ch.isalnum() else " " for ch in text.lower()).split())


def check_one(name, per_label):
    data = json.loads((HERE / name).read_text(encoding="utf-8"))
    assert set(data) == {"about", "comments"}, f"{name}: keys {sorted(data)}"
    rows = data["comments"]
    counts = collections.Counter(r["label"] for r in rows)
    assert counts == {label: per_label for label in LABELS}, f"{name}: {counts}"
    assert len({r["id"] for r in rows}) == len(rows), f"{name}: duplicate ids"
    for r in rows:
        assert list(r) == FIELDS, f"{name} {r.get('id')}: fields {list(r)}"
        for key in FIELDS[:-1]:
            assert isinstance(r[key], str) and r[key].strip(), f"{name} {r['id']}: empty {key}"
        assert r["label"] in LABELS and r["label2"] in LABELS, f"{name} {r['id']}: label"
        assert r["difficulty"] in {"easy", "hard"}, f"{name} {r['id']}: difficulty"
        assert len(r["text"].split()) >= 3, f"{name} {r['id']}: under three words"
        assert (r["label"] != r["label2"]) <= bool(r["resolution"]), f"{name} {r['id']}: unresolved disagreement"
    assert len({norm(r["text"]) for r in rows}) == len(rows), f"{name}: duplicate text"
    for needle in ("LEDGER.md", "TEST LOOK") if name == "test300.json" else ():
        assert needle in data["about"], f"{name}: about does not mention {needle}"
    return rows


def main():
    sets = {name: check_one(name, n) for name, n in SETS.items()}
    test, val = sets["test300.json"], sets["validation150.json"]
    assert not {r["topic"] for r in test} & {r["topic"] for r in val}, "shared subjects"
    assert not {norm(r["text"]) for r in test} & {norm(r["text"]) for r in val}, "text shared between files"
    for name, rows in sets.items():
        print(f"{name}: {len(rows)} comments, labels {dict(collections.Counter(r['label'] for r in rows))}, "
              f"hard {sum(r['difficulty'] == 'hard' for r in rows)}, subjects {len({r['topic'] for r in rows})}, "
              f"label/label2 disagreements {sum(r['label'] != r['label2'] for r in rows)}")
    print("OK: counts, uniqueness, fields and test/validation disjointness hold")


if __name__ == "__main__":
    try:
        main()
    except AssertionError as err:
        sys.exit(f"FAIL: {err}")
