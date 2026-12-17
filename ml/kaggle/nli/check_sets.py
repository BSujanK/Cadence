"""Sanity checks for test300.json and validation150.json. Run: python ml/kaggle/nli/check_sets.py"""
import collections
import json
import pathlib
import sys

HERE = pathlib.Path(__file__).parent
FIELDS = ["id", "note", "statement", "label", "topic", "source_statement",
          "source_note", "difficulty", "why", "label2", "resolution"]
LABELS = {"contradiction", "entailment", "neutral"}
SETS = {"test300.json": 100, "validation150.json": 50}


def load(name):
    data = json.loads((HERE / name).read_text(encoding="utf-8"))
    assert set(data) == {"about", "pairs"}, f"{name}: keys {sorted(data)}"
    return data


def check_one(name, per_label):
    data = load(name)
    pairs = data["pairs"]
    assert len(pairs) == 3 * per_label, f"{name}: {len(pairs)} pairs"
    counts = collections.Counter(p["label"] for p in pairs)
    assert counts == {label: per_label for label in LABELS}, f"{name}: {counts}"
    assert len({p["id"] for p in pairs}) == len(pairs), f"{name}: duplicate ids"
    for p in pairs:
        assert list(p) == FIELDS, f"{name} {p.get('id')}: fields {list(p)}"
        for key in FIELDS[:-1]:
            assert isinstance(p[key], str) and p[key].strip(), f"{name} {p['id']}: empty {key}"
        assert p["label"] in LABELS and p["label2"] in LABELS, f"{name} {p['id']}: label"
        assert p["difficulty"] in {"easy", "hard"}, f"{name} {p['id']}: difficulty"
        assert (p["label"] != p["label2"]) <= bool(p["resolution"]), f"{name} {p['id']}: unresolved disagreement"
    assert len({(p["note"], p["statement"]) for p in pairs}) == len(pairs), f"{name}: duplicate pair"
    per_statement = collections.defaultdict(list)
    for p in pairs:
        per_statement[p["statement"]].append(p["label"])
    for statement, labels in per_statement.items():
        assert len(labels) == len(set(labels)), f"{name}: statement repeated with the same label: {statement[:60]}"
    for needle in ("test300.json", "LEDGER.md") if name == "test300.json" else ():
        assert needle in data["about"], f"{name}: about does not mention {needle}"
    return pairs


def main():
    sets = {name: check_one(name, per_label) for name, per_label in SETS.items()}
    test, val = sets["test300.json"], sets["validation150.json"]
    topics = [{p["topic"] for p in ps} for ps in (test, val)]
    assert not topics[0] & topics[1], f"shared topics: {sorted(topics[0] & topics[1])}"
    statements = [{p["statement"] for p in ps} for ps in (test, val)]
    assert not statements[0] & statements[1], "statement shared between files"
    for name, ps in sets.items():
        hard = collections.Counter(p["label"] for p in ps if p["difficulty"] == "hard")
        print(f"{name}: {len(ps)} pairs, labels {dict(collections.Counter(p['label'] for p in ps))}, "
              f"hard {sum(hard.values())} {dict(hard)}, "
              f"{len(statements[name != 'test300.json'])} statements, {len(topics[name != 'test300.json'])} topics, "
              f"label/label2 disagreements {sum(p['label'] != p['label2'] for p in ps)}")
    print("OK: counts, uniqueness, fields and test/validation disjointness hold")


if __name__ == "__main__":
    try:
        main()
    except AssertionError as err:
        sys.exit(f"FAIL: {err}")
