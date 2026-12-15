"""Run with python -m ml.train. One pass over a locked test set after validation selection."""

import csv
import hashlib
import json

import numpy as np
import requests
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import StratifiedGroupKFold

from service.text import ROOT, clean, embed

path = ROOT / "work/comments.csv"
DIGEST = "f9dc6042c74f5ef725e77289f896e86ddff849cbd1c2fafda4523927c131087b"
path.parent.mkdir(exist_ok=True)
if not path.exists():
    resp = requests.get(
        "https://raw.githubusercontent.com/mbalvi/student_feedback_data/3afc71127af48aefbe85e040964e343d404fd1ce/Student_Feedback.csv",
        timeout=30,
    )
    resp.raise_for_status()
    temp = path.with_suffix(".part")
    temp.write_bytes(resp.content)
    if hashlib.sha256(temp.read_bytes()).hexdigest() != DIGEST:
        temp.unlink()
        raise SystemExit("Downloaded comments failed verification")
    temp.replace(path)
assert hashlib.sha256(path.read_bytes()).hexdigest() == DIGEST
labels = ["Negative", "Positive", "Neutral"]
groups = {}
for r in csv.DictReader(path.open(encoding="cp1252")):
    groups.setdefault(clean(r["comments"]), set()).add(int(r["sentiments"]))
x = np.array([s for s, l in groups.items() if s and len(l) == 1])
y = np.array([next(iter(groups[s])) for s in x])
# Character overlap for splitting only. No information from validation/test in fitted features.
chars = TfidfVectorizer(
    analyzer="char_wb", ngram_range=(3, 5), use_idf=False
).fit_transform(x)
_, g = connected_components(cosine_similarity(chars) > 0.85, directed=False)
folds = [
    j for _, j in StratifiedGroupKFold(5, shuffle=True, random_state=41).split(x, y, g)
]
train = np.concatenate(folds[2:])
valid, test = folds[:2]
assert not (
    set(g[train]) & set(g[test])
    or set(g[valid]) & set(g[test])
    or set(g[train]) & set(g[valid])
)


def macro(a, b):
    return round(
        float(f1_score(a, b, average="macro", labels=[0, 1, 2], zero_division=0)), 4
    )


def stats(a, b):
    return {
        "n": len(a),
        "macro_f1": macro(a, b),
        "confusion": confusion_matrix(a, b, labels=[0, 1, 2]).tolist(),
    }


report = {
    "status": "rejected candidate, superseded by ml/refit.py",
    "labels": labels,
    "retained": len(y),
    "split_counts": [np.bincount(y[idx]).tolist() for idx in (train, valid, test)],
    "validation": {},
}
tf = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
tf.fit(x[train])
tf = tf.transform(x)
emb = embed(x.tolist())
print("Encoded", emb.shape, flush=True)
base = LogisticRegression(max_iter=500, C=5, class_weight="balanced").fit(
    tf[train], y[train]
)
candidates = []
for c in [1, 5, 20]:
    clf = LogisticRegression(max_iter=600, C=c, class_weight="balanced").fit(
        emb[train], y[train]
    )
    probs = clf.predict_proba(emb[valid])
    pred = probs.argmax(1)
    evidence = stats(y[valid], pred)
    report["validation"][str(c)] = evidence
    candidates.append((evidence["macro_f1"], c, clf))
score, c, clf = max(candidates, key=lambda it: it[0])


def select(ids, thr):
    p = clf.predict_proba(emb[ids])
    return (p.max(axis=1) >= thr) & np.array([len(s.split()) >= 3 for s in x[ids]])


def output(ids):
    return clf.predict(emb[ids])


threshold = 1.1
for thr in np.arange(0.4, 0.96, 0.025).round(3):
    sub = valid[select(valid, thr)]
    if len(sub) >= 40 and np.mean(output(sub) == y[sub]) >= 0.80:
        threshold = round(float(thr), 3)
        break
enabled = bool(score > 0.6 and threshold <= 1)
h = {
    "labels": labels,
    "enabled": enabled,
    "threshold": threshold,
    "weights": clf.coef_.tolist(),
    "bias": clf.intercept_.tolist(),
}
(ROOT / "work/v1.json").write_text(json.dumps(h, separators=(",", ":")))
report.update(selected_C=c, threshold=threshold, enabled=enabled)
for name, ids in [("validation_final", valid), ("test", test)]:
    a = y[ids]
    pred = output(ids)
    use = select(ids, threshold)
    m = stats(a, pred)
    m.update(
        majority=macro(a, np.full_like(a, np.bincount(y[train]).argmax())),
        tfidf=macro(a, base.predict(tf[ids])),
        shown=int(use.sum()),
        correct_shown=int((a[use] == pred[use]).sum()),
        abstained=stats(a[~use], pred[~use]) if (~use).any() else None,
    )
    rng = np.random.default_rng(1024)
    boot = []
    ix = [np.flatnonzero(g[ids] == z) for z in np.unique(g[ids])]
    for _ in range(1000):
        j = np.concatenate([ix[k] for k in rng.integers(0, len(ix), len(ix))])
        boot.append(
            [
                macro(a[j], pred[j]),
                np.mean((a[j] == pred[j])[use[j]]) if use[j].any() else 0,
            ]
        )
    m["group_bootstrap_95_f1_shown_accuracy"] = (
        np.quantile(boot, [0.025, 0.975], axis=0).round(4).tolist()
    )
    report[name] = m
    (ROOT / f"work/{name}_errors.txt").write_text(
        "\n".join(
            f"{a[k]}>{pred[k]} {x[i]}" for k, i in enumerate(ids) if a[k] != pred[k]
        ),
        encoding="utf8",
    )
(ROOT / "ml/metrics.json").write_text(json.dumps(report, indent=2))
print(json.dumps(report))
