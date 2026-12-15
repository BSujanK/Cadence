"""Exploratory group cross-validation. First holdout (metrics.json) already seen."""

import csv
import hashlib
import json

import numpy as np
from scipy.sparse.csgraph import connected_components
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import StratifiedGroupKFold

from service.text import ROOT, clean, features

path = ROOT / "work/comments.csv"
assert (
    hashlib.sha256(path.read_bytes()).hexdigest()
    == "f9dc6042c74f5ef725e77289f896e86ddff849cbd1c2fafda4523927c131087b"
)
groups = {}
for row in csv.DictReader(path.open(encoding="cp1252")):
    groups.setdefault(clean(row["comments"]), set()).add(int(row["sentiments"]))
x = np.array([s for s in groups if s and len(groups[s]) == 1])
y = np.array([next(iter(groups[s])) for s in x])
chars = TfidfVectorizer(
    analyzer="char_wb", ngram_range=(3, 5), use_idf=False
).fit_transform(x)
_, g = connected_components(cosine_similarity(chars) > 0.85, directed=False)
vec = features(x.tolist())
threshold = 0.75
model = LogisticRegression(max_iter=1000, alpha=0.2, class_weight="balanced")
prediction = np.zeros((len(x), 3))
base = np.zeros(len(x), int)
for train, test in StratifiedGroupKFold(5, shuffle=True, random_state=41).split(
    x, y, g
):
    assert not set(g[train]) & set(g[test])
    tf = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    model.fit(tf.fit_transform(x[train]), y[train])
    base[test] = model.predict(tf.transform(x[test]))
    model.fit(vec[train], y[train])
    prediction[test] = model.predict_proba(vec[test])
shown = (prediction.max(1) >= threshold) & np.array([len(t.split()) >= 3 for t in x])
pred = prediction.argmax(1)


def assess(ids):
    ok = shown[ids]
    return [
        f1_score(y[ids], base[ids], average="macro"),
        f1_score(y[ids], pred[ids], average="macro"),
        (y[ids] == pred[ids])[ok].mean(),
        ok.mean(),
    ]


full = assess(np.arange(len(x)))
ix = [np.flatnonzero(g == z) for z in np.unique(g)]
rng = np.random.default_rng(381)
replicates = [
    assess(np.concatenate([ix[k] for k in rng.integers(0, len(ix), len(ix))]))
    for _ in range(500)
]
metrics = {
    "group_count": len(ix),
    "n": len(x),
    "tfidf_macro_f1": full[0],
    "hybrid_macro_f1": full[1],
    "shown_accuracy": full[2],
    "coverage": full[3],
    "shown": int(shown.sum()),
    "correct": int((y[shown] == pred[shown]).sum()),
    "group_bootstrap_intervals": np.quantile(replicates, [0.025, 0.975], axis=0)
    .round(4)
    .tolist(),
    "confusion": confusion_matrix(y, pred).tolist(),
    "shown_confusion": confusion_matrix(y[shown], pred[shown]).tolist(),
}
(ROOT / "ml/refit.json").write_text(json.dumps(metrics, indent=2))
model.fit(vec, y)
h = {
    "enabled": bool(full[1] > max(0.60, full[0]) and full[2] >= 0.8),
    "labels": ["Negative", "Positive", "Neutral"],
    "threshold": threshold,
    "hidden": ["Neutral"],
    "weights": model.coef_.tolist(),
    "bias": model.intercept_.tolist(),
}
(ROOT / "ml/sentiment.json").write_text(json.dumps(h, separators=(",", ":")))
print(metrics, h["enabled"])
