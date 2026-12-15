import json

import numpy as np
import pytest

from service import text

VECTORS = {
    "the pacing felt rushed": [1, 0],
    "the examples were clear": [0, 1],
    "the lesson was fine": [-1, -1],
}


@pytest.fixture
def stub_head(monkeypatch):
    def install(**extra):
        head = {
            "enabled": True,
            "labels": ["Negative", "Positive", "Neutral"],
            "threshold": 0.75,
            "weights": [[4, 0], [0, 4], [-4, -4]],
            "bias": [0, 0, 0],
            **extra,
        }
        monkeypatch.setattr(text, "head", lambda: head)

    monkeypatch.setattr(
        text, "features", lambda rows: np.array([VECTORS[r] for r in rows], float)
    )
    return install


def test_hidden_label_is_never_shown(stub_head):
    stub_head(hidden=["Neutral"])
    assert text.sentiment(list(VECTORS)) == ["Negative", "Positive", "Uncertain"]


def test_label_shown_when_not_hidden(stub_head):
    stub_head(hidden=[])
    assert text.sentiment(["The lesson was fine"]) == ["Neutral"]


def test_shipped_head_hides_neutral():
    head = json.loads((text.ROOT / "ml/sentiment.json").read_text())
    assert head["hidden"] == ["Neutral"]
