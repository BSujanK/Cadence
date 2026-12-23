import numpy as np
import pytest

from service import text

SCORES = {
    "the pacing felt rushed": [0.8, 0.1, 0.1],
    "the examples were clear": [0.1, 0.8, 0.1],
    "the lesson was fine": [0.1, 0.1, 0.8],
    "it was quite good": [0.2, 0.74, 0.06],
    "loved it": [0.0, 1.0, 0.0],
}


@pytest.fixture
def stub_tone(monkeypatch):
    monkeypatch.setattr(
        text,
        "tone",
        lambda row: dict(zip(["Negative", "Positive", "Neutral"], SCORES[row])),
    )


def test_neutral_is_never_shown(stub_tone):
    assert text.sentiment(list(SCORES)[:3]) == ["Negative", "Positive", "Uncertain"]


def test_weak_or_very_short_comments_are_not_labelled(stub_tone):
    assert text.sentiment(["it was quite good", "loved it"]) == [
        "Uncertain",
        "Uncertain",
    ]


def test_shipped_model_names_its_outputs_in_config_order():
    scores = text.tone("The examples were really clear and helpful.")
    assert list(scores) == ["Negative", "Positive", "Neutral"]
    assert np.isclose(sum(scores.values()), 1)
    assert max(scores, key=scores.get) == "Positive"
