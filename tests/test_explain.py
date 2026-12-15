import pytest

from service import explain, signals


def passage(text, uncertain=False):
    return {"text": text, "index": 0, "t": 0, "end": 8, "uncertain": uncertain}


@pytest.mark.parametrize(
    "before,after,hint,prob,expected",
    [
        ("recurtion", "recursion", "recursion", 0.96, 1),
        ("recurtion", "recursion", "", 0.96, 0),
        ("recurtion", "recursion", "recursion", 0.62, 0),
        ("fusion", "fission", "fusion fission", 0.99, 0),
        ("1000", "1001", "1001", 0.99, 0),
        ("never", "ever", "ever", 0.99, 0),
    ],
)
def test_second_listen(before, after, hint, prob, expected):
    def words(term, p):
        return [(0, 0.5, "Uses", 0.95), (0.5, 1, term, p), (1, 1.5, "here.", 0.95)]

    row = {
        **passage("Uses " + before + " here."),
        "words": words(before, 0.2),
        "verify": True,
    }
    assert signals.reconcile([row], words(after, prob), hint) == expected
    assert row["text"] == "Uses " + (after if expected else before) + " here."
    assert row["verify"] == (expected == 0)


def test_keep_course_vocabulary_and_numbers():
    row = passage(
        "We utilize the sufficient condition in order to demonstrate 3 cases.", True
    )
    t = {"term": "sufficient condition", "known": True}
    s = explain.analyze(row, {"terms": [t]}, {})
    assert s["draft"] == "We use the sufficient condition to show 3 cases."
    assert set(s["reasons"]) == {"Words"}
    assert explain.grammar_edit("Use 3 cases.", "Use 5 cases.") is None
    assert explain.grammar_edit("They are not equal.", "They are equal.") is None


def test_clarity_keeps_conditions():
    text = "If we count the boxes and sort all the blocks and arrange them in groups, and the numbers still do not match the table, which step should we repeat?"
    s = explain.analyze(passage(text, True), {"terms": []}, {})
    assert "Clarity" in s["reasons"]
    assert s["draft"].replace("[pause] ", "") == text


def test_local_models_and_uncertain_audio():
    profile = {
        "notes": "Velocity is speed in a particular direction.",
        "subject": "Physics",
    }
    report = {
        "terms": [
            {
                "term": "velocity",
                "known": True,
                "hint": "speed in a particular direction",
                "source": "Subject",
            }
        ]
    }
    incorrect = "Velocity is speed without direction."
    result = explain.analyze(passage(incorrect), report, profile)
    assert result["source"] == "Your course notes"
    assert "Accuracy" in result["reasons"]
    assert result["draft"] == profile["notes"]
    assert explain.analyze(passage(incorrect, True), report, profile) is None
    assert explain.analyze(passage(profile["notes"]), report, profile) is None
    assert not explain.statement(
        "Some people think velocity is speed without direction."
    )
    assert not explain.statement("Is velocity speed without direction?")
    s = explain.analyze(passage("The molecules is moving."), report, profile)
    assert s["corrected"] == "The molecules are moving."
    assert "Grammar" in s["reasons"]


def test_separate_claims_from_answers_and_omit_skips():
    doc = {
        "profile": {
            "question": "Which car changed velocity?",
            "correct": 0,
            "choices": ["A", "B", "C"],
            "checkTerm": "Velocity",
        },
        "replies": [
            {"answer": 0, "term": ""},
            {"answer": 2, "term": "speed"},
            {"term": "velocity", "answer": None, "understood": ["speed"]},
        ],
        "report": {"terms": [{"term": "velocity"}, {"term": "speed"}]},
    }
    v, s = explain.evidence(doc)
    assert (v["correct"], v["answered"], v["requests"], v["confident"]) == (1, 2, 1, 0)
    assert (s["correct"], s["answered"], s["requests"], s["confident"]) == (0, 0, 1, 1)
    doc["profile"]["checkTerm"] = ""
    assert all(not e["linked"] and not e["answered"] for e in explain.evidence(doc))
