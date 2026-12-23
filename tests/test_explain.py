import faster_whisper
import numpy as np
import pytest

from service import explain, signals


def passage(text, uncertain=False):
    return {
        "text": text,
        "index": 0,
        "t": 0,
        "end": 8,
        "uncertain": uncertain,
        "clear": [] if uncertain else [[0, len(text)]],
    }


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
    assert result["reference"] == profile["notes"]
    assert "Accuracy" in result["reasons"]
    assert result["conflict"] >= 0.92
    assert result["draft"] == incorrect
    assert explain.analyze(passage(incorrect, True), report, profile) is None
    assert explain.analyze(passage(profile["notes"]), report, profile) is None
    assert not explain.statement(
        "Some people think velocity is speed without direction."
    )
    assert not explain.statement("Is velocity speed without direction?")
    s = explain.analyze(passage("The molecules is moving."), report, profile)
    assert s["corrected"] == "The molecule is moving."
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


VELOCITY = {
    "term": "velocity",
    "known": True,
    "hint": "speed in a particular direction",
    "source": "Subject",
}
NOTE = "Velocity is speed in a particular direction."


@pytest.fixture(params=["notes", "glossary"])
def velocity(request):
    notes = NOTE if request.param == "notes" else ""
    return {"terms": [VELOCITY]}, {"notes": notes, "subject": "Physics"}


@pytest.mark.parametrize(
    "text",
    [
        "Velocity includes direction while speed does not.",
        "Speed alone has no direction, but velocity does.",
    ],
)
def test_correct_statement_is_not_a_conflict(velocity, text):
    s = explain.analyze(passage(text), *velocity)
    assert s is None or "Accuracy" not in s["reasons"]


def test_conflict_keeps_teachers_sentence(velocity):
    text = "Velocity is speed without direction."
    s = explain.analyze(passage(text), *velocity)
    assert "Accuracy" in s["reasons"]
    assert s["checked"]
    assert s["draft"] == text
    assert s["reference"].startswith("Velocity")


def test_conflict_found_in_a_long_passage(velocity):
    text = (
        "So today we will talk about a few things that matter in physics. "
        "You will see how they connect to everyday life in the lab and outside the room. "
        "Some of them are easy to measure with a ruler and a stopwatch, and others need more care. "
        "Velocity is a measure of how heavy an object is."
    )
    assert len(text) > 250
    assert "Accuracy" in explain.analyze(passage(text), *velocity)["reasons"]


def test_note_without_shared_term_needs_two_words_in_one_clause():
    profile = {"notes": "Chemical energy is stored in the bonds of molecules."}
    text = (
        "Plants store energy in order to grow later on in many ways. "
        "Chemical changes happen constantly in every living cell."
    )
    s = explain.analyze(passage(text), {"terms": []}, profile)
    assert s["checked"] is False


def test_long_definition_line_is_split_into_sentences():
    line = "Motion is studied in many different ways across the whole year. " * 10
    notes = line + NOTE
    assert len(notes) > 600
    s = explain.analyze(
        passage("Velocity is speed without direction."),
        {"terms": []},
        {"notes": notes, "subject": "Physics"},
    )
    assert "Accuracy" in s["reasons"]


def test_grammar_suggestion_keeps_acronym():
    fixed, why = explain.grammar_edit(
        "We have two GPU in the lab.", "We have two GPUs in the lab."
    )
    assert fixed == "We have two GPUs in the lab."
    assert "GPUs" in why


@pytest.mark.parametrize(
    "text,expected",
    [
        ("A sufficient condition holds.", "A sufficient condition holds."),
        ("Differentiate with respect to x.", "Differentiate with respect to x."),
        ("CPU utilization is high.", "CPU utilization is high."),
        (
            "We want students to have the ability to compute limits.",
            "We want students to have the ability to compute limits.",
        ),
        (
            "Students will have the ability to plot.",
            "Students will have the ability to plot.",
        ),
        ("Students have the ability to plot.", "Students can plot."),
        ("An endeavor to improve.", "A try to improve."),
        ("A subsequent to the test.", "An after the test."),
    ],
)
def test_plain_wording_swaps_stay_grammatical(text, expected):
    assert explain.simpler(text, [])[0] == expected


@pytest.mark.parametrize(
    "text",
    [
        "First we measure the length, width, and height of the box and then we weigh it and we record every value in the table before we start.",
        "The method is not only faster than the old approach, but it also uses far less memory and it scales and it is simple to run in class today.",
        "We need a box of tape and a ruler, and a pair of scissors for the class.",
    ],
)
def test_break_up_keeps_lists_and_paired_phrases(text):
    assert explain.break_up(text) == text


def test_break_up_splits_two_full_clauses():
    text = "Add salt to the water and stir it and wait until the salt dissolves, and do not heat the water until the mixture is clear."
    assert explain.break_up(text).count(". ") == 1


def timed(words, probs):
    return [
        (i * 0.5, i * 0.5 + 0.4, w, p) for i, (w, p) in enumerate(zip(words, probs))
    ]


def test_disputed_word_keeps_passage_unclear():
    words = [
        "Velocity",
        "is",
        "speed",
        "with",
        "direction",
        "and",
        "acceleration",
        "changes",
        "it",
        "quickly",
    ]
    other = words[:]
    other[2], other[7] = "seat", "chains"
    row = {
        **passage(" ".join(words)),
        "words": timed(words, [0.95] * 10),
        "verify": True,
    }
    assert signals.reconcile([row], timed(other, [0.95] * 10), "") == 0
    assert row["verify"]


@pytest.mark.parametrize(
    "heard,candidate,expected",
    [
        ("recurtion", "recursion", "recursion"),
        ("Recurtion", "recursion", "Recursion"),
        ("RECURTION", "recursion", "RECURSION"),
        ("recurtion,", "recursion", "recursion,"),
        ("recurtion", "recursion;", "recursion"),
        ("recurtion", "Recursion.", "recursion"),
    ],
)
def test_second_listen_copies_case_and_drops_stray_marks(heard, candidate, expected):
    words = ["Uses", heard, "here", "today", "with", "care"]
    other = ["Uses", candidate, "here", "today", "with", "care"]
    row = {
        **passage(" ".join(words)),
        "words": timed(words, [0.9, 0.2] + [0.9] * 4),
        "verify": True,
    }
    assert signals.reconcile([row], timed(other, [0.97] * 6), "recursion") == 1
    assert row["text"] == f"Uses {expected} here today with care"


class StubWhisper:
    def __init__(self, language, probability):
        self.detected = (language, probability, [])
        self.heard = {}

    def detect_language(self, audio, **kwargs):
        self.heard["samples"] = len(audio)
        return self.detected

    def transcribe(self, audio, **kwargs):
        self.heard["language"] = kwargs["language"]
        return iter(()), None


@pytest.mark.parametrize(
    "language,probability,expected",
    [
        ("en", 0.97, None),
        ("en", 0.55, {"code": "en", "probability": 0.55}),
        ("hi", 0.93, {"code": "hi", "probability": 0.93}),
    ],
)
def test_transcribe_reports_other_languages(
    monkeypatch, language, probability, expected
):
    stub = StubWhisper(language, probability)
    monkeypatch.setattr(faster_whisper, "WhisperModel", lambda *a, **k: stub)
    _, stats = signals.transcribe(np.zeros(16000 * 40, np.float32), 40, lambda *a: None)
    assert stats.get("language") == expected
    assert stub.heard == {"samples": 16000 * 30, "language": "en"}


@pytest.mark.parametrize("cores,threads", [(12, 8), (16, 8), (6, 4), (2, 2), (None, 4)])
def test_transcribe_uses_up_to_eight_threads(monkeypatch, cores, threads):
    # ml/asr_bench.py: 8 threads matched 4-thread word error rate at two thirds of the time.
    used = []

    def make(*a, **k):
        used.append(k["cpu_threads"])
        return StubWhisper("en", 0.99)

    monkeypatch.setattr(faster_whisper, "WhisperModel", make)
    monkeypatch.setattr(signals.os, "cpu_count", lambda: cores)
    signals.transcribe(np.zeros(16000 * 5, np.float32), 5, lambda *a: None)
    assert used == [threads]


def test_unclear_segment_keeps_grammar_checks_for_the_rest():
    # Unpunctuated speech merges into one passage with the unclear words.
    segments = [
        {"t": 0, "end": 3, "text": "and he have a dog in the yard", "verify": True},
        {"t": 3.2, "end": 6, "text": "she have two cats at home", "verify": False},
    ]
    (row,) = explain.units({"segments": segments})
    s = explain.analyze(row, {"terms": []}, {})
    assert s["corrected"] == "and he have a dog in the yard she has two cats at home"
