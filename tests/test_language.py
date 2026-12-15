from service import language


def test_pair_over_the_model_limit_is_not_scored():
    assert language.compare("word " * 300, "A short statement here.") is None


def test_truncating_tokenizer_file_cannot_hide_the_length_guard(monkeypatch):
    real = language.Tokenizer

    class Truncating:
        @staticmethod
        def from_file(path):
            t = real.from_file(path)
            t.enable_truncation(128)
            return t

    monkeypatch.setattr(language, "Tokenizer", Truncating)
    language.entailment.cache_clear()
    try:
        assert language.compare("word " * 300, "A short statement here.") is None
    finally:
        language.entailment.cache_clear()


def test_tagger_swaps_map_to_words():
    assert language.swap("Have", "TO_has") == "has"
    assert language.swap("cat", "ADD_S") == "cats"
    assert language.swap("box", "ADD_ES") == "boxes"
    assert language.swap("boxes", "DROP_ES") == "box"
    assert language.swap("cats", "DROP_S") == "cat"
    assert language.swap("cat", "DROP_S") is None


def test_tagger_fixes_agreement_and_leaves_demonstratives_alone():
    assert language.grammatical("She have two cats at home.") == "She has two cats at home."
    text = "i'm not really aware of those i do know that"
    assert language.grammatical(text) == text


def test_tagger_skips_text_over_its_limit():
    text = "She have a cat. " * 40
    assert language.grammatical(text) == text
