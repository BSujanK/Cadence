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
