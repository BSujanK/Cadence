from service import language


def test_pair_over_the_model_limit_is_not_scored():
    assert language.compare("word " * 300, "A short statement here.") is None
