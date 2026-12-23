import hashlib

import pytest

import provision

GOOD = b"verified weights"
BAD = b"truncated"
NAME = "text/encoder.onnx"


@pytest.fixture
def stub(monkeypatch, tmp_path):
    monkeypatch.setattr(provision, "BASE", tmp_path)
    monkeypatch.setattr(
        provision,
        "expected",
        {NAME: hashlib.sha256(GOOD).hexdigest()},
        raising=False,
    )

    def install(*payloads):
        calls = iter(payloads)
        seen = []

        def download(name, temp):
            seen.append(name)
            temp.write_bytes(next(calls))

        monkeypatch.setattr(provision, "download", download)
        return seen

    return install


def test_digest_mismatch_deletes_part_and_retries_once(stub, tmp_path):
    seen = stub(BAD, GOOD)
    assert provision.fetch(NAME) == (NAME, hashlib.sha256(GOOD).hexdigest())
    assert len(seen) == 2
    assert (tmp_path / "weights" / NAME).read_bytes() == GOOD
    assert not list((tmp_path / "weights").rglob("*.part"))


def test_second_mismatch_fails_and_leaves_nothing(stub, tmp_path):
    seen = stub(BAD, BAD, GOOD)
    with pytest.raises(ValueError, match="failed verification"):
        provision.fetch(NAME)
    assert len(seen) == 2
    assert not (tmp_path / "weights" / NAME).exists()
    assert not list((tmp_path / "weights").rglob("*.part"))


def test_model_without_a_download_is_refused_unless_its_digest_matches(stub, tmp_path):
    name = "tagger/tagger_quantized.onnx"
    provision.expected[name] = hashlib.sha256(GOOD).hexdigest()
    seen = stub()
    path = tmp_path / "weights" / name
    path.parent.mkdir(parents=True)
    path.write_bytes(BAD)
    with pytest.raises(ValueError, match="no download"):
        provision.fetch(name)
    path.write_bytes(GOOD)
    assert provision.fetch(name) == (name, hashlib.sha256(GOOD).hexdigest())
    assert seen == []
