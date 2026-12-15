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
