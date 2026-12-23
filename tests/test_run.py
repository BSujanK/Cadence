import hashlib
import json
import socket
import sys

import pytest

import run


@pytest.fixture
def calls(monkeypatch):
    seen = []
    monkeypatch.setattr(run, "verify", lambda: seen.append("verify"))
    return seen


def test_busy_port_stops_before_digest_check(monkeypatch, calls):
    with socket.socket() as busy:
        busy.bind(("127.0.0.1", 0))
        busy.listen()
        port = busy.getsockname()[1]
        monkeypatch.setattr(run, "ready", lambda url: False)
        monkeypatch.setattr(
            sys, "argv", ["run.py", "--no-browser", "--port", str(port)]
        )
        with pytest.raises(SystemExit, match="in use"):
            run.start()
    assert calls == []


def test_running_cadence_returns_before_port_and_digest_checks(monkeypatch, calls):
    monkeypatch.setattr(run, "ready", lambda url: True)
    monkeypatch.setattr(run, "port_free", lambda port: pytest.fail("port checked"))
    monkeypatch.setattr(sys, "argv", ["run.py", "--no-browser"])
    run.start()
    assert calls == []


def test_startup_refuses_a_model_file_with_the_wrong_digest(monkeypatch, tmp_path):
    monkeypatch.setattr(run, "BASE", tmp_path)
    model = tmp_path / "weights/tone/model_quantized.onnx"
    model.parent.mkdir(parents=True)
    model.write_bytes(b"other weights")
    (tmp_path / "models.lock").write_text(
        json.dumps(
            {"tone/model_quantized.onnx": hashlib.sha256(b"pinned weights").hexdigest()}
        )
    )
    with pytest.raises(SystemExit, match="Model file missing or changed"):
        run.verify()
    model.write_bytes(b"pinned weights")
    with pytest.raises(SystemExit, match="Missing application file"):
        run.verify()
