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
