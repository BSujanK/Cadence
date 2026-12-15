"""Cadence desktop entry point. No public listener."""

import json
import socket
import threading
import time
import urllib.request
import webbrowser

from provision import BASE, sha


def ready(url):
    try:
        with urllib.request.urlopen(url + "/health", timeout=1) as r:
            body = json.load(r)
            return body.get("service") == "cadence" and body.get("ready")
    except (OSError, ValueError):
        return False


def port_free(port):
    with socket.socket() as s:
        try:
            s.bind(("127.0.0.1", port))
        except OSError:
            return False
    return True


def verify():
    manifest = json.loads((BASE / "models.lock").read_text())
    for name, expected in manifest.items():
        p = BASE / "weights" / name
        if not p.is_file() or sha(p) != expected:
            raise SystemExit(
                "Model file missing or changed. Run Setup.cmd to restore verified weights."
            )
    for file in [
        "ui/dist/index.html",
        "ui/dist/checkin.html",
        "ui/dist/checkin.js",
        "ui/dist/checkin.css",
        "ui/dist/ribbon.svg",
        "ui/dist/picker.css",
        "ui/dist/picker.js",
        "ui/dist/shoulders.woff2",
        "ui/dist/funnel.woff2",
        "assets/example.mp4",
        "assets/example.json",
        "assets/example-suggestions.json",
        "ml/sentiment.json",
    ]:
        if not (BASE / file).is_file():
            raise SystemExit(
                "Missing application file "
                + file
                + ". Restore from the release archive."
            )


def start():
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--port", type=int, default=8764)
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    url = f"http://127.0.0.1:{args.port}"
    if args.verify_only:
        verify()
        print("Verified local release assets.")
        return
    if ready(url):
        print("Already running at", url)
        if not args.no_browser:
            webbrowser.open(url)
        return
    if not port_free(args.port):
        raise SystemExit(
            f"Port {args.port} is in use by another program. Close it, or run with --port."
        )
    verify()
    import uvicorn

    def show():
        for _ in range(120):
            if ready(url):
                webbrowser.open(url)
                return
            time.sleep(0.25)

    if not args.no_browser:
        threading.Thread(target=show, daemon=True).start()
    print("Cadence will open at", url, "· Press Ctrl+C to stop.", flush=True)
    uvicorn.run(
        "service.main:app",
        host="127.0.0.1",
        port=args.port,
        access_log=False,
        proxy_headers=False,
        # Chrome can abort range requests on seek. Avoid stranded Windows
        # proactor transports during shutdown. Inference uses a sync worker.
        loop="asyncio:SelectorEventLoop",
        timeout_graceful_shutdown=6,
        timeout_keep_alive=8,
        limit_concurrency=48,
    )


if __name__ == "__main__":
    start()
