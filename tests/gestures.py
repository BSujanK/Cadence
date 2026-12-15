"""Static pose smoke test using public Google test images. Run as a module."""

import subprocess

import requests

from service.signals import FF, ROOT, hands

for name in ("pointing_up", "thumb_up", "victory"):
    pic = ROOT / "work" / (name + ".jpg")
    pic.parent.mkdir(exist_ok=True)
    if not pic.exists():
        r = requests.get(
            "https://storage.googleapis.com/mediapipe-assets/" + name + ".jpg",
            timeout=30,
        )
        r.raise_for_status()
        pic.write_bytes(r.content)
    video = pic.with_suffix(".mp4")
    subprocess.run(
        [
            FF,
            "-loglevel",
            "error",
            "-y",
            "-loop",
            "1",
            "-i",
            str(pic),
            "-t",
            "2",
            "-vf",
            "scale=640:-2",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(video),
        ],
        check=True,
    )
    result = hands(video, 2, "full", print)
    print(name, sum(bool(v) for v in result["visible"]), result["events"])
    assert any(event["pose"] == name.replace("_", " ") for event in result["events"])
