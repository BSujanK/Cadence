"""Build an allowlisted Windows distribution with no recordings from the user."""

import hashlib
import zipfile
from pathlib import Path

root = Path(__file__).resolve().parent
files = [
    root / p
    for p in [
        ".gitignore",
        "AGENTS.md",
        "README.md",
        "Cadence-research.pdf",
        "Start Cadence.cmd",
        "Setup.cmd",
        "models.lock",
        "requirements.in",
        "requirements.txt",
        "run.py",
        "provision.py",
        "package_release.py",
        "assets/example.mp4",
        "assets/example.json",
        "ui/package.json",
        "ui/package-lock.json",
        "ui/tsconfig.json",
        "ui/index.html",
        "ui/style.css",
        "ui/SwarmPanel.tsx",
        "assets/example-suggestions.json",
        "ui/Transcript.tsx",
        "ui/Simplify.tsx",
        "ui/Live.tsx",
        "ui/SignalWave.tsx",
        "ui/Playful.tsx",
        "ui/scroll.ts",
        "ui/bounce.ts",
        "ui/studio.css",
        "ui/simplify.css",
        "ui/passages.ts",
        "ui/transcript.css",
        "ui/swarm.ts",
        "ui/swarm.css",
        "ui/api.ts",
        "ui/Player.tsx",
        "ui/forms.tsx",
        "ui/main.tsx",
    ]
]
for folder, patterns in {
    "ml": ["*.py", "*.json", "*.md"],
    "service": ["*.py"],
    "tests": ["*.py", "*.cjs"],
    "design/refs": ["*.md"],
    "notes": ["*.md"],
    "ui/public": ["*.css", "*.svg", "*.html", "*.js", "*.woff2"],
    "ui/dist": ["**/*.svg", "**/*.html", "**/*.woff2", "**/*.js", "**/*.css"],
    "notices": ["*.txt"],
}.items():
    for pattern in patterns:
        files.extend((root / folder).glob(pattern))
target = root / "Cadence-Windows.zip"
temp = target.with_name(target.name + ".tmp")
with zipfile.ZipFile(temp, "w", zipfile.ZIP_DEFLATED) as z:
    for file in sorted(set(files)):
        assert file.is_file() and not file.is_symlink()
        z.write(file, "Cadence/" + file.relative_to(root).as_posix())
with zipfile.ZipFile(temp) as z:
    assert z.testzip() is None
    assert all(
        z.read("Cadence/" + p.relative_to(root).as_posix()) == p.read_bytes()
        for p in files
    )
    print(len(z.namelist()), "files match the working copy.")
temp.replace(target)
print("SHA256", hashlib.sha256(target.read_bytes()).hexdigest())
