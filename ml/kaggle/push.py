"""Bundle a Kaggle script with its inlined data files and push it as a private GPU kernel.

Usage: python ml/kaggle/push.py nli/probe.py cadence-nli-probe
Only public inputs are used; data files are inlined so the kernel needs no private dataset.
"""

import json
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
script, slug = sys.argv[1], sys.argv[2]
source = (HERE / script).read_text(encoding="utf8")
source = re.sub(
    r"__INLINE:([\w./-]+)__",
    lambda m: (HERE / m.group(1)).read_text(encoding="utf8").replace('"""', '\\"\\"\\"'),
    source,
)


def function(m):
    import ast

    path, name = m.group(1), m.group(2)
    text = (HERE / path).read_text(encoding="utf8")
    node = next(n for n in ast.parse(text).body if getattr(n, "name", None) == name)
    return ast.get_source_segment(text, node)


# A template declares "def name(...):  # __FUNC:path:name__" with a stub body; the whole stub is
# replaced by that function's source, so templates stay valid Python.
source = re.sub(
    r"^def \w+\(.*\):  # __FUNC:([\w./-]+):(\w+)__\n(?:    .*\n)+",
    lambda m: function(m) + "\n",
    source,
    flags=re.MULTILINE,
)
out = HERE.parents[1] / "work" / "kaggle" / slug
out.mkdir(parents=True, exist_ok=True)
(out / "main.py").write_text(source, encoding="utf8")
owner = sys.argv[3] if len(sys.argv) > 3 else "sujanshettigar"
(out / "kernel-metadata.json").write_text(
    json.dumps(
        {
            "id": f"{owner}/{slug}",
            "title": slug,
            "code_file": "main.py",
            "language": "python",
            "kernel_type": "script",
            "is_private": True,
            "enable_gpu": (sys.argv[4] if len(sys.argv) > 4 else "NvidiaTeslaT4") != "cpu",
            "enable_internet": True,
            "machine_shape": sys.argv[4] if len(sys.argv) > 4 else "NvidiaTeslaT4",
            "dataset_sources": ["uciml/iris"],
            "kernel_sources": [],
            "competition_sources": [],
        },
        indent=1,
    )
)
subprocess.run(["kaggle", "kernels", "push", "-p", str(out)], check=True)
