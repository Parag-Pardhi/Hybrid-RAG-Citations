"""Build data/corpus.jsonl from the docstrings of selected Python standard-library modules.

Source: the Python standard library documentation strings (PSF License). The snapshot is
committed so results are reproducible regardless of the Python version you run.
"""
import importlib
import inspect
import json
import sys
from pathlib import Path

MODULES = [
    "json", "re", "argparse", "datetime", "logging", "pathlib", "subprocess", "sqlite3", "collections",
    "itertools", "functools", "csv", "shutil", "tempfile", "urllib.parse", "hashlib", "random",
    "statistics", "heapq", "bisect", "textwrap", "string", "time", "math", "threading", "zipfile",
    "glob", "copy", "os.path", "fnmatch", "base64", "pprint", "enum", "dataclasses", "contextlib",
    "operator", "decimal", "fractions", "uuid", "secrets", "difflib", "shlex", "calendar", "zlib",
]

out = []
for name in MODULES:
    mod = importlib.import_module(name)
    for attr, obj in sorted(vars(mod).items()):
        if attr.startswith("_") or not (inspect.isfunction(obj) or inspect.isclass(obj)):
            continue
        if getattr(obj, "__module__", None) not in (name, name.split(".")[0], "posixpath", "genericpath", "_json", "builtins"):
            continue
        doc = inspect.getdoc(obj)
        if not doc or len(doc) < 80:
            continue
        out.append({"id": f"{name}.{attr}", "title": f"{name}.{attr}", "text": doc[:1200]})

path = Path(__file__).resolve().parent.parent / "data" / "corpus.jsonl"
path.write_text("\n".join(json.dumps(r) for r in out) + "\n", encoding="utf-8")
print(f"wrote {len(out)} passages from {len(MODULES)} modules (Python {sys.version.split()[0]})")
