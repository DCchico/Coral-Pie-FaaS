#!/usr/bin/env python3
"""Copy the selected Track application into the Docker build context.

The context's function/ directory is not a second source. Runtime Python is
copied from in-camera/. Tests stay in the source tree. JPEG inputs, the
watchdog wrapper, Dockerfiles and requirement pins stay in the context and
are inventoried separately.
"""

from __future__ import annotations

import hashlib
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAIRS = (
    ("control", "in_camera_func_control_centric"),
    ("mem", "in_camera_func_mem_share"),
)
SKIP_NAMES = {
    "frame_identity_test.py",
    "initialization_test.py",
    "handler_test.py",
    "test_gremlin_source.py",
    "test_remote_mode.py",
    "validate_handler.py",
    "max_age_test.py",
}
KEEP_CONTEXT = {"requirements.txt", "tox.ini", "__init__.py"}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def runtime_files(source: Path) -> dict[str, Path]:
    found = {}
    for path in source.rglob("*.py"):
        if "__pycache__" in path.parts or "template" in path.parts:
            continue
        if path.name in SKIP_NAMES or path.name.startswith("test_"):
            continue
        found[str(path.relative_to(source))] = path
    return found


def sync_one(name: str, package: str) -> dict:
    source = ROOT / package / "in-camera"
    context = ROOT / package / "build" / "in-camera" / "function"
    selected = runtime_files(source)
    copied = []
    for rel, path in sorted(selected.items()):
        dest = context / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dest)
        copied.append(rel)
    removed = []
    for path in context.rglob("*.py"):
        if "__pycache__" in path.parts:
            continue
        rel = str(path.relative_to(context))
        if rel not in selected and path.name not in KEEP_CONTEXT:
            path.unlink()
            removed.append(rel)
    return {"role": name, "copied": copied, "removed_stale_python": removed}


def main() -> int:
    report = [sync_one(name, package) for name, package in PAIRS]
    mismatches = []
    for name, package in PAIRS:
        source = ROOT / package / "in-camera"
        context = ROOT / package / "build" / "in-camera" / "function"
        for rel, path in runtime_files(source).items():
            dest = context / rel
            if sha256(path) != sha256(dest):
                mismatches.append(f"{name}:{rel}")
    if mismatches:
        print("context drift", mismatches, file=sys.stderr)
        return 1
    for item in report:
        print(item["role"], "copied", len(item["copied"]), "removed", item["removed_stale_python"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
