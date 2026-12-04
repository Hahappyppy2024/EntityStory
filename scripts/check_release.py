"""Audit Git-indexed release files; local ignored data and backups are excluded."""
from __future__ import annotations
import argparse
from pathlib import Path
import re
import subprocess


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("."))
    args = parser.parse_args()
    root = args.root.resolve()
    names = subprocess.check_output(["git", "-C", str(root), "ls-files", "-z"]).decode().split("\0")
    patterns = [
        re.compile(rb"\bsk-[A-Za-z0-9_-]{16,}"),
        re.compile(rb"\bgh[pousr]_[A-Za-z0-9_]{20,}"),
        re.compile(rb"\bgithub_pat_[A-Za-z0-9_]{20,}"),
        re.compile(rb"-----BEGIN (?:RSA |OPENSSH |EC )?PRIVATE KEY-----"),
    ]
    failures = []
    checked = 0
    for name in filter(None, names):
        checked += 1
        path = root / name
        if any(part in {".env", ".local_originals", "__pycache__", ".ipynb_checkpoints"} for part in Path(name).parts):
            failures.append(f"Forbidden tracked artifact: {name}")
        if path.stat().st_size >= 100 * 1024 * 1024:
            failures.append(f"Exceeds GitHub file limit: {name}")
        if path.suffix.lower() in {".py", ".md", ".txt", ".yml", ".yaml", ".json", ".example"}:
            if any(pattern.search(path.read_bytes()) for pattern in patterns):
                failures.append(f"Possible credential: {name}")
    if not checked:
        raise SystemExit("No indexed files; run git add before auditing.")
    if failures:
        raise SystemExit("\n".join(failures))
    print(f"Release check passed: {checked} tracked files (heuristic secret and artifact checks).")


if __name__ == "__main__":
    main()
