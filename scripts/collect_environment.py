from __future__ import annotations

"""Record software and hardware metadata alongside an experiment."""

import argparse
import importlib.metadata
import json
import platform
import subprocess
import sys
from pathlib import Path
from typing import Any


PACKAGES = (
    "accelerate",
    "diffusers",
    "huggingface-hub",
    "ollama",
    "openai",
    "Pillow",
    "python-dotenv",
    "requests",
    "safetensors",
    "torch",
    "torchvision",
    "transformers",
)


def _package_versions() -> dict[str, str]:
    versions: dict[str, str] = {}
    for name in PACKAGES:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = "not installed"
    return versions


def _nvidia_smi() -> str:
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,driver_version",
                "--format=csv,noheader",
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=15,
        )
        return result.stdout.strip()
    except (FileNotFoundError, subprocess.SubprocessError):
        return "unavailable"


def collect() -> dict[str, Any]:
    return {
        "python": sys.version,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "packages": _package_versions(),
        "nvidia_smi": _nvidia_smi(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("environment_report.json"),
    )
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(collect(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"Saved environment report: {args.output.resolve()}")


if __name__ == "__main__":
    main()
