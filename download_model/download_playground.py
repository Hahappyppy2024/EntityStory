from __future__ import annotations

# Download the complete local Diffusers layout required by
# LocalPlaygroundManager. --save-dir is the parent model directory.

import argparse
from pathlib import Path

from huggingface_hub import snapshot_download


MODEL_REPOS = {
    "v2.5": "playgroundai/playground-v2.5-1024px-aesthetic",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download Playground v2/v2.5 from ModelScope for AutoDL."
    )
    parser.add_argument(
        "--version",
        choices=sorted(MODEL_REPOS),
        default="v2.5",
        help="Playground model version. Default: v2.5.",
    )
    parser.add_argument(
        "--repo-id",
        default=None,
        help="Optional Hugging Face model repository ID.",
    )
    parser.add_argument(
        "--save-dir",
        type=Path,
        default=Path("models"),
        help="Directory used to store downloaded models.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    model_id = args.repo_id or MODEL_REPOS[args.version]
    local_model_dir = args.save_dir / "playground_v2_5"
    local_model_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print(f"[Download] Playground {args.version} - 1024px aesthetic")
    print(f"[Model]    {model_id}")
    print(f"[Save to] {local_model_dir}")
    print("=" * 70)

    model_dir = snapshot_download(
        repo_id=model_id,
        local_dir=str(local_model_dir),
        local_dir_use_symlinks=False,
        allow_patterns=[
            "model_index.json",
            "scheduler/*",
            "tokenizer/*",
            "tokenizer_2/*",
            "text_encoder/*",
            "text_encoder_2/*",
            "unet/*",
            "vae/*",
            "*.json",
            "*.safetensors",
        ],
        ignore_patterns=[
            "*.bin",
            "*.ckpt",
            "*.pt",
            "*.pth",
            "*.onnx",
            "*.msgpack",
            "*.h5",
            ".git/*",
        ],
    )

    print()
    print("=" * 70)
    print("[Success] Playground download completed.")
    print(f"[Model path] {model_dir}")
    print("=" * 70)


if __name__ == "__main__":
    main()
