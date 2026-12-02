"""Explicit downloader for the project's small local language-model preset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

MODEL_ID = "HuggingFaceTB/SmolLM2-135M-Instruct"
MODEL_REVISION = "12fd25f77366fa6b3b4b768ec3050bf629380bac"
DEFAULT_MODEL_DIRECTORY = (
    Path.home() / ".cache" / "brna" / "models" / "smollm2-135m-instruct"
)
MODEL_FILES = (
    "README.md",
    "config.json",
    "generation_config.json",
    "model.safetensors",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "vocab.json",
    "merges.txt",
    "added_tokens.json",
)


def download_default_model(
    output_directory: str | Path = DEFAULT_MODEL_DIRECTORY,
) -> Path:
    """Download only the pinned model and tokenizer files to a local directory."""
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise RuntimeError(
            "Model downloads require the optional Hugging Face dependency; "
            "install with `pip install -e '.[llm]'`."
        ) from exc

    destination = Path(output_directory).expanduser().resolve()
    destination.mkdir(parents=True, exist_ok=True)
    downloaded = snapshot_download(
        repo_id=MODEL_ID,
        revision=MODEL_REVISION,
        local_dir=str(destination),
        allow_patterns=list(MODEL_FILES),
    )
    return Path(downloaded).resolve()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Download the pinned BRNA SmolLM2-135M-Instruct model locally."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_MODEL_DIRECTORY,
        help=f"model directory (default: {DEFAULT_MODEL_DIRECTORY})",
    )
    args = parser.parse_args()
    path = download_default_model(args.output)
    print(
        json.dumps(
            {
                "model_id": MODEL_ID,
                "revision": MODEL_REVISION,
                "directory": str(path),
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
