"""Checkpoints by path or by Hugging Face Hub repo id.

``nanoserve serve Qwen/Qwen2.5-0.5B-Instruct`` downloads the checkpoint once
into the standard Hugging Face cache (``HF_HOME``) and reuses it afterwards;
a local directory is used as it is.
"""

from __future__ import annotations

import re
from pathlib import Path

__all__ = ["ALLOW_PATTERNS", "is_repo_id", "resolve_model"]

#: What a checkpoint needs: config, weights, tokenizer, chat template.
ALLOW_PATTERNS = ["*.json", "*.safetensors", "*.jinja", "*.txt", "*.model"]

_REPO_ID = re.compile(r"[A-Za-z0-9][\w.-]{0,95}/[\w.-]{1,96}")


def is_repo_id(name: str) -> bool:
    return bool(_REPO_ID.fullmatch(name)) and ".." not in name and not name.endswith(".")


def resolve_model(name: str | Path, revision: str | None = None) -> Path:
    """A checkpoint directory for *name*: a local path, or a Hub repo downloaded on first use."""
    path = Path(name).expanduser()
    if path.is_dir():
        return path
    text = str(name)
    if not is_repo_id(text):
        raise FileNotFoundError(
            f"{text!r} is neither a checkpoint directory nor a Hugging Face repo id "
            "such as 'Qwen/Qwen2.5-0.5B-Instruct'"
        )
    try:
        from huggingface_hub import snapshot_download
        from huggingface_hub.errors import (
            HfHubHTTPError,
            HFValidationError,
            LocalEntryNotFoundError,
        )
    except ImportError:  # pragma: no cover - huggingface_hub is a dependency
        raise FileNotFoundError(
            f"{text!r} is not a directory, and huggingface_hub is not installed to download it"
        ) from None
    try:
        return Path(snapshot_download(text, revision=revision, allow_patterns=ALLOW_PATTERNS))
    except (HfHubHTTPError, HFValidationError, LocalEntryNotFoundError) as exc:
        raise FileNotFoundError(
            f"{text!r} is not a local directory, and it could not be fetched from the "
            f"Hugging Face Hub: {exc}"
        ) from None
