"""Pinned, hash-checked model weights, cached as safetensors.

The chord, beat and vocal models are only published as PyTorch pickles, a
format that can execute code when loaded. Each one is therefore pinned to an
exact file (URL + SHA-256) and handled the same way on first use: download,
refuse it unless the hash matches, unpickle once in PyTorch's restricted
``weights_only`` mode, convert to ``safetensors`` (pure tensor data) and delete
the pickle. Later runs only ever load the safetensors file.
"""

from __future__ import annotations

import hashlib
import os
import ssl
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Older torch.load(weights_only=True) could be bypassed (CVE-2025-32434).
MIN_TORCH_FOR_PICKLE = (2, 6)
DOWNLOAD_TIMEOUT_SECONDS = 60

_REPO_ROOT = Path(__file__).resolve().parent.parent


@dataclass(frozen=True)
class PinnedWeights:
    """A published checkpoint, pinned to one exact file."""

    label: str
    url: str
    sha256: str
    filename: str  # name of the converted safetensors file in the cache
    size_mb: int
    # Picks the tensors to keep out of the raw checkpoint (default: all of it).
    extract: Callable[[Any], dict[str, Any]] | None = None


def get_model_cache_dir() -> Path:
    """Return the in-repo model cache directory, creating it if needed."""
    cache_dir = _REPO_ROOT / ".cache" / "models"
    cache_dir.mkdir(parents=True, exist_ok=True)
    return cache_dir


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _require_safe_pickle_loader() -> None:
    import torch

    version = tuple(int(p) for p in torch.__version__.split("+")[0].split(".")[:2])
    if version < MIN_TORCH_FOR_PICKLE:
        raise RuntimeError(
            f"Converting a model checkpoint needs PyTorch >= "
            f"{'.'.join(map(str, MIN_TORCH_FOR_PICKLE))} (found {torch.__version__}); "
            "older weights_only loaders are bypassable (CVE-2025-32434)."
        )


def convert_checkpoint_to_safetensors(
    ckpt_path: Path,
    out_path: Path,
    expected_sha256: str,
    extract: Callable[[Any], dict[str, Any]] | None = None,
) -> None:
    """Convert a pickled checkpoint to safetensors, refusing anything but tensors.

    The file must match ``expected_sha256`` before it is unpickled, and it is
    unpickled only with ``weights_only=True``, which rejects any pickle that
    references code. The result is written atomically.
    """
    import torch
    from safetensors.torch import save_file

    actual = _sha256(ckpt_path)
    if actual != expected_sha256:
        raise ValueError(
            f"Checksum mismatch for {ckpt_path.name}: expected {expected_sha256}, "
            f"got {actual}. The file was not loaded; a corrupted or altered "
            "download is discarded, so re-running retries it."
        )
    _require_safe_pickle_loader()
    state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if extract is not None:
        state = extract(state)
    if not isinstance(state, dict) or not all(
        isinstance(k, str) and torch.is_tensor(v) for k, v in state.items()
    ):
        raise ValueError(f"{ckpt_path.name} is not a plain tensor state dict")

    tmp_path = out_path.with_suffix(f"{out_path.suffix}.{os.getpid()}.part")
    # Layers can share one tensor (e.g. rotary tables); safetensors stores each
    # key separately, so give every entry its own copy.
    save_file({k: v.detach().clone().contiguous() for k, v in state.items()}, str(tmp_path))
    os.replace(tmp_path, out_path)


def _ssl_context() -> ssl.SSLContext:
    # python.org builds on macOS ship without root certificates.
    try:
        import certifi
    except ImportError:
        return ssl.create_default_context()
    return ssl.create_default_context(cafile=certifi.where())


def _download(url: str, dest: Path) -> None:
    tmp_path = dest.with_suffix(f"{dest.suffix}.{os.getpid()}.part")
    try:
        with (
            urllib.request.urlopen(
                url, timeout=DOWNLOAD_TIMEOUT_SECONDS, context=_ssl_context()
            ) as response,
            open(tmp_path, "wb") as f,
        ):
            for block in iter(lambda: response.read(1 << 20), b""):
                f.write(block)
        os.replace(tmp_path, dest)
    finally:
        tmp_path.unlink(missing_ok=True)


def ensure_weights(spec: PinnedWeights, verbose: bool = False) -> Path:
    """Return the cached safetensors for ``spec``, downloading and converting once."""
    cache_dir = get_model_cache_dir()
    weights_path = cache_dir / spec.filename
    if weights_path.exists():
        return weights_path

    ckpt_path = cache_dir / f"{Path(spec.filename).stem}.{os.getpid()}.ckpt"
    if verbose:
        print(f"Downloading {spec.label} (~{spec.size_mb} MB, one time)...")
    _download(spec.url, ckpt_path)
    try:
        if verbose:
            print("Verifying checksum and converting to safetensors...")
        convert_checkpoint_to_safetensors(ckpt_path, weights_path, spec.sha256, spec.extract)
    finally:
        ckpt_path.unlink(missing_ok=True)
    return weights_path
