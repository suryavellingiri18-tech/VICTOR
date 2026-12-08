"""Shared atomic-write and symlink-safe path helpers for core.media (Stage 7B-3)."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile


def ensure_safe_existing_input(input_path: str | Path) -> Path:
    """Resolve an existing input file strictly, rejecting symlinks and non-files."""
    p = Path(input_path)
    if p.is_symlink():
        raise PermissionError(f"Symlink input blocked: {p}")
    if not p.exists():
        raise FileNotFoundError(f"Input file not found: {p}")
    real = p.resolve(strict=True)
    if real.is_symlink() or not real.is_file():
        raise PermissionError(f"Invalid or symlinked input file: {p}")
    return real


def ensure_safe_output_target(output_path: str | Path) -> Path:
    """Validate destination path and parent directory (creating parent cleanly, rejecting symlinks)."""
    p = Path(output_path)
    if p.is_symlink():
        raise PermissionError(f"Symlink output target blocked: {p}")
    if p.parent.is_symlink():
        raise PermissionError(f"Symlink parent directory blocked: {p.parent}")
    p.parent.mkdir(parents=True, exist_ok=True)
    real_parent = p.parent.resolve(strict=True)
    if real_parent.is_symlink() or not real_parent.is_dir():
        raise PermissionError(f"Invalid output parent directory: {p.parent}")
    return real_parent / p.name


def atomic_write_bytes(output_path: str | Path, payload: bytes) -> Path:
    """Atomically write bytes via NamedTemporaryFile + fsync + os.replace."""
    target = ensure_safe_output_target(output_path)
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=str(target.parent),
            prefix=".victor_media_",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = fh.name
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        if target.exists() and target.is_symlink():
            raise PermissionError(f"Refusing to replace symlink target: {target}")
        os.replace(tmp_path, str(target))
        tmp_path = None
        return target
    finally:
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
