"""Shared atomic-write and symlink-safe path helpers for core.media (Stage 7B-3)."""

from __future__ import annotations

import os
from pathlib import Path
import shutil
import tempfile


def resolve_safe_executable(
    binary_name: str,
    *,
    override: str | Path | None = None,
    extra_excluded: tuple[Path, ...] = (),
) -> str | None:
    """Resolve an executable strictly from PATH directories excluding cwd and extra_excluded."""
    if override is not None:
        return str(override)
    excluded = {Path.cwd().resolve(strict=False)}
    for p in extra_excluded:
        try:
            excluded.add(Path(p).expanduser().resolve(strict=False))
        except Exception:
            pass

    raw_path = os.environ.get("PATH", "")
    safe_dirs: list[str] = []
    for entry in raw_path.split(os.pathsep):
        cleaned = entry.strip()
        if not cleaned or cleaned == ".":
            continue
        try:
            if Path(cleaned).expanduser().resolve(strict=False) in excluded:
                continue
        except Exception:
            continue
        safe_dirs.append(cleaned)
    if not safe_dirs:
        return None

    found = shutil.which(binary_name, path=os.pathsep.join(safe_dirs))
    if not found:
        return None

    try:
        found_resolved = Path(found).resolve(strict=False)
        if found_resolved.parent not in excluded:
            return str(found_resolved)
    except Exception:
        return found

    # On Windows, shutil.which() prepends os.curdir even when path= is specified; fall back to scanning safe_dirs directly
    exts = (
        [e.strip() for e in os.environ.get("PATHEXT", ".EXE;.CMD;.BAT;.COM").split(os.pathsep) if e.strip()]
        if os.name == "nt"
        else [""]
    )
    if "" not in exts:
        exts = ["", *exts]
    for dir_str in safe_dirs:
        dir_p = Path(dir_str)
        for ext in exts:
            cand = dir_p / f"{binary_name}{ext}"
            try:
                if cand.is_file():
                    cand_resolved = cand.resolve(strict=False)
                    if cand_resolved.parent not in excluded and (os.name == "nt" or os.access(cand_resolved, os.X_OK)):
                        return str(cand_resolved)
            except OSError:
                continue
    return None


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
