"""Branch-Isolated Self-Development Workspace Engine (Stage 7C / 7C.1b).

Strict security guarantees:
- All git and unittest invocations use argument arrays with ``shell=False`` only.
- NEVER calls ``git push``, ``git reset --hard``, ``git checkout --force``, ``git merge``, or ``git tag``.
- NEVER modifies files on ``main``, ``master``, or detached ``HEAD`` — requires an active ``self-dev/<slug>`` branch.
- Single-source ``IMMUTABLE_SELF_DEV_PROTECTED`` guardrail list permanently blocks edits
  to security/privacy/governance/IO modules, credentials, runtime logs/data, and tests.
- Blocks repo root-level ``.py`` files and script/executable extensions (``.cmd``, ``.bat``, ``.ps1``, ``.exe``, ``.vbs``, ``.com``).
- Resolves ``git`` strictly from ``PATH`` excluding ``cwd`` and ``repo_root``.
- Runs ``unittest`` with ``-s -P`` and a minimal scrubbed environment (no secrets/tokens inherited).
"""

from __future__ import annotations

import difflib
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Any, Callable

_SLUG_RE = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
_TEST_MODULE_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*$")
_WIN32_RESERVED_NAMES: frozenset[str] = frozenset(
    {"CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$"}
    | {f"COM{i}" for i in range(1, 10)}
    | {f"LPT{i}" for i in range(1, 10)}
)

BLOCKED_SELF_DEV_EXTENSIONS: frozenset[str] = frozenset(
    {".cmd", ".bat", ".ps1", ".exe", ".vbs", ".com"}
)

# Single source of truth for all protected segments, directories, and exact files
IMMUTABLE_SELF_DEV_PROTECTED: tuple[str, ...] = (
    ".env*",
    ".victor",
    ".git/",
    "core/policy/",
    "core/self_dev/",
    "core/mail/",
    "core/rag/",
    "core/media/_io.py",
    "core/reflex/confirmation.py",
    "core/reflex/system_reflex.py",
    "core/events/ws_bridge.py",
    "core/llm/tools.py",
    "core/llm/brain.py",
    "core/llm/live_lookup.py",
    "core/llm/providers.py",
    "core/main.py",
    "logs/",
    "data/",
    "tests/",
)


def _derive_protected_rules(
    entries: tuple[str, ...],
) -> tuple[frozenset[str], tuple[tuple[str, ...], ...], tuple[tuple[str, ...], ...]]:
    """Derive segment-exact, dir-prefix, and exact-file rules directly from IMMUTABLE_SELF_DEV_PROTECTED."""
    segments: set[str] = set()
    dir_prefixes: list[tuple[str, ...]] = []
    exact_files: list[tuple[str, ...]] = []
    for raw in entries:
        norm = str(raw or "").strip().lower()
        if not norm or norm == ".env*":
            continue
        if norm.endswith("/"):
            parts = tuple(p for p in norm.rstrip("/").split("/") if p)
            if parts:
                dir_prefixes.append(parts)
                if len(parts) == 1 and parts[0].startswith("."):
                    segments.add(parts[0])
        elif "/" in norm:
            parts = tuple(p for p in norm.split("/") if p)
            if parts:
                exact_files.append(parts)
        else:
            segments.add(norm)
    return frozenset(segments), tuple(dir_prefixes), tuple(exact_files)


_PROTECTED_SEGMENTS, _PROTECTED_DIR_PREFIXES, _PROTECTED_EXACT_FILES = _derive_protected_rules(
    IMMUTABLE_SELF_DEV_PROTECTED
)
_FORBIDDEN_BRANCH_SLUGS: frozenset[str] = frozenset({"main", "master", "head", "origin", "all"})


def validate_branch_slug(raw_slug: str) -> tuple[bool, str, str]:
    """Validate a strict lowercase [a-z0-9-]+ slug for self-dev/<slug>."""
    slug = str(raw_slug or "").strip().lower()
    if not slug:
        return False, "", "Branch slug cannot be empty."
    if len(slug) > 48:
        return False, "", "Branch slug cannot exceed 48 characters."
    if slug in _FORBIDDEN_BRANCH_SLUGS or slug.startswith("self-dev"):
        return False, "", f"Branch slug '{slug}' is reserved."
    if not _SLUG_RE.fullmatch(slug):
        return False, "", "Branch slug must match lowercase [a-z0-9-]+ (no slashes, spaces, or special characters)."
    return True, slug, ""


def _check_parts_not_protected(lowered_parts: tuple[str, ...], *, norm_rel: str = "") -> str | None:
    if not lowered_parts:
        return "Target path cannot be empty."

    # Block repo root-level Python modules (e.g. json.py, unittest.py, sitecustomize.py)
    if len(lowered_parts) == 1 and lowered_parts[0].endswith(".py"):
        return f"Repository root-level Python file '{norm_rel or lowered_parts[0]}' is permanently blocked from self-dev modification."

    for seg in lowered_parts:
        if seg == ".env" or seg.startswith(".env.") or seg in _PROTECTED_SEGMENTS:
            return f"Protected path segment '{seg}' is permanently blocked from self-dev modification."
        if Path(seg).suffix.lower() in BLOCKED_SELF_DEV_EXTENSIONS:
            return f"Executable or script file extension in '{seg}' is permanently blocked from self-dev modification."

    for prefix in _PROTECTED_DIR_PREFIXES:
        if len(lowered_parts) >= len(prefix) and lowered_parts[: len(prefix)] == prefix:
            return f"Protected location '{'/'.join(prefix)}/' is permanently blocked from self-dev modification."

    for exact in _PROTECTED_EXACT_FILES:
        if lowered_parts == exact:
            return f"Protected guardrail file '{'/'.join(exact)}' is permanently blocked from self-dev modification."

    return None


def validate_self_dev_rel_path(rel_path: str, repo_root: Path) -> tuple[bool, str, Path | None, str]:
    """Validate that rel_path stays strictly inside repo_root and outside IMMUTABLE_SELF_DEV_PROTECTED."""
    raw = str(rel_path or "").strip()
    if not raw:
        return False, "", None, "Parameter 'rel_path' cannot be empty."
    if "\x00" in raw:
        return False, "", None, "Invalid NUL byte in rel_path."
    if ":" in raw or raw.startswith(("/", "\\")):
        return False, "", None, "Parameter 'rel_path' must be relative to the repository root (no absolute paths or drive letters)."

    slash_norm = raw.replace("\\", "/")
    raw_parts = [p for p in slash_norm.split("/") if p]
    if not raw_parts:
        return False, "", None, "Parameter 'rel_path' cannot point to repository root."

    cleaned_parts: list[str] = []
    for part in raw_parts:
        if part in (".", ".."):
            return False, "", None, f"Path traversal '{part}' is forbidden in rel_path."
        stripped = part.rstrip(". ")
        if not stripped:
            return False, "", None, f"Invalid empty/dot path segment '{part}'."
        stem = stripped.split(".", 1)[0].upper()
        if stem in _WIN32_RESERVED_NAMES or stripped.upper() in _WIN32_RESERVED_NAMES:
            return False, "", None, f"Win32 reserved device name '{part}' is permanently blocked."
        cleaned_parts.append(stripped)

    norm_rel = "/".join(cleaned_parts)
    lowered_parts = tuple(p.lower() for p in cleaned_parts)
    prot_err = _check_parts_not_protected(lowered_parts, norm_rel=norm_rel)
    if prot_err is not None:
        return False, "", None, prot_err

    real_root = Path(repo_root).expanduser().resolve(strict=False)
    resolved_target = (real_root.joinpath(*cleaned_parts)).resolve(strict=False)
    try:
        rel_resolved = resolved_target.relative_to(real_root)
    except ValueError:
        return False, "", None, "Target path escapes repository root."
    if resolved_target == real_root:
        return False, "", None, "Cannot overwrite repository root directory."

    res_lower = tuple(p.rstrip(". ").lower() for p in rel_resolved.parts)
    res_prot_err = _check_parts_not_protected(res_lower, norm_rel="/".join(rel_resolved.parts))
    if res_prot_err is not None:
        return False, "", None, res_prot_err

    return True, norm_rel, real_root.joinpath(*cleaned_parts), ""


def _parse_unittest_summary(output: str, returncode: int) -> dict[str, Any]:
    ran_match = re.search(r"Ran\s+(\d+)\s+tests?\s+in\s+([0-9.]+)s", output)
    tests_run = int(ran_match.group(1)) if ran_match else None
    duration_s = float(ran_match.group(2)) if ran_match else None
    tail = "\n".join(output.strip().splitlines()[-12:]) if output.strip() else ""
    return {
        "passed": returncode == 0,
        "returncode": returncode,
        "tests_run": tests_run,
        "duration_s": duration_s,
        "tail": tail,
    }


class SelfDevWorkspace:
    """Strict branch-isolated self-development workspace controller."""

    def __init__(
        self,
        repo_root: str | Path | None = None,
        *,
        run_fn: Callable[..., Any] | None = None,
        python_executable: str | None = None,
    ) -> None:
        default_root = Path(__file__).resolve().parents[2]
        self.repo_root = Path(repo_root or default_root).expanduser().resolve(strict=False)
        self._run = run_fn or subprocess.run
        self._python = python_executable or sys.executable

    def _resolve_safe_git(self) -> str | None:
        """Resolve git to an absolute binary strictly from PATH excluding cwd and repo_root."""
        from core.media._io import resolve_safe_executable

        return resolve_safe_executable("git", extra_excluded=(self.repo_root,))

    def _run_git(self, args: list[str], *, timeout_s: float = 15.0) -> tuple[bool, int, str, str]:
        git_bin = self._resolve_safe_git()
        if not git_bin:
            return False, -1, "", "git executable is not installed on PATH."
        try:
            proc = self._run(
                [git_bin, *args],
                cwd=str(self.repo_root),
                shell=False,
                capture_output=True,
                text=True,
                check=False,
                timeout=timeout_s,
            )
            return (
                True,
                int(getattr(proc, "returncode", 1)),
                str(getattr(proc, "stdout", "") or ""),
                str(getattr(proc, "stderr", "") or ""),
            )
        except Exception as exc:
            return False, -1, "", str(exc)

    def _build_scrubbed_test_env(self) -> dict[str, str]:
        """Minimal environment with secrets stripped for isolated unittest execution."""
        env: dict[str, str] = {"PYTHONPATH": str(self.repo_root)}
        for key in ("SYSTEMROOT", "PATH", "TEMP", "TMP"):
            val = os.environ.get(key)
            if val:
                env[key] = val
        return env

    def get_status(self) -> dict[str, Any]:
        """Inspect git branch, clean/dirty tree state, and self-dev branch isolation."""
        avail, rc, out, err = self._run_git(["rev-parse", "--abbrev-ref", "HEAD"])
        if not avail or rc != 0:
            return {
                "ok": False,
                "git_available": avail,
                "is_git_repo": False,
                "repo_root": str(self.repo_root),
                "branch": "",
                "detached_head": False,
                "on_self_dev_branch": False,
                "dirty": False,
                "dirty_files": [],
                "isolation_ready": False,
                "error": err.strip() or "Not a git repository.",
                "message": "Git repository unavailable for self-dev status.",
            }

        branch = out.strip()
        detached = branch == "HEAD" or not branch
        _, rc_st, out_st, _err_st = self._run_git(["status", "--porcelain"])
        dirty_lines = [line.rstrip("\r\n") for line in out_st.splitlines() if line.strip()] if rc_st == 0 else []
        on_self_dev = bool(not detached and branch.startswith("self-dev/"))
        return {
            "ok": True,
            "git_available": True,
            "is_git_repo": True,
            "repo_root": str(self.repo_root),
            "branch": branch,
            "detached_head": detached,
            "on_self_dev_branch": on_self_dev,
            "dirty": bool(dirty_lines),
            "dirty_files": dirty_lines[:30],
            "isolation_ready": on_self_dev or not dirty_lines,
            "message": (
                f"Branch '{branch}' ({'self-dev isolated' if on_self_dev else 'non-isolated'}); "
                f"working tree {'dirty' if dirty_lines else 'clean'}."
            ),
        }

    def prepare_branch(self, slug: str) -> dict[str, Any]:
        """Switch to or create a dedicated self-dev/<slug> branch when working tree is clean."""
        ok_slug, clean_slug, slug_err = validate_branch_slug(slug)
        if not ok_slug:
            return {"ok": False, "error": slug_err}

        target_branch = f"self-dev/{clean_slug}"
        status = self.get_status()
        if not status.get("ok"):
            return {"ok": False, "error": status.get("error") or "Git repository unavailable."}
        if status.get("dirty"):
            return {
                "ok": False,
                "error": "Working tree has uncommitted changes; commit or stash manually before creating a self-dev branch.",
            }

        if status.get("branch") == target_branch:
            return {
                "ok": True,
                "branch": target_branch,
                "created": False,
                "message": f"Already on branch '{target_branch}'.",
            }

        _, rc_exists, _, _ = self._run_git(["rev-parse", "--verify", "--quiet", f"refs/heads/{target_branch}"])
        if rc_exists == 0:
            _, rc_co, _out_co, err_co = self._run_git(["checkout", target_branch])
            created = False
        else:
            _, rc_co, _out_co, err_co = self._run_git(["checkout", "-b", target_branch])
            created = True

        if rc_co != 0:
            return {
                "ok": False,
                "error": err_co.strip() or f"Failed to switch to branch '{target_branch}'.",
            }

        return {
            "ok": True,
            "branch": target_branch,
            "created": created,
            "message": (
                f"Created and switched to '{target_branch}'."
                if created
                else f"Switched to existing branch '{target_branch}'."
            ),
        }

    def _verify_real_target_toctou(self, real_parent: Path, filename: str, real_root: Path) -> str | None:
        try:
            rel_real_target = (real_parent / filename).relative_to(real_root)
        except ValueError:
            return "Resolved target directory escaped repository root."
        real_parts = tuple(p.rstrip(". ").lower() for p in rel_real_target.parts)
        return _check_parts_not_protected(real_parts, norm_rel="/".join(rel_real_target.parts))

    def apply_patch(self, rel_path: str, content: str) -> dict[str, Any]:
        """Atomically write rel_path ONLY on an active self-dev/* branch and outside protected files."""
        ok_path, norm_rel, target_path, path_err = validate_self_dev_rel_path(rel_path, self.repo_root)
        if not ok_path or target_path is None:
            return {"ok": False, "policy_blocked": True, "error": path_err}

        status = self.get_status()
        if not status.get("ok"):
            return {"ok": False, "error": status.get("error") or "Git repository unavailable."}

        branch = str(status.get("branch") or "")
        if not status.get("on_self_dev_branch"):
            return {
                "ok": False,
                "policy_blocked": True,
                "branch": branch,
                "error": (
                    f"Self-dev edits are forbidden on branch '{branch or 'detached HEAD'}'. "
                    "Prepare and switch to a 'self-dev/<slug>' branch first."
                ),
            }

        # Verify no symlink along rel_path components up to repo_root
        real_root = self.repo_root.resolve(strict=True)
        probe = real_root
        for part in norm_rel.split("/"):
            probe = probe / part
            if probe.exists() and probe.is_symlink():
                return {"ok": False, "policy_blocked": True, "error": f"Symlinks are blocked in self-dev path '{norm_rel}'."}

        target_path.parent.mkdir(parents=True, exist_ok=True)
        real_parent = target_path.parent.resolve(strict=True)
        toctou_err = self._verify_real_target_toctou(real_parent, target_path.name, real_root)
        if toctou_err is not None:
            return {"ok": False, "policy_blocked": True, "error": toctou_err}

        old_text = ""
        created = not target_path.exists()
        if not created:
            if target_path.is_dir():
                return {"ok": False, "error": f"Target '{norm_rel}' is a directory."}
            old_text = target_path.read_text(encoding="utf-8", errors="replace")

        new_text = str(content or "")
        diff_lines = list(
            difflib.unified_diff(
                old_text.splitlines(keepends=True),
                new_text.splitlines(keepends=True),
                fromfile=f"a/{norm_rel}",
                tofile=f"b/{norm_rel}",
            )
        )
        diff_preview = "".join(diff_lines)
        if len(diff_preview) > 2000:
            diff_preview = f"{diff_preview[:1997].rstrip()}..."

        payload_bytes = new_text.encode("utf-8")
        tmp_path: str | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=str(real_parent),
                prefix=".victor_selfdev_",
                suffix=".tmp",
                delete=False,
            ) as fh:
                tmp_path = fh.name
                fh.write(payload_bytes)
                fh.flush()
                os.fsync(fh.fileno())

            # Re-verify real_parent protection AND active self-dev/* branch immediately before os.replace (TOCTOU fix)
            recheck_parent = target_path.parent.resolve(strict=True)
            recheck_err = self._verify_real_target_toctou(recheck_parent, target_path.name, real_root)
            if recheck_err is not None:
                return {"ok": False, "policy_blocked": True, "error": recheck_err}
            recheck_status = self.get_status()
            if not recheck_status.get("ok") or not recheck_status.get("on_self_dev_branch"):
                return {
                    "ok": False,
                    "policy_blocked": True,
                    "branch": str(recheck_status.get("branch") or ""),
                    "error": "Active branch left self-dev/* before atomic replace; write aborted cleanly.",
                }
            if target_path.exists() and target_path.is_symlink():
                return {"ok": False, "policy_blocked": True, "error": f"Refusing to overwrite symlink '{norm_rel}'."}

            os.replace(tmp_path, str(recheck_parent / target_path.name))
            tmp_path = None
        finally:
            if tmp_path is not None:
                try:
                    os.unlink(tmp_path)
                except OSError:
                    pass

        return {
            "ok": True,
            "branch": branch,
            "rel_path": norm_rel,
            "created": created,
            "bytes_written": len(payload_bytes),
            "diff_preview": diff_preview,
            "message": f"Patched '{norm_rel}' atomically on branch '{branch}' ({len(payload_bytes)} B).",
        }

    def run_tests(self, test_module: str = "", *, timeout_s: float = 60.0) -> dict[str, Any]:
        """Run stdlib unittest safely with -s -P, shell=False, and scrubbed environment inside repo_root."""
        clean_mod = str(test_module or "").strip()
        if clean_mod:
            if not _TEST_MODULE_RE.fullmatch(clean_mod):
                return {"ok": False, "error": f"Invalid unittest module specifier '{clean_mod}'."}
            cmd = [self._python, "-s", "-P", "-m", "unittest", clean_mod, "-v"]
        else:
            cmd = [self._python, "-s", "-P", "-m", "unittest", "discover", "-s", "tests", "-v"]

        try:
            proc = self._run(
                cmd,
                cwd=str(self.repo_root),
                env=self._build_scrubbed_test_env(),
                shell=False,
                capture_output=True,
                text=True,
                check=False,
                timeout=max(5.0, float(timeout_s)),
            )
        except Exception as exc:
            return {"ok": False, "passed": False, "error": str(exc)}

        stdout = str(getattr(proc, "stdout", "") or "")
        stderr = str(getattr(proc, "stderr", "") or "")
        combined = f"{stdout}\n{stderr}".strip()
        rc = int(getattr(proc, "returncode", 1))
        summary = _parse_unittest_summary(combined, rc)
        return {
            "ok": rc == 0,
            "module": clean_mod or "discover:tests",
            **summary,
            "message": (
                f"Tests passed ({summary['tests_run']} test(s))."
                if rc == 0 and summary["tests_run"] is not None
                else ("Tests passed." if rc == 0 else f"Tests failed cleanly (rc={rc}).")
            ),
        }
