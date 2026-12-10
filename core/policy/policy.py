"""Declarative Policy Profile & Deterministic Security Gate (Stage 7A)."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import re
from typing import Any, Mapping, Sequence

TIER_READ_ONLY = "read_only"
TIER_CONFIRM = "confirm"
TIER_BLOCKED = "blocked"
VALID_TIERS = frozenset({TIER_READ_ONLY, TIER_CONFIRM, TIER_BLOCKED})

# Immutable safety floor: overrides can NEVER unblock arbitrary shell execution or protected repo paths.
IMMUTABLE_BLOCKED_TOOLS: frozenset[str] = frozenset(
    {
        "shell_exec",
        "run_shell",
        "run_command",
        "powershell_exec",
        "cmd_exec",
        "bash",
        "sh",
        "subprocess",
        "exec_code",
        "eval_code",
    }
)

IMMUTABLE_PROTECTED_PREFIXES: tuple[tuple[str, ...], ...] = (
    ("core", "policy"),
    ("logs",),
    ("tests",),
)

DEFAULT_READ_ONLY_TOOLS: frozenset[str] = frozenset(
    {
        "get_time",
        "get_date",
        "get_system_status",
        "evaluate_math",
        "list_windows",
        "focus_window",
        "minimize_window",
        "maximize_window",
        "restore_window",
        "snap_window",
        "adjust_volume",
        "mute_audio",
        "media_control",
        "file_read",
        "file_list",
        "search_local_docs",
        "inspect_path",
        "media_inspect",
        "self_dev_status",
    }
)

DEFAULT_CONFIRM_TOOLS: frozenset[str] = frozenset(
    {
        "system.lock",
        "lock_workstation",
        "quick_action:lock",
        "window.close",
        "file_write",
        "file_move",
        "file_delete",
        "memory_clear",
        "memory_delete",
        "task_delete",
        "image_edit",
        "image_vectorize",
        "video_edit",
        "video_transcribe",
        "self_dev_prepare_branch",
        "self_dev_apply_patch",
        "self_dev_run_tests",
    }
)
IMMUTABLE_CONFIRM_TOOLS: frozenset[str] = frozenset(
    {
        "self_dev_prepare_branch",
        "self_dev_apply_patch",
        "self_dev_run_tests",
    }
)

DEFAULT_SAFE_APPS: frozenset[str] = frozenset(
    {
        "chrome",
        "brave",
        "vscode",
        "notepad",
        "calculator",
        "explorer",
        "settings",
    }
)

DEFAULT_CONFIRM_APPS: frozenset[str] = frozenset(
    {
        "powershell",
        "terminal",
    }
)
IMMUTABLE_CONFIRM_APPS: frozenset[str] = DEFAULT_CONFIRM_APPS

_WIN32_RESERVED_NAMES: frozenset[str] = frozenset(
    {"CON", "PRN", "AUX", "NUL", "CONIN$", "CONOUT$"}
    | {f"COM{i}" for i in range(1, 10)}
    | {f"LPT{i}" for i in range(1, 10)}
)

_APP_ALIASES: dict[str, str] = {
    "chrome": "chrome",
    "google chrome": "chrome",
    "brave": "brave",
    "brave browser": "brave",
    "vscode": "vscode",
    "vs code": "vscode",
    "visual studio code": "vscode",
    "code": "vscode",
    "notepad": "notepad",
    "calculator": "calculator",
    "calc": "calculator",
    "terminal": "terminal",
    "windows terminal": "terminal",
    "wt": "terminal",
    "powershell": "powershell",
    "windows powershell": "powershell",
    "explorer": "explorer",
    "files": "explorer",
    "file explorer": "explorer",
    "settings": "settings",
    "windows settings": "settings",
}

_PATH_INSPECT_TOOLS = frozenset({"file_read", "file_list", "inspect_path", "media_inspect"})
_PATH_MUTATE_TOOLS = frozenset(
    {
        "file_write",
        "file_move",
        "file_delete",
        "image_edit",
        "image_vectorize",
        "video_edit",
        "video_transcribe",
    }
)
_PATH_ARG_KEYS = (
    "path",
    "file_path",
    "target_path",
    "input_path",
    "output_path",
    "source",
    "src",
    "destination",
    "dest",
)


def default_allowed_user_dirs(home_dir: Path | None = None) -> tuple[Path, ...]:
    """Return canonical safe user directories for file tools."""
    base = (home_dir or Path.home()).expanduser().resolve(strict=False)
    candidates = ("Documents", "Desktop", "Downloads", "Pictures", "Videos")
    return tuple((base / name).resolve(strict=False) for name in candidates)


def default_repo_root() -> Path:
    """Return repository root inferred from core/policy/policy.py."""
    return Path(__file__).resolve().parents[2]


def _canonical_app_name(raw_app: str) -> str | None:
    cleaned = re.sub(r"\s+", " ", (raw_app or "").strip().lower())
    if cleaned.startswith("the "):
        cleaned = cleaned[4:].strip()
    return _APP_ALIASES.get(cleaned)


def _is_subpath(child: Path, parent: Path) -> bool:
    try:
        return child.is_relative_to(parent)
    except AttributeError:  # pragma: no cover
        try:
            child.relative_to(parent)
            return True
        except ValueError:
            return False


def _sanitize_and_validate_raw_path(raw_path: str) -> tuple[bool, Path | None, list[str], str]:
    """Validate Win32 path hygiene (namespace prefixes, ADS, reserved devices, trailing dot/space)."""
    text = str(raw_path or "").strip()
    if not text:
        return False, None, [], "Path argument cannot be empty."
    if "\x00" in text:
        return False, None, [], "Path contains invalid NUL byte."

    slash_norm = text.replace("\\", "/")
    if slash_norm.startswith("//?/") or slash_norm.startswith("//./") or slash_norm in ("//?", "//."):
        return False, None, [], f"Win32 device namespace prefix in '{text}' is permanently blocked."

    # Reject any ':' outside a single Windows drive-letter prefix (blocks NTFS ADS such as ::$DATA)
    colon_idx = text.find(":")
    if colon_idx != -1:
        if colon_idx != 1 or not text[0].isalpha():
            return False, None, [], f"NTFS Alternate Data Stream or invalid colon in '{text}' is permanently blocked."
        if ":" in text[2:]:
            return False, None, [], f"NTFS Alternate Data Stream in '{text}' is permanently blocked."
        if len(text) == 2 or text[2] not in ("/", "\\"):
            return False, None, [], f"Drive-relative Windows path '{text}' is not allowed."

    # Extract drive / UNC / root prefix cleanly before normalizing segments
    drive_prefix = ""
    rest = slash_norm
    if len(rest) >= 2 and rest[0].isalpha() and rest[1] == ":":
        drive_prefix = rest[:2] + "/"
        rest = rest[2:].lstrip("/")
    elif rest.startswith("//"):
        return False, None, [], f"UNC network path '{text}' is permanently blocked."
    elif rest.startswith("/"):
        drive_prefix = "/"
        rest = rest.lstrip("/")

    cleaned_segments: list[str] = []
    for raw_seg in rest.split("/"):
        if not raw_seg or raw_seg == ".":
            continue
        if raw_seg == "..":
            cleaned_segments.append("..")
            continue
        stripped = raw_seg.rstrip(". ")
        if not stripped:
            return False, None, [], f"Invalid dot/space-only path segment '{raw_seg}' is blocked."
        device_stem = stripped.split(".", 1)[0].upper()
        if device_stem in _WIN32_RESERVED_NAMES:
            return False, None, [], f"Win32 reserved device name '{raw_seg}' is permanently blocked."
        cleaned_segments.append(stripped)

    if drive_prefix:
        rebuilt = Path(drive_prefix, *cleaned_segments)
    else:
        rebuilt = Path(*cleaned_segments) if cleaned_segments else Path(".")

    expanded = rebuilt.expanduser()
    resolved = (Path.cwd() / expanded).resolve(strict=False) if not expanded.is_absolute() else expanded.resolve(strict=False)
    return True, resolved, [s.lower() for s in cleaned_segments], ""


def _matches_immutable_protected_pattern(
    raw_path: str,
    sanitized_segments: list[str],
    resolved_path: Path,
    repo_root: Path,
) -> str | None:
    """Return a denial reason if sanitized or resolved path touches any immutable protected location."""
    res_parts = [p.rstrip(". ").lower() for p in resolved_path.parts]

    # 1. Any .env / .env.* or .victor directory/file is blocked EVERYWHERE
    for parts in (sanitized_segments, res_parts):
        for seg in parts:
            if seg == ".env" or seg.startswith(".env."):
                return f"Protected environment file '{raw_path}' is permanently blocked."
            if seg == ".victor":
                return f"Protected VICTOR credential directory '{raw_path}' is permanently blocked."

    # 2. User-home .victor config/credentials and repo-scoped protected directories
    protected_roots = (
        (Path.home() / ".victor", "~/.victor/"),
        (repo_root / ".env", ".env"),
        (repo_root / "core" / "policy", "core/policy/"),
        (repo_root / "logs", "logs/"),
        (repo_root / "tests", "tests/"),
        (repo_root / "data", "data/"),
    )
    for prot_path, label in protected_roots:
        if _is_subpath(resolved_path, prot_path.resolve(strict=False)):
            return f"Protected location '{label}' is permanently blocked."

    return None


@dataclass(frozen=True)
class PolicyProfile:
    """Declarative configuration specifying allowed apps, directories, and tool tiers."""

    allowed_dirs: tuple[Path, ...] = field(default_factory=default_allowed_user_dirs)
    safe_apps: frozenset[str] = DEFAULT_SAFE_APPS
    confirm_apps: frozenset[str] = DEFAULT_CONFIRM_APPS
    read_only_tools: frozenset[str] = DEFAULT_READ_ONLY_TOOLS
    confirm_tools: frozenset[str] = DEFAULT_CONFIRM_TOOLS
    blocked_tools: frozenset[str] = IMMUTABLE_BLOCKED_TOOLS
    repo_root: Path = field(default_factory=default_repo_root)
    audit_log_path: Path = Path("logs") / "audit.log"

    def __post_init__(self) -> None:
        # Enforce immutable safety floor even if directly instantiated with custom overrides
        canon_dirs = tuple(Path(p).expanduser().resolve(strict=False) for p in self.allowed_dirs)
        object.__setattr__(self, "allowed_dirs", canon_dirs)
        object.__setattr__(self, "repo_root", Path(self.repo_root).expanduser().resolve(strict=False))
        object.__setattr__(self, "audit_log_path", Path(self.audit_log_path))

        forced_blocked = frozenset(self.blocked_tools) | IMMUTABLE_BLOCKED_TOOLS
        object.__setattr__(self, "blocked_tools", forced_blocked)
        forced_confirm = (frozenset(self.confirm_tools) | IMMUTABLE_CONFIRM_TOOLS) - forced_blocked
        object.__setattr__(
            self,
            "read_only_tools",
            frozenset(self.read_only_tools) - forced_blocked - forced_confirm,
        )
        object.__setattr__(
            self,
            "confirm_tools",
            forced_confirm,
        )
        # Immutable confirm floor: powershell/terminal always require confirmation and cannot move into safe_apps
        clean_confirm_apps = (
            frozenset(str(a).strip().lower() for a in self.confirm_apps if str(a).strip())
            | IMMUTABLE_CONFIRM_APPS
        ) - forced_blocked
        clean_safe_apps = (
            frozenset(str(a).strip().lower() for a in self.safe_apps if str(a).strip())
            - clean_confirm_apps
            - forced_blocked
        )
        object.__setattr__(self, "confirm_apps", clean_confirm_apps)
        object.__setattr__(self, "safe_apps", clean_safe_apps)

    @classmethod
    def from_config(
        cls,
        config: Mapping[str, Any] | str | Path | None = None,
        *,
        repo_root: Path | None = None,
    ) -> PolicyProfile:
        """Build a PolicyProfile from a dict, JSON string, file path, or VICTOR_POLICY_CONFIG env var."""
        raw_dict: dict[str, Any] = {}
        source = config if config is not None else os.environ.get("VICTOR_POLICY_CONFIG", "").strip()
        if isinstance(source, Mapping):
            raw_dict = dict(source)
        elif isinstance(source, Path) or (isinstance(source, str) and source):
            text = str(source).strip()
            if text.startswith("{"):
                parsed = json.loads(text)
                if isinstance(parsed, dict):
                    raw_dict = parsed
            else:
                cfg_path = Path(text).expanduser()
                if cfg_path.is_file():
                    parsed = json.loads(cfg_path.read_text(encoding="utf-8"))
                    if isinstance(parsed, dict):
                        raw_dict = parsed

        kwargs: dict[str, Any] = {}
        if repo_root is not None:
            kwargs["repo_root"] = repo_root
        if isinstance(raw_dict.get("allowed_dirs"), Sequence) and not isinstance(raw_dict["allowed_dirs"], str):
            kwargs["allowed_dirs"] = tuple(Path(p) for p in raw_dict["allowed_dirs"] if str(p).strip())
        if isinstance(raw_dict.get("safe_apps"), Sequence) and not isinstance(raw_dict["safe_apps"], str):
            kwargs["safe_apps"] = frozenset(str(x).strip().lower() for x in raw_dict["safe_apps"] if str(x).strip())
        if isinstance(raw_dict.get("confirm_apps"), Sequence) and not isinstance(raw_dict["confirm_apps"], str):
            kwargs["confirm_apps"] = frozenset(
                str(x).strip().lower() for x in raw_dict["confirm_apps"] if str(x).strip()
            )
        if isinstance(raw_dict.get("blocked_tools"), Sequence) and not isinstance(raw_dict["blocked_tools"], str):
            kwargs["blocked_tools"] = (
                frozenset(str(x).strip().lower() for x in raw_dict["blocked_tools"] if str(x).strip())
                | IMMUTABLE_BLOCKED_TOOLS
            )
        if isinstance(raw_dict.get("audit_log_path"), str) and raw_dict["audit_log_path"].strip():
            kwargs["audit_log_path"] = Path(raw_dict["audit_log_path"].strip())
        return cls(**kwargs)


@dataclass(frozen=True)
class PolicyDecision:
    """Result of evaluating a tool or action against PolicyProfile."""

    allowed: bool
    tier: str
    decision: str
    action: str
    target_key: str
    reason: str
    summary: str = ""
    resolved_args: dict[str, Any] = field(default_factory=dict)


class PolicyEngine:
    """Evaluates tools, intents, app launches, and paths against a PolicyProfile."""

    def __init__(self, profile: PolicyProfile | None = None) -> None:
        self.profile = profile or PolicyProfile.from_config()

    def evaluate_path(self, raw_path: str) -> tuple[bool, Path | None, str]:
        """Validate a path against Win32 safety, immutable protected locations, and allowed_dirs."""
        ok_raw, resolved, san_segs, raw_err = _sanitize_and_validate_raw_path(raw_path)
        if not ok_raw or resolved is None:
            return False, None, raw_err

        prot_err = _matches_immutable_protected_pattern(raw_path, san_segs, resolved, self.profile.repo_root)
        if prot_err is not None:
            return False, resolved, prot_err

        for allowed_dir in self.profile.allowed_dirs:
            if _is_subpath(resolved, allowed_dir):
                return True, resolved, ""

        return (
            False,
            resolved,
            f"Path '{resolved}' is outside allowed user directories.",
        )

    def evaluate(
        self,
        tool_name: str,
        args: Mapping[str, Any] | None = None,
        context: Mapping[str, Any] | None = None,
    ) -> PolicyDecision:
        """Evaluate tool_name and arguments deterministically into read_only, confirm, or blocked."""
        del context
        name = (tool_name or "").strip().lower()
        clean_args = dict(args or {})

        if not name:
            return PolicyDecision(
                allowed=False,
                tier=TIER_BLOCKED,
                decision="denied",
                action="unknown",
                target_key="",
                reason="Tool or action name cannot be empty.",
            )

        # 1. Immutable and configured hard-blocked tools
        if name in self.profile.blocked_tools:
            return PolicyDecision(
                allowed=False,
                tier=TIER_BLOCKED,
                decision="denied",
                action=f"tool:{name}",
                target_key=name,
                reason=f"Tool '{name}' is blocked by security policy.",
            )

        # 2. App launching gate
        if name == "open_app":
            raw_app = str(clean_args.get("app", "")).strip()
            canonical = _canonical_app_name(raw_app)
            allowed_list = ", ".join(
                sorted(self.profile.safe_apps | self.profile.confirm_apps)
                or sorted(set(_APP_ALIASES.values()))
            )
            if canonical is None:
                return PolicyDecision(
                    allowed=False,
                    tier=TIER_BLOCKED,
                    decision="denied",
                    action="tool:open_app",
                    target_key=f"app:{raw_app.lower()}",
                    reason=(
                        f"Application '{raw_app or '<empty>'}' is not allowlisted. "
                        f"Allowed apps: {allowed_list}."
                    ),
                )
            if canonical in self.profile.confirm_apps:
                return PolicyDecision(
                    allowed=False,
                    tier=TIER_CONFIRM,
                    decision="confirm_required",
                    action="tool:open_app",
                    target_key=f"app:{canonical}",
                    reason=f"Launching '{canonical}' requires user confirmation.",
                    summary=f"Launch elevated/shell app '{canonical}'",
                    resolved_args={"app": canonical},
                )
            if canonical in self.profile.safe_apps:
                return PolicyDecision(
                    allowed=True,
                    tier=TIER_READ_ONLY,
                    decision="allow",
                    action="tool:open_app",
                    target_key=f"app:{canonical}",
                    reason="Allowlisted desktop application.",
                    resolved_args={"app": canonical},
                )
            return PolicyDecision(
                allowed=False,
                tier=TIER_BLOCKED,
                decision="denied",
                action="tool:open_app",
                target_key=f"app:{canonical}",
                reason=(
                    f"Application '{canonical}' is not enabled in the current policy profile. "
                    f"Allowed apps: {allowed_list}."
                ),
            )

        # 3. File / folder path inspection or mutation
        if name in _PATH_INSPECT_TOOLS or name in _PATH_MUTATE_TOOLS:
            provided = [
                (k, str(clean_args[k]))
                for k in _PATH_ARG_KEYS
                if k in clean_args and clean_args[k] is not None
            ]
            if not provided:
                return PolicyDecision(
                    allowed=False,
                    tier=TIER_BLOCKED,
                    decision="denied",
                    action=f"tool:{name}",
                    target_key="",
                    reason=f"Tool '{name}' requires a valid path argument.",
                )
            resolved_targets: list[str] = []
            for _k, raw_p in provided:
                ok_path, resolved, err = self.evaluate_path(raw_p)
                if not ok_path:
                    return PolicyDecision(
                        allowed=False,
                        tier=TIER_BLOCKED,
                        decision="denied",
                        action=f"tool:{name}",
                        target_key=str(resolved or raw_p),
                        reason=err,
                    )
                resolved_targets.append(str(resolved))

            target_key = "|".join(resolved_targets)
            if name in _PATH_INSPECT_TOOLS:
                return PolicyDecision(
                    allowed=True,
                    tier=TIER_READ_ONLY,
                    decision="allow",
                    action=f"tool:{name}",
                    target_key=target_key,
                    reason="Read-only inspection inside allowed user directory.",
                )
            return PolicyDecision(
                allowed=False,
                tier=TIER_CONFIRM,
                decision="confirm_required",
                action=f"tool:{name}",
                target_key=target_key,
                reason=f"File mutation '{name}' requires user confirmation.",
                summary=f"{name.replace('_', ' ').title()} on {Path(resolved_targets[0]).name}",
            )

        # 4. Branch-isolated self-dev governance tools
        if name == "self_dev_prepare_branch":
            from core.self_dev import validate_branch_slug

            ok_slug, slug, slug_err = validate_branch_slug(str(clean_args.get("slug", "")))
            if not ok_slug:
                return PolicyDecision(
                    allowed=False,
                    tier=TIER_BLOCKED,
                    decision="denied",
                    action="tool:self_dev_prepare_branch",
                    target_key=str(clean_args.get("slug", "")).strip().lower(),
                    reason=slug_err,
                )
            return PolicyDecision(
                allowed=False,
                tier=TIER_CONFIRM,
                decision="confirm_required",
                action="tool:self_dev_prepare_branch",
                target_key=f"self_dev:branch:{slug}",
                reason=f"Preparing self-dev branch 'self-dev/{slug}' requires confirmation.",
                summary=f"Prepare branch self-dev/{slug}",
                resolved_args={"slug": slug},
            )

        if name == "self_dev_apply_patch":
            from core.self_dev import validate_self_dev_rel_path

            ok_rel, norm_rel, _resolved_t, rel_err = validate_self_dev_rel_path(
                str(clean_args.get("rel_path", "")),
                self.profile.repo_root,
            )
            if not ok_rel:
                return PolicyDecision(
                    allowed=False,
                    tier=TIER_BLOCKED,
                    decision="denied",
                    action="tool:self_dev_apply_patch",
                    target_key=str(clean_args.get("rel_path", "")).strip(),
                    reason=rel_err,
                )
            return PolicyDecision(
                allowed=False,
                tier=TIER_CONFIRM,
                decision="confirm_required",
                action="tool:self_dev_apply_patch",
                target_key=f"self_dev:patch:{norm_rel}",
                reason=f"Applying self-dev patch to '{norm_rel}' requires confirmation.",
                summary=f"Self-dev patch on {norm_rel}",
                resolved_args={"rel_path": norm_rel, "content": clean_args.get("content", "")},
            )

        if name == "self_dev_run_tests":
            mod = str(clean_args.get("test_module", "") or "").strip()
            if mod and not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*", mod):
                return PolicyDecision(
                    allowed=False,
                    tier=TIER_BLOCKED,
                    decision="denied",
                    action="tool:self_dev_run_tests",
                    target_key=mod,
                    reason=f"Invalid unittest module specifier '{mod}'.",
                )
            return PolicyDecision(
                allowed=False,
                tier=TIER_CONFIRM,
                decision="confirm_required",
                action="tool:self_dev_run_tests",
                target_key=f"self_dev:tests:{mod or 'discover'}",
                reason=f"Executing unittest suite ({mod or 'discover:tests'}) requires confirmation.",
                summary=f"Run unittest ({mod or 'discover:tests'})",
                resolved_args={"test_module": mod},
            )

        # 5. Explicit confirm-tier tools & privileged/destructive intents
        if name in self.profile.confirm_tools:
            if name in {"system.lock", "lock_workstation", "quick_action:lock"}:
                return PolicyDecision(
                    allowed=False,
                    tier=TIER_CONFIRM,
                    decision="confirm_required",
                    action="lock",
                    target_key="system:lock",
                    reason="Workstation lock requires server confirmation.",
                    summary="Lock Windows workstation",
                )
            target_id = str(
                clean_args.get("target")
                or clean_args.get("id")
                or clean_args.get("query")
                or name
            ).strip()
            return PolicyDecision(
                allowed=False,
                tier=TIER_CONFIRM,
                decision="confirm_required",
                action=name,
                target_key=f"{name}:{target_id}",
                reason=f"Action '{name}' requires server confirmation.",
                summary=f"Confirm {name.replace('_', ' ')}",
            )

        # 5. Read-only / safe allowlisted tools
        if name in self.profile.read_only_tools:
            # Even safe tools must reject if caller tries passing protected/path-like arguments? No path args in time/math/windows.
            target_val = str(
                clean_args.get("target")
                or clean_args.get("action")
                or clean_args.get("expression")
                or name
            ).strip()
            return PolicyDecision(
                allowed=True,
                tier=TIER_READ_ONLY,
                decision="allow",
                action=f"tool:{name}",
                target_key=target_val,
                reason="Allowlisted read-only/safe desktop reflex.",
            )

        # 6. Default fail-closed for unknown tools
        return PolicyDecision(
            allowed=False,
            tier=TIER_BLOCKED,
            decision="denied",
            action=f"tool:{name}",
            target_key=name,
            reason=f"Tool '{name}' is not allowlisted by security policy.",
        )
