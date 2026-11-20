"""VICTOR - Core Entry Point and System Health Check.

Phase 0: Foundation
This module provides a minimal, dependency-free health and status function
to verify runtime environment integrity before introducing advanced modules.
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
import platform
import sys
from typing import Any

from core import __app_name__, __phase__, __version__


def get_system_status() -> dict[str, Any]:
    """Retrieve the core system health and environment status.

    Returns:
        dict[str, Any]: A structured status report containing runtime details,
        app metadata, and initial foundation health state.
    """
    return {
        "app_name": __app_name__,
        "version": __version__,
        "phase": __phase__,
        "status": "healthy",
        "system": {
            "python_version": sys.version.split()[0],
            "platform": platform.platform(),
            "os_name": platform.system(),
            "architecture": platform.machine(),
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        },
    }


def main() -> int:
    """Entry point for running the core health check directly."""
    status_report = get_system_status()
    print("=" * 50)
    print(f" {status_report['app_name']} System Status Check ")
    print("=" * 50)
    print(json.dumps(status_report, indent=2))
    print("=" * 50)
    print(f"Core health: {status_report['status'].upper()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
