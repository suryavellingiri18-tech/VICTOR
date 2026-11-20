"""Unit tests for the VICTOR Core Foundation module.

Phase 0: Foundation Verification
Uses Python standard library `unittest` to ensure zero external dependencies.
"""

from __future__ import annotations

import platform
import sys
import unittest

from core import __app_name__, __phase__, __version__
from core.main import get_system_status


class TestCoreSystemStatus(unittest.TestCase):
    """Test suite for verifying the core system health and status reporting."""

    def test_get_system_status_structure(self) -> None:
        """Verify that the status dictionary contains all expected top-level keys."""
        status = get_system_status()
        self.assertIsInstance(status, dict)

        expected_keys = {"app_name", "version", "phase", "status", "system"}
        self.assertTrue(expected_keys.issubset(status.keys()))

    def test_core_identity_and_health(self) -> None:
        """Verify app identity constants and healthy status signal."""
        status = get_system_status()
        self.assertEqual(status["app_name"], __app_name__)
        self.assertEqual(status["version"], __version__)
        self.assertEqual(status["phase"], __phase__)
        self.assertEqual(status["status"], "healthy")

    def test_runtime_environment_metadata(self) -> None:
        """Verify runtime environment reporting matches actual host values."""
        status = get_system_status()
        system_info = status.get("system", {})

        self.assertIsInstance(system_info, dict)
        self.assertEqual(system_info.get("python_version"), sys.version.split()[0])
        self.assertEqual(system_info.get("platform"), platform.platform())
        self.assertEqual(system_info.get("os_name"), platform.system())
        self.assertEqual(system_info.get("architecture"), platform.machine())
        self.assertIn("timestamp_utc", system_info)


if __name__ == "__main__":
    unittest.main()
