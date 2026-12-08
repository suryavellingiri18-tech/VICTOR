"""Unit tests for scripts/bench_victor.py dry-run suite and JSONL export."""

from __future__ import annotations

import contextlib
import io
import json
import os
import tempfile
import unittest

from scripts import bench_victor


class TestBenchVictor(unittest.TestCase):
    """Verify the 12-prompt warmup & latency benchmark in offline dry-run mode."""

    def test_dry_run_12_prompt_suite_routing_and_jsonl_export(self) -> None:
        self.assertEqual(len(bench_victor.BENCHMARK_SUITE), 12)

        with tempfile.TemporaryDirectory() as tmp:
            jsonl_path = os.path.join(tmp, "bench_export.jsonl")
            stdout_buf = io.StringIO()
            with contextlib.redirect_stdout(stdout_buf):
                rc = bench_victor.main(["--dry-run", "--export-jsonl", jsonl_path])

            self.assertEqual(rc, 0)
            output = stdout_buf.getvalue()
            self.assertIn("Category", output)
            self.assertIn("Route/Provider", output)
            self.assertIn("Latency ms", output)
            self.assertIn("Status", output)
            self.assertIn("REFLEX/system.time", output)
            self.assertIn("REFLEX/media.now_playing", output)
            self.assertIn("REFLEX/memory.resume", output)
            self.assertIn("REFLEX/math.evaluate", output)
            self.assertIn("CONVERSATION/cloud", output)
            self.assertIn("CONVERSATION/ollama", output)
            self.assertIn("Average Reflex latency", output)
            self.assertIn("Average LLM latency", output)

            self.assertTrue(os.path.isfile(jsonl_path))
            with open(jsonl_path, "r", encoding="utf-8") as fh:
                lines = [json.loads(line) for line in fh if line.strip()]

            self.assertEqual(len(lines), 12)
            for item in lines:
                self.assertIn("prompt", item)
                self.assertIn("response", item)
                self.assertIn("route", item)
                self.assertTrue(item["response"])

            by_prompt = {item["prompt"]: item for item in lines}
            self.assertEqual(by_prompt["what time is it"]["route"], "REFLEX/system.time")
            self.assertEqual(by_prompt["calculate 15% of 2400"]["route"], "REFLEX/math.evaluate")
            self.assertIn("360", by_prompt["calculate 15% of 2400"]["response"])
            self.assertEqual(
                by_prompt["write a Python recursive factorial and fibonacci function"]["route"],
                "CONVERSATION/cloud",
            )
            self.assertEqual(
                by_prompt["compare CSK and MI IPL titles"]["route"],
                "CONVERSATION/cloud",
            )


if __name__ == "__main__":
    unittest.main()
