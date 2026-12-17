import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "hf-metrics-store.py"
FIXTURE = ROOT / "tests" / "fixtures"


class HuggingFaceMetricsRetryTests(unittest.TestCase):
    def test_upload_retries_http_429_then_succeeds(self):
        with tempfile.TemporaryDirectory(prefix="sherlock-hf-metrics-retry-") as directory:
            root = Path(directory)
            source = root / "metrics.json"
            source.write_text(json.dumps({
                "schema": "sherlock-ai-cloud-metrics",
                "schema_version": 1,
                "status": {"status": "idle"},
                "history": []
            }), encoding="utf-8")
            env = os.environ.copy()
            env.update({
                "HF_TOKEN": "test-token",
                "PYTHONPATH": str(FIXTURE),
                "SH_HF_TEST_STORE_DIR": str(root / "store"),
                "SH_HF_TEST_METRICS_429_UPLOADS": "2",
            })
            result = subprocess.run(
                [sys.executable, str(SCRIPT), "upload", str(source)],
                cwd=ROOT, env=env, text=True, capture_output=True, timeout=30
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            events = [json.loads(line) for line in result.stdout.splitlines() if line.startswith("{")]
            retries = [event for event in events if event.get("event") == "huggingface-metrics-retry"]
            self.assertEqual([event["http_status"] for event in retries], [429, 429])
            self.assertIn("metrics-upload-ok", result.stdout)
            saved = root / "store" / "Sherlockpoo" / "sherlock-ai-v2-1-metrics" / "metrics.json"
            self.assertEqual(json.loads(saved.read_text(encoding="utf-8")), json.loads(source.read_text(encoding="utf-8")))

    def test_permanent_errors_are_not_retried(self):
        sys.path.insert(0, str(FIXTURE))
        try:
            import importlib.util
            spec = importlib.util.spec_from_file_location("hf_metrics_store", SCRIPT)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            calls = []
            def fail():
                calls.append(1)
                raise RuntimeError("HTTP 403 Forbidden")
            with self.assertRaisesRegex(RuntimeError, "403"):
                module.retry_transient(fail, "test", sleep=lambda _: self.fail("must not sleep"))
            self.assertEqual(len(calls), 1)
        finally:
            sys.path.remove(str(FIXTURE))


if __name__ == "__main__":
    unittest.main()
