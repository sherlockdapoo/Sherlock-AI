import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "hf-checkpoint-store.py"
FIXTURE = ROOT / "tests" / "fixtures"


class HuggingFaceCheckpointRetryTests(unittest.TestCase):
    def test_upload_retries_http_429_then_succeeds(self):
        with tempfile.TemporaryDirectory(prefix="sherlock-hf-retry-") as directory:
            root = Path(directory)
            source = root / "checkpoint.json"
            source.write_text('{"checkpoint":"valid"}', encoding="utf-8")
            env = os.environ.copy()
            env.update({
                "HF_TOKEN": "test-token",
                "PYTHONPATH": str(FIXTURE),
                "SH_HF_TEST_STORE_DIR": str(root / "store"),
                "SH_HF_TEST_429_UPLOADS": "2",
            })
            result = subprocess.run(
                [sys.executable, str(SCRIPT), "upload", str(source)],
                cwd=ROOT, env=env, text=True, capture_output=True, timeout=30
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            events = [json.loads(line) for line in result.stdout.splitlines() if line.startswith("{")]
            retries = [event for event in events if event.get("event") == "huggingface-checkpoint-retry"]
            self.assertEqual([event["http_status"] for event in retries], [429, 429])
            self.assertIn("checkpoint-upload-ok", result.stdout)
            saved = root / "store" / "Sherlockpoo" / "sherlock-ai-v2-1-checkpoints" / "v2.1" / "latest" / "checkpoint.json"
            self.assertEqual(saved.read_text(encoding="utf-8"), source.read_text(encoding="utf-8"))


    def test_retry_policy_allows_eight_attempts_for_sustained_rate_limits(self):
        sys.path.insert(0, str(FIXTURE))
        try:
            import importlib.util
            spec = importlib.util.spec_from_file_location("hf_checkpoint_store_retry_limit", SCRIPT)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            calls, waits = [], []
            def rate_limited():
                calls.append(1)
                raise RuntimeError("HTTP 429 Too Many Requests")
            with self.assertRaisesRegex(RuntimeError, "429"):
                module.retry_transient(rate_limited, "test", sleep=waits.append)
            self.assertEqual(len(calls), 8)
            self.assertEqual(waits, [1, 2, 4, 8, 16, 30, 30])
        finally:
            sys.path.remove(str(FIXTURE))

    def test_retry_after_header_is_honoured_for_checkpoint_rate_limits(self):
        sys.path.insert(0, str(FIXTURE))
        try:
            import importlib.util
            spec = importlib.util.spec_from_file_location("hf_checkpoint_store_retry_after", SCRIPT)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            class Response:
                status_code = 429
                headers = {"Retry-After": "75"}
            class RateLimitError(Exception):
                response = Response()
            waits = []
            calls = []
            def operation():
                calls.append(1)
                if len(calls) == 1:
                    raise RateLimitError("HTTP 429")
                return "uploaded"
            self.assertEqual(module.retry_transient(operation, "test", sleep=waits.append), "uploaded")
            self.assertEqual(waits, [75.0])
        finally:
            sys.path.remove(str(FIXTURE))

    def test_permanent_errors_are_not_retried(self):
        sys.path.insert(0, str(FIXTURE))
        try:
            import importlib.util
            spec = importlib.util.spec_from_file_location("hf_checkpoint_store", SCRIPT)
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
