#!/usr/bin/env python3
"""Publish public, non-sensitive Sherlock AI V2.1 training metrics."""
import json, os, re, sys, shutil, time
from pathlib import Path
from huggingface_hub import HfApi, hf_hub_download

REPO_ID = os.environ.get("SH_HF_METRICS_REPO", "Sherlockpoo/sherlock-ai-v2-1-metrics")
TOKEN = os.environ.get("HF_TOKEN", "")

TRANSIENT_STATUSES = {408, 425, 429, 500, 502, 503, 504}
MAX_ATTEMPTS = 6


def _status_code(exc):
    response = getattr(exc, "response", None)
    status = getattr(response, "status_code", None)
    if status is not None:
        try:
            return int(status)
        except (TypeError, ValueError):
            pass
    match = re.search(r"\bHTTP(?: status)?[ =:'\"]*(408|425|429|500|502|503|504)\b|\b(408|425|429|500|502|503|504)\s+Too Many Requests\b", str(exc), re.I)
    if not match:
        return None
    return int(next(value for value in match.groups() if value))


def _retry_after_seconds(exc, fallback):
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", {}) or {}
    value = headers.get("Retry-After") or headers.get("retry-after")
    if value:
        try:
            return max(0.0, min(60.0, float(value)))
        except (TypeError, ValueError):
            pass
    return min(30.0, fallback)


def retry_transient(operation, label, sleep=time.sleep):
    """Retry rate limits and transient Hub failures without masking permanent errors."""
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            return operation()
        except Exception as exc:
            status = _status_code(exc)
            if status not in TRANSIENT_STATUSES or attempt == MAX_ATTEMPTS:
                raise
            delay = _retry_after_seconds(exc, min(30.0, 2.0 ** (attempt - 1)))
            print(json.dumps({
                "event": "huggingface-metrics-retry",
                "operation": label,
                "attempt": attempt,
                "max_attempts": MAX_ATTEMPTS,
                "http_status": status,
                "wait_seconds": delay
            }), flush=True)
            sleep(delay)
    raise RuntimeError("Hugging Face metrics retry loop exited unexpectedly")


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: hf-metrics-store.py download|upload FILE")
    action, filename = sys.argv[1], Path(sys.argv[2])
    if not TOKEN:
        raise RuntimeError("HF_TOKEN is required for public metrics publishing.")
    api = HfApi(token=TOKEN)
    info = retry_transient(lambda: api.dataset_info(REPO_ID), "repository-info")
    if getattr(info, "private", True):
        raise RuntimeError("Metrics repository must be public.")
    if action == "download":
        try:
            downloaded = Path(retry_transient(lambda: hf_hub_download(repo_id=REPO_ID, filename="metrics.json", repo_type="dataset", token=TOKEN, force_download=True), "download"))
        except Exception as exc:
            if type(exc).__name__ in ("EntryNotFoundError", "RemoteEntryNotFoundError"):
                raise SystemExit(3)
            raise
        filename.parent.mkdir(parents=True, exist_ok=True)
        temp = filename.with_suffix(filename.suffix + ".tmp")
        shutil.copyfile(downloaded, temp)
        os.replace(temp, filename)
        print("metrics-download-ok")
    elif action == "upload":
        if not filename.is_file():
            raise RuntimeError("Metrics file does not exist.")
        import json
        document = json.loads(filename.read_text(encoding="utf-8"))
        if document.get("schema") != "sherlock-ai-cloud-metrics" or document.get("schema_version") != 1:
            raise RuntimeError("Metrics document schema is invalid.")
        if len(document.get("history", [])) > 2500:
            raise RuntimeError("Metrics history exceeds the 2500-row retention limit.")
        retry_transient(lambda: api.upload_file(path_or_fileobj=str(filename), path_in_repo="metrics.json", repo_id=REPO_ID, repo_type="dataset", token=TOKEN,
            commit_message="Update Sherlock AI V2.1 public training metrics"), "upload")
        print("metrics-upload-ok")
    else:
        raise RuntimeError("Unknown operation: " + action)

if __name__ == "__main__":
    main()
