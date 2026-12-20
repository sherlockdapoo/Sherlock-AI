#!/usr/bin/env python3
"""Private Hugging Face checkpoint store for Sherlock AI V2.1."""
import json
import os
import re
import sys
import time
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

REPO_ID = os.environ.get("SH_HF_CHECKPOINT_REPO", "Sherlockpoo/sherlock-ai-v2-1-checkpoints")
TOKEN = os.environ.get("HF_TOKEN", "")
TRANSIENT_STATUSES = {408, 425, 429, 500, 502, 503, 504}
MAX_ATTEMPTS = 8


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
            return max(0.0, min(600.0, float(value)))
        except (TypeError, ValueError):
            try:
                retry_at = parsedate_to_datetime(str(value))
                if retry_at.tzinfo is None:
                    retry_at = retry_at.replace(tzinfo=timezone.utc)
                return max(0.0, min(600.0, (retry_at - datetime.now(timezone.utc)).total_seconds()))
            except (TypeError, ValueError, OverflowError):
                pass
    return min(300.0, fallback)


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
                "event": "huggingface-checkpoint-retry",
                "operation": label,
                "attempt": attempt,
                "max_attempts": MAX_ATTEMPTS,
                "http_status": status,
                "wait_seconds": delay
            }), flush=True)
            sleep(delay)
    raise RuntimeError("Hugging Face retry loop exited unexpectedly")


def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: hf-checkpoint-store.py download|download-previous|upload|upload-previous FILE")
    action, filename = sys.argv[1], Path(sys.argv[2])
    if not TOKEN:
        raise RuntimeError("HF_TOKEN is required")

    api = HfApi(token=TOKEN)
    info = retry_transient(lambda: api.model_info(REPO_ID), "repository-info")
    if not getattr(info, "private", False):
        raise RuntimeError("Checkpoint repository must remain private")

    if action in ("download", "download-previous"):
        checkpoint_path = "v2.1/latest/checkpoint.json" if action == "download" else "v2.1/previous/checkpoint.json"
        try:
            downloaded = Path(retry_transient(
                lambda: hf_hub_download(repo_id=REPO_ID, filename=checkpoint_path, repo_type="model",
                                        token=TOKEN, force_download=True),
                "download"
            ))
        except Exception as exc:
            if type(exc).__name__ in ("EntryNotFoundError", "RemoteEntryNotFoundError"):
                raise SystemExit(3)
            raise
        filename.parent.mkdir(parents=True, exist_ok=True)
        temp = filename.with_suffix(filename.suffix + ".tmp")
        import shutil
        shutil.copyfile(downloaded, temp)
        os.replace(temp, filename)
        print("checkpoint-download-ok")
    elif action in ("upload", "upload-previous"):
        if not filename.is_file():
            raise RuntimeError("Checkpoint file does not exist")
        path = "v2.1/latest/checkpoint.json" if action == "upload" else "v2.1/previous/checkpoint.json"
        retry_transient(
            lambda: api.upload_file(path_or_fileobj=str(filename), path_in_repo=path, repo_id=REPO_ID,
                                    repo_type="model", token=TOKEN,
                                    commit_message="Save Sherlock AI V2.1 " + action + " checkpoint"),
            "upload"
        )
        print("checkpoint-upload-ok")
    else:
        raise RuntimeError("Unknown operation")


if __name__ == "__main__":
    main()
