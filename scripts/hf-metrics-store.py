#!/usr/bin/env python3
"""Publish public, non-sensitive Sherlock AI V2.1 training metrics."""
import os, sys, shutil
from pathlib import Path
from huggingface_hub import HfApi, hf_hub_download

REPO_ID = os.environ.get("SH_HF_METRICS_REPO", "Sherlockpoo/sherlock-ai-v2-1-metrics")
TOKEN = os.environ.get("HF_TOKEN", "")

def main():
    if len(sys.argv) != 3:
        raise SystemExit("usage: hf-metrics-store.py download|upload FILE")
    action, filename = sys.argv[1], Path(sys.argv[2])
    if not TOKEN:
        raise RuntimeError("HF_TOKEN is required for public metrics publishing.")
    api = HfApi(token=TOKEN)
    info = api.dataset_info(REPO_ID)
    if getattr(info, "private", True):
        raise RuntimeError("Metrics repository must be public.")
    if action == "download":
        try:
            downloaded = Path(hf_hub_download(repo_id=REPO_ID, filename="metrics.json", repo_type="dataset", token=TOKEN, force_download=True))
        except Exception as exc:
            if type(exc).__name__ in ("EntryNotFoundError", "RemoteEntryNotFoundError", "LocalEntryNotFoundError"):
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
        api.upload_file(path_or_fileobj=str(filename), path_in_repo="metrics.json", repo_id=REPO_ID, repo_type="dataset", token=TOKEN,
            commit_message="Update Sherlock AI V2.1 public training metrics")
        print("metrics-upload-ok")
    else:
        raise RuntimeError("Unknown operation: " + action)

if __name__ == "__main__":
    main()
