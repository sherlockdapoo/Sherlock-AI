#!/usr/bin/env python3
"""Private Hugging Face checkpoint store for Sherlock AI V2.1."""
import os, sys, shutil
from pathlib import Path
from huggingface_hub import HfApi, hf_hub_download
REPO_ID = os.environ.get("SH_HF_CHECKPOINT_REPO", "Sherlockpoo/sherlock-ai-v2-1-checkpoints")
TOKEN = os.environ.get("HF_TOKEN", "")
def main():
    if len(sys.argv) != 3: raise SystemExit("usage: hf-checkpoint-store.py download|download-previous|upload|upload-previous FILE")
    action, filename = sys.argv[1], Path(sys.argv[2])
    if not TOKEN: raise RuntimeError("HF_TOKEN is required")
    api = HfApi(token=TOKEN)
    info = api.model_info(REPO_ID)
    if not getattr(info, "private", False): raise RuntimeError("Checkpoint repository must remain private")
    if action in ("download", "download-previous"):
        checkpoint_path = "v2.1/latest/checkpoint.json" if action == "download" else "v2.1/previous/checkpoint.json"
        try:
            downloaded = Path(hf_hub_download(repo_id=REPO_ID, filename=checkpoint_path, repo_type="model", token=TOKEN, force_download=True))
        except Exception as exc:
            if type(exc).__name__ in ("EntryNotFoundError", "RemoteEntryNotFoundError", "LocalEntryNotFoundError"): raise SystemExit(3)
            raise
        filename.parent.mkdir(parents=True, exist_ok=True)
        temp = filename.with_suffix(filename.suffix + ".tmp")
        shutil.copyfile(downloaded, temp); os.replace(temp, filename)
        print("checkpoint-download-ok")
    elif action in ("upload", "upload-previous"):
        if not filename.is_file(): raise RuntimeError("Checkpoint file does not exist")
        path = "v2.1/latest/checkpoint.json" if action == "upload" else "v2.1/previous/checkpoint.json"
        api.upload_file(path_or_fileobj=str(filename), path_in_repo=path, repo_id=REPO_ID, repo_type="model", token=TOKEN,
            commit_message="Save Sherlock AI V2.1 " + action + " checkpoint")
        print("checkpoint-upload-ok")
    else: raise RuntimeError("Unknown operation")
if __name__ == "__main__": main()
