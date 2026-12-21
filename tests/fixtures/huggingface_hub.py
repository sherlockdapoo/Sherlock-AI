from pathlib import Path
import os, shutil, time
class EntryNotFoundError(Exception): pass
class RemoteEntryNotFoundError(Exception): pass
class LocalEntryNotFoundError(Exception): pass
class _Info:
    private = True
class _DatasetInfo:
    private = False
_UPLOAD_429_REMAINING = int(os.environ.get("SH_HF_TEST_429_UPLOADS", "0"))
_METRICS_429_REMAINING = int(os.environ.get("SH_HF_TEST_METRICS_429_UPLOADS", "0"))
class HfApi:
    def __init__(self, token=None): self.token = token
    def model_info(self, repo_id): return _Info()
    def dataset_info(self, repo_id): return _DatasetInfo()
    def upload_file(self, path_or_fileobj, path_in_repo, repo_id, repo_type="model", token=None, commit_message=None):
        global _UPLOAD_429_REMAINING, _METRICS_429_REMAINING
        if repo_type == "dataset" and _METRICS_429_REMAINING > 0:
            _METRICS_429_REMAINING -= 1
            raise RuntimeError("HTTP 429 Too Many Requests")
        if repo_type == "dataset" and os.environ.get("SH_HF_TEST_FAIL_METRICS_UPLOAD") == "1":
            raise RuntimeError("simulated public metrics upload failure")
        if path_in_repo == "v2.1/previous/checkpoint.json" and os.environ.get("SH_HF_TEST_FAIL_PREVIOUS_UPLOAD") == "1":
            raise RuntimeError("HTTP 429 Too Many Requests (simulated previous-slot rate limit)")
        if _UPLOAD_429_REMAINING > 0:
            _UPLOAD_429_REMAINING -= 1
            raise RuntimeError("HTTP 429 Too Many Requests")
        if os.environ.get("SH_HF_TEST_FAIL_LATEST_UPLOAD") == "1" and path_in_repo == "v2.1/latest/checkpoint.json":
            raise RuntimeError("simulated private latest checkpoint upload failure")
        if repo_type == "model" and path_in_repo == "v2.1/latest/checkpoint.json":
            time.sleep(float(os.environ.get("SH_HF_TEST_UPLOAD_DELAY_SECONDS", "0")))
        target = Path(os.environ["SH_HF_TEST_STORE_DIR"]) / repo_id / path_in_repo
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path_or_fileobj, target)
        return str(target)
def hf_hub_download(repo_id, filename, repo_type="model", token=None, force_download=False):
    if repo_type == "dataset" and os.environ.get("SH_HF_TEST_FAIL_METRICS_DOWNLOAD") == "1":
        raise RuntimeError("HTTP 403 Forbidden")
    if os.environ.get("SH_HF_TEST_LOCAL_MISS_REPO") == repo_id:
        raise LocalEntryNotFoundError(filename)
    target = Path(os.environ["SH_HF_TEST_STORE_DIR"]) / repo_id / filename
    if not target.is_file(): raise EntryNotFoundError(filename)
    return str(target)
