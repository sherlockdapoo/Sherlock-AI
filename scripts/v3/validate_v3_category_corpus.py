#!/usr/bin/env python3
"""Validate V3 category shard integrity, provenance, split isolation and safety filters."""
from __future__ import annotations
import hashlib, json, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "public-v3"
ROLE_BLOCK = re.compile(r"^user:[ \t]+(.+)\nsherlock:[ \t]+(.+)$", re.I)
sys.path.insert(0, str(ROOT / "scripts" / "v3"))
from build_v3_category_corpus import normalise, PII, UNSUITABLE

def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()

def validate_category(category_id: str, record: dict, root: Path):
    seen_prompts = set()
    totals = {"train": 0, "validation": 0, "test": 0}
    for split in totals:
        for shard in record.get("shards", {}).get(split, []):
            relative = Path(shard["path"])
            provenance_relative = Path(shard["provenance"])
            if relative.is_absolute() or ".." in relative.parts:
                raise AssertionError(f"{category_id}: unsafe shard path {relative}")
            if provenance_relative.is_absolute() or ".." in provenance_relative.parts:
                raise AssertionError(f"{category_id}: unsafe provenance path {provenance_relative}")
            raw = (root / relative).read_bytes()
            if len(raw) != shard["bytes"] or digest(raw) != shard["sha256"]:
                raise AssertionError(f"{category_id}: size/SHA-256 mismatch in {relative}")
            if len(raw) > 512 * 1024:
                raise AssertionError(f"{category_id}: shard exceeds 512 KiB: {relative}")
            blocks = [part.strip() for part in raw.decode("utf-8").split("\n\n") if part.strip()]
            if len(blocks) != shard["examples"]:
                raise AssertionError(f"{category_id}: example count mismatch in {relative}")
            provenance_raw = (root / provenance_relative).read_bytes()
            if len(provenance_raw) != shard.get("provenance_bytes") or digest(provenance_raw) != shard.get("provenance_sha256"):
                raise AssertionError(f"{category_id}: provenance size/SHA-256 mismatch in {provenance_relative}")
            provenance = [json.loads(line) for line in provenance_raw.decode("utf-8").splitlines() if line.strip()]
            if len(provenance) != len(blocks):
                raise AssertionError(f"{category_id}: provenance row count mismatch in {provenance_relative}")
            for block, source in zip(blocks, provenance):
                match = ROLE_BLOCK.fullmatch(block)
                if not match:
                    raise AssertionError(f"{category_id}: malformed user/assistant record in {relative}")
                prompt, response = match.group(1).strip(), match.group(2).strip()
                if not prompt or not response:
                    raise AssertionError(f"{category_id}: empty prompt or response")
                if PII.search(prompt + " " + response) or UNSUITABLE.search(prompt + " " + response):
                    raise AssertionError(f"{category_id}: filtered content remains in {relative}")
                prompt_hash = digest(normalise(prompt).encode())
                if prompt_hash in seen_prompts:
                    raise AssertionError(f"{category_id}: prompt duplicated across splits/shards")
                seen_prompts.add(prompt_hash)
                if source.get("category") != category_id or source.get("split") != split or not source.get("source") or not source.get("dataset") or not source.get("upstream_revision") or not source.get("license"):
                    raise AssertionError(f"{category_id}: missing or mismatched provenance")
            totals[split] += len(blocks)
    for split, field in (("train","train_examples"),("validation","validation_examples"),("test","test_examples")):
        if totals[split] != record.get(field):
            raise AssertionError(f"{category_id}: manifest {field} mismatch")
    if totals["train"] < 1 or totals["validation"] < 1:
        raise AssertionError(f"{category_id}: train and validation must both be non-empty")
    return totals

def validate(root: Path = DATA):
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("schema") != "sherlock-v3-dataset-manifest" or manifest.get("schema_version") != 1:
        raise AssertionError("Unsupported V3 dataset manifest")
    categories = manifest.get("categories") or {}
    required = {"conversation","mathematics","science","commonsense_reasoning","logical_reasoning","coding"}
    if set(categories) != required:
        raise AssertionError("V3 category set does not match the approved initial registry")
    results = {category: validate_category(category, record, root) for category, record in categories.items()}
    return {"categories": results, "total_train": sum(x["train"] for x in results.values()),
            "total_validation": sum(x["validation"] for x in results.values()),
            "total_test": sum(x["test"] for x in results.values())}

if __name__ == "__main__":
    result = validate()
    print(json.dumps({"event":"v3-corpus-validation-passed", **result}, sort_keys=True))
