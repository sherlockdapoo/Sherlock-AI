#!/usr/bin/env python3
"""Exhaustive integrity, provenance, split and content checks for corpus v2."""
from __future__ import annotations
import hashlib, json, re, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "public-conversation-v2"
sys.path.insert(0, str(ROOT / "scripts"))
from build_conversation_corpus_v2 import norm, reject

def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()

def read_examples(split: str, shards: list[dict], expected: int, manifest: dict):
    examples, seen = [], set()
    total_bytes = 0
    for shard in shards:
        name = shard.get("path", "")
        if Path(name).name != name or not re.fullmatch(rf"{split}-\d{{4}}\.txt", name):
            raise AssertionError(f"Unsafe shard path: {name!r}")
        raw = (DATA / name).read_bytes()
        if len(raw) != shard["bytes"] or digest(raw) != shard["sha256"]:
            raise AssertionError(f"{name}: byte size or SHA-256 mismatch")
        if len(raw) > manifest["shard_max_bytes"]:
            raise AssertionError(f"{name}: shard exceeds configured size cap")
        text = raw.decode("utf-8")
        blocks = [part.strip() for part in re.split(r"\n{2,}", text.replace("\r\n", "\n").replace("\r", "\n")) if part.strip()]
        if len(blocks) != shard["examples"]:
            raise AssertionError(f"{name}: manifest says {shard['examples']} examples, found {len(blocks)}")
        for index, block in enumerate(blocks, 1):
            lines = block.split("\n")
            if len(lines) != 2:
                raise AssertionError(f"{name} example {index}: expected exactly two turns")
            user = re.fullmatch(r"user:[ \t]+(.+)", lines[0], re.I)
            answer = re.fullmatch(r"sherlock:[ \t]+(.+)", lines[1], re.I)
            if not user or not answer:
                raise AssertionError(f"{name} example {index}: invalid role order or empty turn")
            prompt, response = user.group(1).strip(), answer.group(1).strip()
            reason = reject(prompt, response)
            if reason:
                raise AssertionError(f"{name} example {index}: rejected content remained ({reason})")
            key = hashlib.sha256(norm(prompt).encode()).hexdigest()
            if key in seen:
                raise AssertionError(f"{split}: duplicate normalized prompt in v2: {name} example {index}")
            seen.add(key)
            examples.append((prompt, response))
        total_bytes += len(raw)
    if len(examples) != expected:
        raise AssertionError(f"{split}: expected {expected} examples, found {len(examples)}")
    return examples, total_bytes

def read_provenance(split: str, expected: int, sources: dict):
    path = DATA / f"{split}.provenance.jsonl"
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(rows) != expected:
        raise AssertionError(f"{split} provenance: expected {expected} rows, found {len(rows)}")
    for index, row in enumerate(rows):
        source = row.get("source")
        if source not in sources:
            raise AssertionError(f"{split} provenance row {index}: unknown source {source!r}")
        info = sources[source]
        if row.get("dataset") != info["dataset"] or row.get("license") != info["license"]:
            raise AssertionError(f"{split} provenance row {index}: source or licence mismatch")
        if row.get("source_split") != "train" or row.get("split") != split:
            raise AssertionError(f"{split} provenance row {index}: upstream/derived split mismatch")
        if not row.get("conversation_id"):
            raise AssertionError(f"{split} provenance row {index}: missing conversation id")
    return rows

def main():
    manifest = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("dataset_revision") != "sherlock-public-conversation-v2-2026-12":
        raise AssertionError("Unexpected corpus v2 revision")
    if manifest.get("model_compatibility") != "sherlock-conversation-corpus-v2-model-2026-12":
        raise AssertionError("Unexpected model compatibility")
    sources = manifest.get("sources", {})
    if len(sources) != 5 or manifest.get("source_errors"):
        raise AssertionError("Corpus must contain all five sources and no source errors")
    for name, info in sources.items():
        if not info.get("revision") or not info.get("license") or info.get("rows_scanned", 0) <= 0:
            raise AssertionError(f"{name}: missing pinned revision, licence or scanned rows")
        if not info.get("train_examples") or not info.get("validation_examples"):
            raise AssertionError(f"{name}: source did not contribute to both splits")
    train, train_bytes = read_examples("train", manifest["train_shards"], manifest["train_examples"], manifest)
    validation, validation_bytes = read_examples("validation", manifest["validation_shards"], manifest["validation_examples"], manifest)
    train_prompts = {hashlib.sha256(norm(prompt).encode()).hexdigest() for prompt, _ in train}
    validation_prompts = {hashlib.sha256(norm(prompt).encode()).hexdigest() for prompt, _ in validation}
    if train_prompts & validation_prompts:
        raise AssertionError("Train/validation prompt leakage detected")
    if manifest["total_examples"] != len(train) + len(validation):
        raise AssertionError("Manifest total does not equal split totals")
    if manifest["train_bytes"] != train_bytes or manifest["validation_bytes"] != validation_bytes:
        raise AssertionError("Manifest byte totals do not match actual shard bytes")
    train_provenance = read_provenance("train", len(train), sources)
    val_provenance = read_provenance("validation", len(validation), sources)
    for split, examples, rows in (("train", train, train_provenance), ("validation", validation, val_provenance)):
        for index, ((prompt, response), row) in enumerate(zip(examples, rows)):
            if not row.get("conversation_id") or not prompt or not response:
                raise AssertionError(f"{split} row {index}: invalid example/provenance alignment")
    index = json.loads((DATA / "range-index.json").read_text(encoding="utf-8"))
    if index.get("schema") != "sherlock-conversation-byte-range-index" or index.get("schema_version") != 2:
        raise AssertionError("Invalid byte-range index schema")
    if index.get("dataset_revision") != manifest["dataset_revision"] or index.get("model_compatibility") != manifest["model_compatibility"]:
        raise AssertionError("Range index and corpus manifest revisions disagree")
    for split, expected in (("train", len(train)), ("validation", len(validation))):
        indexed = index[split]
        if indexed["examples"] != expected:
            raise AssertionError(f"{split}: range index count mismatch")
        for shard in indexed["shards"]:
            raw = (DATA / shard["path"]).read_bytes()
            if len(raw) != shard["bytes"] or digest(raw) != shard["sha256"]:
                raise AssertionError(f"{shard['path']}: indexed shard checksum mismatch")
            cursor = 0
            for block in shard["ranges"]:
                if block["start"] != cursor or block["end"] <= cursor:
                    raise AssertionError(f"{shard['path']}: non-contiguous range index")
                payload = raw[block["start"]:block["end"]]
                if digest(payload) != block["sha256"]:
                    raise AssertionError(f"{shard['path']}: range block checksum mismatch")
                cursor = block["end"]
            if cursor != len(raw):
                raise AssertionError(f"{shard['path']}: range index does not cover shard")
    print(f"PASS: scanned and validated {manifest['source_rows_scanned']:,} upstream rows across five sources")
    print(f"PASS: {len(train):,} training and {len(validation):,} validation examples")
    print("PASS: every shard, UTF-8 record, provenance row, content filter and range checksum")
    print("PASS: no exact normalized prompt overlap between train and validation")

if __name__ == "__main__":
    main()
