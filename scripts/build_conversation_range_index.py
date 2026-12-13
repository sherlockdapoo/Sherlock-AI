#!/usr/bin/env python3
"""Build a byte-range index for independently addressable conversation records.

The index is metadata only: it never rewrites corpus shards or model/checkpoint data.
Each range block contains complete conversation records and stays below the configured
limit unless a single record itself is larger (which is reported as an error).
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "public-conversation-v1"
DEFAULT_OUTPUT = DATA / "range-index.json"
SCHEMA_VERSION = 2
DEFAULT_RANGE_BYTES = 64 * 1024


def split_records(payload: bytes, shard_name: str) -> list[tuple[int, int]]:
    """Return (offset, length) for complete UTF-8 records separated by blank lines."""
    records: list[tuple[int, int]] = []
    # Parse by byte-level blank-line delimiters while preserving exact offsets.
    start = 0
    position = 0
    for line in payload.splitlines(keepends=True):
        line_end = position + len(line)
        if not line.strip():
            if start < line_end:
                records.append((start, line_end - start))
            start = line_end
        position = line_end
    if start < len(payload):
        records.append((start, len(payload) - start))
    if not records and payload:
        records.append((0, len(payload)))
    for index, (offset, length) in enumerate(records, 1):
        try:
            text = payload[offset:offset + length].decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ValueError(f"{shard_name} record {index}: invalid UTF-8") from exc
        turns = [line for line in text.replace("\r\n", "\n").replace("\r", "\n").splitlines() if line.strip()]
        if len(turns) not in (2, 4):
            raise ValueError(f"{shard_name} record {index}: expected 2 or 4 turns, found {len(turns)}")
        for turn_index, turn in enumerate(turns):
            role = "user" if turn_index % 2 == 0 else "sherlock"
            if not turn.startswith(role + ": ") or not turn[len(role) + 2:].strip():
                raise ValueError(f"{shard_name} record {index}: invalid {role} turn")
    return records


def make_range_blocks(records: list[tuple[int, int]], max_bytes: int, shard_name: str) -> list[dict]:
    blocks: list[dict] = []
    current_ids: list[int] = []
    current_start = 0
    current_end = 0
    for record_id, (offset, length) in enumerate(records):
        end = offset + length
        if length > max_bytes:
            raise ValueError(f"{shard_name} record {record_id} is {length} bytes, above range limit {max_bytes}")
        if current_ids and end - current_start > max_bytes:
            blocks.append({"start": current_start, "end": current_end, "record_count": len(current_ids)})
            current_ids = []
        if not current_ids:
            current_start = offset
        current_end = end
        current_ids.append(record_id)
    if current_ids:
        blocks.append({"start": current_start, "end": current_end, "record_count": len(current_ids)})
    return blocks


def index_split(data_dir: Path, split: str, shards: list[dict], max_bytes: int) -> dict:
    output = []
    expected_prefix = split + "-"
    for shard in shards:
        name = shard.get("path", "")
        if Path(name).name != name or not name.startswith(expected_prefix) or not name.endswith(".txt"):
            raise ValueError(f"Unsafe or unexpected {split} shard path: {name!r}")
        payload = (data_dir / name).read_bytes()
        digest = hashlib.sha256(payload).hexdigest()
        if len(payload) != shard["bytes"] or digest != shard["sha256"]:
            raise ValueError(f"{name}: source shard size or SHA-256 does not match manifest")
        records = split_records(payload, name)
        if len(records) != shard["examples"]:
            raise ValueError(f"{name}: expected {shard['examples']} records, found {len(records)}")
        output.append({
            "path": name,
            "bytes": len(payload),
            "sha256": digest,
            "examples": len(records),
            "ranges": [
                {**block, "sha256": hashlib.sha256(payload[block["start"]:block["end"]]).hexdigest()}
                for block in make_range_blocks(records, max_bytes, name)
            ],
        })
    return {"examples": sum(shard["examples"] for shard in output), "shards": output}


def build_index(manifest: dict, max_bytes: int, data_dir: Path, dataset_revision: str, model_compatibility: str) -> dict:
    return {
        "schema": "sherlock-conversation-byte-range-index",
        "schema_version": SCHEMA_VERSION,
        "corpus": manifest["corpus"],
        "dataset_revision": dataset_revision,
        "model_compatibility": model_compatibility,
        "range_block_max_bytes": max_bytes,
        "train": index_split(data_dir, "train", manifest["train_shards"], max_bytes),
        "validation": index_split(data_dir, "validation", manifest["validation_shards"], max_bytes),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--range-bytes", type=int, default=DEFAULT_RANGE_BYTES)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--data-dir", type=Path, default=DATA)
    parser.add_argument("--dataset-revision", default="sherlock-public-conversation-v1-2026-12")
    parser.add_argument("--model-compatibility", default="sherlock-conversation-corpus-v1-model-2026-12")
    args = parser.parse_args()
    if args.range_bytes < 1024:
        raise SystemExit("--range-bytes must be at least 1024")
    manifest = json.loads((args.data_dir / "manifest.json").read_text(encoding="utf-8"))
    output = args.output or (args.data_dir / "range-index.json")
    index = build_index(manifest, args.range_bytes, args.data_dir, args.dataset_revision, args.model_compatibility)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(index, separators=(",", ":"), ensure_ascii=False) + "\n", encoding="utf-8")
    records = index["train"]["examples"] + index["validation"]["examples"]
    blocks = sum(len(shard["ranges"]) for split in ("train", "validation") for shard in index[split]["shards"])
    print(f"PASS: indexed {records:,} complete records into {blocks:,} range blocks")
    print(f"PASS: range blocks are <= {args.range_bytes:,} bytes; source shards unchanged")
    print(f"Wrote {output}")


if __name__ == "__main__":
    main()
