#!/usr/bin/env python3
"""Compare generated and committed conversation range indexes with precise diagnostics."""
from __future__ import annotations
import json
import sys
from pathlib import Path

generated = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
committed = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))

def fail(message: str) -> None:
    print("RANGE INDEX MISMATCH: " + message)
    raise SystemExit(1)

for key in ("schema", "schema_version", "corpus", "dataset_revision", "model_compatibility", "range_block_max_bytes"):
    if generated.get(key) != committed.get(key):
        fail(f"top-level {key}: generated={generated.get(key)!r}, committed={committed.get(key)!r}")

for split in ("train", "validation"):
    expected = generated[split]
    actual = committed[split]
    if expected.get("examples") != actual.get("examples"):
        fail(f"{split} example total differs")
    if len(expected.get("shards", [])) != len(actual.get("shards", [])):
        fail(f"{split} shard count differs")
    for shard_index, (left, right) in enumerate(zip(expected["shards"], actual["shards"])):
        name = left["path"]
        for field in ("path", "bytes", "sha256", "examples"):
            if left.get(field) != right.get(field):
                fail(f"{name} field {field}: generated={left.get(field)!r}, committed={right.get(field)!r}")
        if left.get("records") != right.get("records"):
            for record_index, (a, b) in enumerate(zip(left["records"], right["records"])):
                if a != b:
                    fail(f"{name} record {record_index}: generated={a}, committed={b}")
            fail(f"{name} record count differs")
        if len(left.get("ranges", [])) != len(right.get("ranges", [])):
            fail(f"{name} range block count differs")
        for block_index, (a, b) in enumerate(zip(left["ranges"], right["ranges"])):
            if a != b:
                fail(f"{name} range block {block_index}: generated={a}, committed={b}")
print("PASS: committed range index exactly matches regenerated metadata")
