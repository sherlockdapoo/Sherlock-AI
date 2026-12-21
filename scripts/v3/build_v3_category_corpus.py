#!/usr/bin/env python3
"""Build isolated, provenance-preserving category datasets for Sherlock AI V3."""
from __future__ import annotations
import argparse, hashlib, json, re, time, shutil
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
V21 = ROOT / "data" / "public-conversation-v2.1"
V1 = ROOT / "data" / "public-conversation-v1"
V2 = ROOT / "data" / "public-conversation-v2"
OUT = ROOT / "data" / "public-v3"
SHARD_MAX_BYTES = 512 * 1024
SOURCES = {
    "meta_math": ("meta-math/MetaMathQA", "aa4f34d3d2d3231299b5b03d9b3e5a20da45aa18", "MIT"),
    "gsm8k": ("openai/gsm8k", "740312add88f781978c0658806c59bc2815b9866", "MIT"),
    "ai2_arc": ("allenai/ai2_arc", "210d026faf9955653af8916fad021475a3f00453", "CC-BY-SA-4.0"),
    "commonsense_qa": ("tau/commonsense_qa", "94630fe30dad47192a8546eb75f094926d47e155", "MIT"),
    "babi_nli": ("tasksource/babi_nli", "f8d061148ea5612c32b87a4a635c5697bbd4ecfe", "BSD"),
    "mbpp": ("google-research-datasets/mbpp", "4bb6404fdc6cacfda99d4ac4205087b89d32030c", "CC-BY-4.0"),
    "apps": ("codeparrot/apps", "21e74ddf8de1a21436da12e3e653065c5213e9d1", "MIT"),
}
BABI_CONFIGS = [
    "agents-motivations", "basic-coreference", "basic-deduction", "basic-induction",
    "compound-coreference", "conjunction", "counting", "indefinite-knowledge",
    "lists-sets", "path-finding", "positional-reasoning", "simple-negation",
    "single-supporting-fact", "size-reasoning", "three-arg-relations",
    "three-supporting-facts", "time-reasoning", "two-arg-relations",
    "two-supporting-facts", "yes-no-questions",
]
PII = re.compile(r"(?:\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b|\b(?:\+?\d[\d .()/-]{7,}\d)\b|https?://\S+|www\.\S+)", re.I)
UNSUITABLE = re.compile(r"\b(suicide|suicidal|self[- ]harm|self[- ]injur\w*|overdose|sexual|porn|nudity|rape|molest|weapon|firearm|gun|knife|bomb|ammunition|explosive|gambling|betting|illegal drug|cocaine|heroin|methamphetamine|marijuana|cannabis|alcohol|vape|nicotine|violence|violent|murder|assault|stab|shoot|blood|gore|torture|kidnap|terrorism|terrorist|attack|abuse|threat|harassment|hate speech|human trafficking)\b", re.I)

def clean(value):
    return re.sub(r"\s+", " ", str(value or "").replace("\x00", " ")).strip()

def normalise(value):
    value = clean(value).lower().replace("’", "'")
    value = re.sub(r"https?://\S+|www\.\S+", " URL ", value)
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]+", " ", value)).strip()

def stable_bucket(value, modulus=10):
    digest = hashlib.sha256(str(value).encode("utf-8")).hexdigest()
    return int(digest[:8], 16) % modulus

class CategoryWriter:
    def __init__(self, category):
        self.category = category
        self.directory = OUT / category
        self.directory.mkdir(parents=True, exist_ok=True)
        self.shards = {split: [] for split in ("train", "validation", "test")}
        self.counts, self.audit = Counter(), Counter()
        self.seen_prompts, self.seen_pairs, self.current = set(), set(), {}

    def _open(self, split):
        state = self.current.get(split)
        if state:
            return state
        index = len(self.shards[split]) + 1
        path = self.directory / f"{split}-{index:04d}.txt"
        provenance = self.directory / f"{split}-{index:04d}.provenance.jsonl"
        state = {"path": path, "provenance": provenance, "text": path.open("wb"),
                 "meta": provenance.open("w", encoding="utf-8"), "bytes": 0, "examples": 0}
        self.current[split] = state
        return state

    def _close(self, split):
        state = self.current.pop(split, None)
        if not state:
            return
        state["text"].close()
        state["meta"].close()
        raw = state["path"].read_bytes()
        provenance_raw = state["provenance"].read_bytes()
        self.shards[split].append({
            "path": str(state["path"].relative_to(OUT)),
            "provenance": str(state["provenance"].relative_to(OUT)),
            "examples": state["examples"], "bytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(),
            "provenance_bytes": len(provenance_raw),
            "provenance_sha256": hashlib.sha256(provenance_raw).hexdigest()
        })

    def add(self, split, prompt, response, source, source_id, license_name, extra=None):
        if split not in self.shards:
            raise ValueError(f"Unsupported split: {split}")
        prompt, response = clean(prompt), clean(response)
        if len(prompt) < 2 or not response:
            self.audit["empty_or_short"] += 1
            return
        if len(prompt) > 6000 or len(response) > 6000:
            self.audit["too_long"] += 1
            return
        joined = prompt + " " + response
        if PII.search(joined):
            self.audit["possible_pii_or_link"] += 1
            return
        if UNSUITABLE.search(joined):
            self.audit["unsuitable_content"] += 1
            return
        pnorm, rnorm = normalise(prompt), normalise(response)
        prompt_hash = hashlib.sha256(pnorm.encode()).hexdigest()
        pair_hash = hashlib.sha256((pnorm + "\n" + rnorm).encode()).hexdigest()
        if not pnorm or prompt_hash in self.seen_prompts or pair_hash in self.seen_pairs:
            self.audit["duplicate_or_empty_prompt"] += 1
            return
        self.seen_prompts.add(prompt_hash)
        self.seen_pairs.add(pair_hash)
        block = f"user: {prompt}\nsherlock: {response}\n\n".encode("utf-8")
        state = self._open(split)
        if state["examples"] and state["bytes"] + len(block) > SHARD_MAX_BYTES:
            self._close(split)
            state = self._open(split)
        state["text"].write(block)
        state["meta"].write(json.dumps({
            "source": source, "source_id": str(source_id), "dataset": (extra or {}).get("dataset", source),
            "upstream_revision": (extra or {}).get("upstream_revision"), "license": license_name,
            "category": self.category, "split": split, **(extra or {})
        }, ensure_ascii=False) + "\n")
        state["bytes"] += len(block)
        state["examples"] += 1
        self.counts[split] += 1

    def finish(self):
        for split in list(self.current):
            self._close(split)
        return {"train_examples": self.counts["train"], "validation_examples": self.counts["validation"],
                "test_examples": self.counts["test"], "shards": self.shards, "audit": dict(self.audit)}

def load_rows(repo, config, split, revision):
    from datasets import load_dataset
    return load_dataset(repo, config, split=split, streaming=True, revision=revision)

def choices_text(choices):
    if isinstance(choices, dict):
        return [(str(k), clean(v)) for k, v in zip(choices.get("label", []), choices.get("text", []))]
    return []

def read_conversation_provenance(path, expected, sources):
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if len(rows) != expected:
        raise RuntimeError(f"Conversation provenance count mismatch in {path.name}: {len(rows)} != {expected}")
    for index, row in enumerate(rows):
        if row.get("row") != index:
            raise RuntimeError(f"Conversation provenance row index mismatch in {path.name} at {index}")
        source = row.get("source")
        info = sources.get(source)
        if not info or row.get("dataset") != info.get("dataset") or row.get("license") != info.get("license") or not info.get("revision"):
            raise RuntimeError(f"Conversation provenance source/licence/revision mismatch in {path.name} row {index}")
    return rows

def build_conversation(writer):
    combined = json.loads((V21 / "manifest.json").read_text(encoding="utf-8"))
    v1_manifest = json.loads((V1 / "manifest.json").read_text(encoding="utf-8"))
    v2_manifest = json.loads((V2 / "manifest.json").read_text(encoding="utf-8"))
    conversation_source_info = combined.get("sources", {})
    for split in ("train", "validation"):
        v1_count = int(v1_manifest[f"{split}_examples"])
        v2_count = int(v2_manifest[f"{split}_examples"])
        v1_shard_count = len(v1_manifest[f"{split}_shards"])
        v2_shard_count = len(v2_manifest[f"{split}_shards"])
        combined_shards = combined[f"{split}_shards"]
        if v1_count + v2_count != int(combined[f"{split}_examples"]):
            raise RuntimeError(f"V2.1 {split} source counts do not reconcile.")
        if v1_shard_count + v2_shard_count != len(combined_shards):
            raise RuntimeError(f"V2.1 {split} original shard boundaries do not reconcile.")
        provenance = {
            "v2": read_conversation_provenance(V21 / f"{split}-v2.provenance.jsonl", v2_count, conversation_source_info),
            "v1": read_conversation_provenance(V21 / f"{split}-v1.provenance.jsonl", v1_count, conversation_source_info),
        }
        row_indices = {"v2": 0, "v1": 0}
        for shard_index, shard in enumerate(combined_shards):
            version = "v2" if shard_index < v2_shard_count else "v1"
            raw = (V21 / shard["path"]).read_bytes()
            if hashlib.sha256(raw).hexdigest() != shard["sha256"]:
                raise RuntimeError(f"V2.1 shard checksum mismatch: {shard['path']}")
            blocks = [b.strip() for b in raw.decode("utf-8").split("\n\n") if b.strip()]
            if len(blocks) != shard["examples"]:
                raise RuntimeError(f"V2.1 shard record count mismatch: {shard['path']}")
            for block in blocks:
                lines = block.splitlines()
                if len(lines) != 2 or not lines[0].lower().startswith("user:") or not lines[1].lower().startswith("sherlock:"):
                    writer.audit["malformed_v2_1_record"] += 1
                    continue
                index = row_indices[version]
                if index >= len(provenance[version]):
                    raise RuntimeError(f"V2.1 {version} provenance ended before its text shards.")
                source_row = provenance[version][index]
                row_indices[version] += 1
                source = source_row["source"]
                source_info = conversation_source_info[source]
                source_id = source_row.get("source_id") or source_row.get("conversation_id") or str(source_row["row"])
                extra = {
                    "dataset": source_row["dataset"],
                    "upstream_revision": source_info["revision"],
                    "upstream_split": source_row.get("source_split"),
                    "source_split": source_row.get("source_split"),
                    "conversation_id": source_row.get("conversation_id"),
                }
                writer.add(split, lines[0][5:], lines[1][8:], source, source_id, source_row["license"], extra)
        if row_indices["v2"] != v2_count or row_indices["v1"] != v1_count:
            raise RuntimeError(f"V2.1 {split} text/provenance rows do not reconcile.")
    writer.audit["source_shards_verified"] += len(combined["train_shards"]) + len(combined["validation_shards"])
    writer.audit["source_provenance_rows_verified"] += int(combined["train_examples"]) + int(combined["validation_examples"])

def build_math(writer):
    repo, revision, license_name = SOURCES["meta_math"]
    for row in load_rows(repo, None, "train", revision):
        question = clean(row.get("original_question") or row.get("query"))
        split = "validation" if stable_bucket(question) == 0 else "train"
        writer.add(split, row.get("query"), row.get("response"), repo,
                   question, license_name, {"dataset": repo, "upstream_revision": revision, "upstream_split": "train"})
    repo, revision, license_name = SOURCES["gsm8k"]
    for row in load_rows(repo, "main", "test", revision):
        writer.add("test", row.get("question"), row.get("answer"), repo,
                   row.get("question"), license_name, {"dataset": repo, "upstream_revision": revision, "upstream_split": "test"})

def build_science(writer):
    repo, revision, license_name = SOURCES["ai2_arc"]
    for config in ("ARC-Challenge", "ARC-Easy"):
        for split in ("train", "validation", "test"):
            for row in load_rows(repo, config, split, revision):
                options = choices_text(row.get("choices"))
                answer = str(row.get("answerKey") or "")
                response = next((text for label, text in options if label == answer), "")
                prompt = "Science question: " + clean(row.get("question")) + "\nChoices: " + "; ".join(f"{k}. {v}" for k, v in options)
                writer.add(split, prompt, response, repo, row.get("id"), license_name, {"dataset": repo, "upstream_revision": revision, "upstream_split": split, "config": config})

def build_commonsense(writer):
    repo, revision, license_name = SOURCES["commonsense_qa"]
    for split in ("train", "validation", "test"):
        for row in load_rows(repo, None, split, revision):
            options = choices_text(row.get("choices"))
            answer = str(row.get("answerKey") or "")
            response = next((text for label, text in options if label == answer), "")
            prompt = "Commonsense question: " + clean(row.get("question")) + "\nChoices: " + "; ".join(f"{k}. {v}" for k, v in options)
            writer.add(split, prompt, response, repo, row.get("id"), license_name, {"dataset": repo, "upstream_revision": revision, "upstream_split": split})

def build_logic(writer):
    repo, revision, license_name = SOURCES["babi_nli"]
    for config in BABI_CONFIGS:
        for split in ("train", "validation", "test"):
            for row in load_rows(repo, config, split, revision):
                label = row.get("label")
                response = ("entailed" if label == 1 else "not entailed") if isinstance(label, int) else str(label).replace("-", " ")
                prompt = "Premise: " + clean(row.get("premise")) + "\nHypothesis: " + clean(row.get("hypothesis")) + "\nDoes the hypothesis follow from the premise?"
                writer.add(split, prompt, response, repo, row.get("idx"), license_name, {"dataset": repo, "upstream_revision": revision, "upstream_split": split, "config": config})

def build_coding(writer):
    repo, revision, license_name = SOURCES["mbpp"]
    for split in ("train", "validation", "test"):
        for row in load_rows(repo, "full", split, revision):
            writer.add(split, row.get("text"), row.get("code"), repo, row.get("task_id"),
                       license_name, {"dataset": repo, "upstream_revision": revision, "upstream_split": split, "config": "full"})

    # APPS adds a small, independently licensed set of human-curated coding
    # problems. Only its upstream training split is re-split deterministically;
    # the original APPS test split is never imported into training.
    import json as _json
    repo, revision, license_name = SOURCES["apps"]
    for row in load_rows(repo, None, "train", revision):
        try:
            solutions = _json.loads(row.get("solutions") or "[]")
        except (TypeError, ValueError):
            writer.audit["apps_invalid_solutions"] += 1
            continue
        if isinstance(solutions, str):
            solutions = [solutions]
        solution = next((clean(item) for item in solutions if clean(item)), "")
        question = clean(row.get("question"))
        if not solution:
            writer.audit["apps_missing_solution"] += 1
            continue
        split = "validation" if stable_bucket("apps:" + question) == 0 else "train"
        prompt = "Write a Python solution for this programming problem:\\n" + question
        if row.get("starter_code"):
            prompt += "\\nStarter code:\\n" + clean(row["starter_code"])
        writer.add(split, prompt, solution, repo, row.get("problem_id"), license_name,
                   {"dataset": repo, "upstream_revision": revision, "upstream_split": "train",
                    "difficulty": clean(row.get("difficulty")), "source_url": clean(row.get("url"))})

def main():
    global OUT
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    OUT = args.output.resolve()
    OUT.mkdir(parents=True, exist_ok=True)
    for category_id in ("conversation", "mathematics", "science", "commonsense_reasoning", "logical_reasoning", "coding"):
        shutil.rmtree(OUT / category_id, ignore_errors=True)
    for generated in ("manifest.json", "ATTRIBUTION.md", "tokenizer.json"):
        (OUT / generated).unlink(missing_ok=True)
    started = time.time()
    builders = {"conversation": build_conversation, "mathematics": build_math,
                "science": build_science, "commonsense_reasoning": build_commonsense,
                "logical_reasoning": build_logic, "coding": build_coding}
    manifest = {
        "schema": "sherlock-v3-dataset-manifest", "schema_version": 1,
        "dataset_revision": "sherlock-v3-categories-2026-12-21",
        "status": "built-needs-full-validation-and-shared-tokenizer",
        "shard_max_bytes": SHARD_MAX_BYTES,
        "sources": {key: {"repo": value[0], "revision": value[1], "license": value[2]} for key, value in SOURCES.items()},
        "conversation_v2_1_sources": json.loads((V21 / "manifest.json").read_text(encoding="utf-8")).get("sources", {}),
        "categories": {}
    }
    for category, builder in builders.items():
        print(json.dumps({"event": "category-start", "category": category}), flush=True)
        writer = CategoryWriter(category)
        builder(writer)
        result = writer.finish()
        if result["train_examples"] < 1 or result["validation_examples"] < 1:
            raise RuntimeError(f"{category} has no train or validation records; refusing partial build.")
        manifest["categories"][category] = result
        print(json.dumps({"event": "category-finished", "category": category,
                          "train": result["train_examples"], "validation": result["validation_examples"],
                          "test": result["test_examples"]}), flush=True)
    manifest["duration_seconds"] = round(time.time() - started, 2)
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    lines = ["# Sherlock AI V3 dataset attribution", "",
             "No single blanket licence is asserted. Preserve each source licence and provenance sidecar.", "",
             "| Source | Licence |", "|---|---|"]
    for value in SOURCES.values():
        lines.append(f"| [{value[0]}](https://huggingface.co/datasets/{value[0]}) | {value[2]} |")
    lines.extend(["| Existing V2.1 conversation corpus | Mixed; see its ATTRIBUTION.md |", "",
                  "Validation and test splits are never used for gradient updates."])
    (OUT / "ATTRIBUTION.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"event": "v3-build-complete", "categories": len(manifest["categories"]),
                      "duration_seconds": manifest["duration_seconds"]}), flush=True)

if __name__ == "__main__":
    main()
