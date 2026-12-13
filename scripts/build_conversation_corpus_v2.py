#!/usr/bin/env python3
"""Build Sherlock AI corpus v2 from pinned human-to-human English dialogue sources."""
from __future__ import annotations
import hashlib, heapq, json, re, time
from collections import Counter, defaultdict
from pathlib import Path
from datasets import load_dataset

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "public-conversation-v2"
V1 = ROOT / "data" / "public-conversation-v1"
SHARD_MAX_BYTES = 256 * 1024

SOURCES = {
    "taskmaster1_woz": {
        "repo": "google-research-datasets/taskmaster1",
        "revision": "fc239783e6ac1e54298bed211c787cc223f647de",
        "license": "CC-BY-4.0",
        "description": "Taskmaster-1 two-person spoken Wizard-of-Oz dialogues only; self-dialog subset excluded.",
        "configs": ["woz_dialogs"], "cap_train": 5000, "cap_validation": 400,
    },
    "taskmaster2": {
        "repo": "google-research-datasets/taskmaster2",
        "revision": "e1e7b4aae68fae49c9dcd010745ecfe80bb16d75",
        "license": "CC-BY-4.0",
        "description": "Taskmaster-2 spoken two-person Wizard-of-Oz dialogues.",
        "configs": ["flights", "food-ordering", "hotels", "movies", "music", "restaurant-search", "sports"],
        "cap_train": 8000, "cap_validation": 600,
    },
    "redial": {
        "repo": "community-datasets/re_dial",
        "revision": "eb588549012bdebd7283d5cb0ca86057f62d6832",
        "license": "CC-BY-4.0",
        "description": "ReDial dialogues between paired human workers recommending films to one another.",
        "configs": ["default"], "cap_train": 3500, "cap_validation": 300,
    },
    "ami_meetings": {
        "repo": "lance-format/ami-meeting-corpus-lance",
        "revision": "24ce38c2f93f8d22a8d3f924a9e0f932f6e91361",
        "license": "CC-BY-4.0",
        "description": "AMI Meeting Corpus human multi-party meeting transcripts; utterances grouped by meeting and ordered by time.",
        "configs": ["default"], "cap_train": 5000, "cap_validation": 400,
    },
    "claire_english": {
        "repo": "OpenLLM-France/Claire-Dialogue-English-CC-BY-SA",
        "revision": "3704bf27bb314a8f89f3c476246f0bc8a0e79922",
        "license": "CC-BY-SA-4.0",
        "description": "Claire English Dialogue Dataset non-NC subset; speaker-labelled human dialogue transcripts. Share-alike terms retained.",
        "configs": ["default"], "cap_train": 7000, "cap_validation": 500,
    },
}

MATH = re.compile(r"\b(math(?:ematics)?|arithmetic|algebra|geometry|trigonometry|calculus|equation|inequality|solve for|calculate|calculation|compute|percentage|percentages|fractions?|decimals?|multiply|multiplication|division|divide by|divided by|square root|cube root|integral|derivative|probability|statistics|perimeter|area of|volume of|unit conversion|number sequence|sequence of numbers|sum of|difference between|product of|quotient|factorial|prime number|times table)\b", re.I)
PII = re.compile(r"(?:\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b|\b(?:\+?\d[\d .()/-]{7,}\d)\b|\b(?:https?://|www\.)\S+)", re.I)
UNSUITABLE = re.compile(r"\b(suicide|suicidal|self[- ]harm|self[- ]injur\w*|overdose|cutting myself|cut myself|hurt myself|end my life|want to die|sex|sexual|nudity|nude|rape|molest|erotic|porn|explicit|weapon|firearm|gun|rifle|pistol|knife|bomb|ammunition|explosive|gambling|sports betting|betting|drug|cocaine|heroin|methamphetamine|marijuana|cannabis|alcohol|beer|wine|vodka|cigarette|vape|nicotine|violence|violent|murder|assault|stab|shoot|blood|gore|torture|kidnap|terrorism|terrorist|attack\w*|abuse|threat|harassment|hate speech|how to kill|kill someone|human trafficking|stunt challenge)\b", re.I)
MARKUP = re.compile(r"<(?:image|gif|audio|video|attachment|tool|function)[^>]*>|<extra_id_\d+>", re.I)
SPEAKER_LINE = re.compile(r"^\s*\[speaker([A-Za-z0-9_-]+):\]\s*(.*?)\s*$", re.I)

def clean(value):
    return re.sub(r"\s+", " ", str(value or "").replace("\x00", " ")).strip()

def norm(value):
    value = clean(value).lower().replace("’", "'")
    value = re.sub(r"https?://\S+|www\.\S+", " URL ", value)
    value = re.sub(r"\b\d+\b", " NUM ", value)
    return re.sub(r"[^a-z0-9 ]+", " ", value).strip()

def conversation_split(conversation_id, validation_pct=10):
    digest = hashlib.sha256(str(conversation_id).encode()).hexdigest()
    return "validation" if int(digest[:8], 16) % 100 < validation_pct else "train"

def reject(prompt, response):
    if not prompt or not response or len(prompt) < 2 or len(response) < 2: return "empty_or_too_short"
    if len(prompt) > 5000 or len(response) > 5000: return "too_long"
    text = prompt + " " + response
    if MATH.search(text): return "math_content"
    if PII.search(text): return "possible_personal_data_or_link"
    if UNSUITABLE.search(text): return "unsuitable_content"
    if MARKUP.search(text): return "unsupported_markup"
    if re.search(r"(.)\1{14,}", text): return "repeated_character_noise"
    if len(set(response.lower())) <= 2 and len(response) > 12: return "low_information_response"
    return None

def pairs_from_turns(turns, source, repo, license_name, conversation_id, split, audit):
    cleaned = []
    for turn in turns:
        if isinstance(turn, dict):
            speaker = clean(turn.get("speaker") or turn.get("speaker_id") or turn.get("role") or turn.get("author")).upper()
            text = clean(turn.get("text") or turn.get("utterance") or turn.get("content"))
        else:
            try: speaker, text = clean(turn[0]).upper(), clean(turn[1])
            except Exception: continue
        if not speaker or not text: continue
        if cleaned and cleaned[-1][0] == speaker:
            cleaned[-1] = (speaker, clean(cleaned[-1][1] + " " + text))
        else:
            cleaned.append((speaker, text))
    if len(cleaned) < 2:
        audit["conversations_too_short"] += 1
        return []
    result, history = [], []
    role_map = {}
    for speaker, text in cleaned:
        if speaker not in role_map:
            role_map[speaker] = "User" if not role_map else "Assistant"
        if history and speaker != history[-1][0]:
            prompt = "Conversation so far: " + " | ".join(
                role_map.get(s, "User") + ": " + t for s, t in history[-8:])
            reason = reject(prompt, text)
            if reason:
                audit[reason] += 1
            else:
                result.append({
                    "source": source, "dataset": repo, "license": license_name,
                    "source_split": "train", "split": split, "conversation_id": str(conversation_id),
                    "prompt": prompt, "response": text,
                })
        history.append((speaker, text))
    return result

def load_rows(repo, config, split, revision):
    return load_dataset(repo, config, split=split, streaming=True,
                        revision=revision, trust_remote_code=True)

class CandidateReservoir:
    """Bound memory while still scanning every upstream conversation."""
    def __init__(self, cfg, multiplier=3):
        self.limits = {"train": cfg["cap_train"] * multiplier,
                       "validation": cfg["cap_validation"] * multiplier}
        self.heaps = {"train": [], "validation": []}
        self.total = 0
        self.serial = 0

    def add_many(self, rows):
        for item in rows:
            self.total += 1
            split = item["split"]
            priority = int(hashlib.sha256(
                (item["conversation_id"] + item["prompt"]).encode()).hexdigest()[:16], 16)
            heap = self.heaps[split]
            entry = (-priority, self.serial, item)
            self.serial += 1
            if len(heap) < self.limits[split]:
                heapq.heappush(heap, entry)
            elif -priority > heap[0][0]:
                heapq.heapreplace(heap, entry)

    def items(self):
        return [entry[2] for split in ("train", "validation") for entry in self.heaps[split]]

    def __len__(self):
        return sum(len(heap) for heap in self.heaps.values())

def process_taskmaster(source, cfg, audit):
    out = CandidateReservoir(cfg)
    for config in cfg["configs"]:
        for row in load_rows(cfg["repo"], config, "train", cfg["revision"]):
            audit["rows_scanned"] += 1
            cid = clean(row.get("conversation_id")) or hashlib.sha256(
                json.dumps(row, sort_keys=True, default=str).encode()).hexdigest()
            split = conversation_split(cid)
            out.add_many(pairs_from_turns(row.get("utterances") or [], source, cfg["repo"],
                                           cfg["license"], cid, split, audit))
    return out

def process_redial(source, cfg, audit):
    out = CandidateReservoir(cfg)
    for row in load_rows(cfg["repo"], "default", "train", cfg["revision"]):
        audit["rows_scanned"] += 1
        cid = str(row.get("conversationId", ""))
        turns = sorted(row.get("messages") or [], key=lambda x: int(x.get("timeOffset", 0)))
        out.add_many(pairs_from_turns(
            [{"speaker": str(t.get("senderWorkerId")), "text": t.get("text")} for t in turns],
            source, cfg["repo"], cfg["license"], cid, conversation_split(cid), audit))
    return out

def process_ami(source, cfg, audit):
    meetings = defaultdict(list)
    for row in load_rows(cfg["repo"], "default", "train", cfg["revision"]):
        audit["rows_scanned"] += 1
        text = clean(row.get("search_text"))
        if text:
            meetings[clean(row.get("meeting_id"))].append(
                (int(row.get("begin_cs") or 0), clean(row.get("speaker_id")), text))
    out = CandidateReservoir(cfg)
    for cid, utterances in meetings.items():
        utterances.sort(key=lambda x: x[0])
        split = conversation_split(cid)
        out.add_many(pairs_from_turns(
            [{"speaker": speaker, "text": text} for _, speaker, text in utterances],
            source, cfg["repo"], cfg["license"], cid, split, audit))
    audit["conversations_scanned"] += len(meetings)
    return out

def process_claire(source, cfg, audit):
    out = CandidateReservoir(cfg)
    for row in load_rows(cfg["repo"], "default", "train", cfg["revision"]):
        audit["rows_scanned"] += 1
        transcript = str(row.get("text") or "")
        turns = []
        for line in transcript.splitlines():
            match = SPEAKER_LINE.match(line)
            if match:
                text = clean(match.group(2))
                if text and not re.fullmatch(r"\[(?:vocalsound|gap|disfmarker)\]", text, re.I):
                    turns.append({"speaker": match.group(1), "text": text})
        if len(turns) < 2:
            audit["malformed_transcripts"] += 1
            continue
        cid = hashlib.sha256(transcript.encode("utf-8")).hexdigest()
        out.add_many(pairs_from_turns(turns, source, cfg["repo"], cfg["license"],
                                      cid, conversation_split(cid), audit))
    return out

def simhash(value):
    tokens = re.findall(r"[a-z0-9]+", value.lower())
    if len(tokens) < 5: return -1
    weights = [0] * 64
    for token in tokens:
        digest = int(hashlib.blake2b(token.encode(), digest_size=8).hexdigest(), 16)
        for bit in range(64):
            weights[bit] += 1 if (digest >> bit) & 1 else -1
    return sum(1 << bit for bit, weight in enumerate(weights) if weight >= 0)

def read_v1_prompts():
    prompts, fingerprints = set(), []
    if not V1.exists(): return prompts, fingerprints
    for shard in list(V1.glob("train-*.txt")) + list(V1.glob("validation-*.txt")):
        for block in re.split(r"\n{2,}", shard.read_text(encoding="utf-8", errors="replace")):
            lines = block.strip().splitlines()
            if lines and lines[0].lower().startswith("user:"):
                prompt = norm(lines[0][5:])
                prompts.add(hashlib.sha256(prompt.encode()).hexdigest())
                fingerprint = simhash(prompt)
                if fingerprint >= 0: fingerprints.append(fingerprint)
    return prompts, fingerprints

def write_shards(split, items):
    OUT.mkdir(parents=True, exist_ok=True)
    for stale in OUT.glob(f"{split}-[0-9][0-9][0-9][0-9].txt"): stale.unlink()
    shards, current, size = [], [], 0
    provenance = OUT / f"{split}.provenance.jsonl"
    def flush():
        nonlocal current, size
        if not current: return
        name = f"{split}-{len(shards)+1:04d}.txt"
        payload = "".join(current).encode("utf-8")
        (OUT / name).write_bytes(payload)
        shards.append({"path": name, "examples": len(current), "bytes": len(payload),
                       "sha256": hashlib.sha256(payload).hexdigest()})
        current, size = [], 0
    with provenance.open("w", encoding="utf-8") as pf:
        for index, item in enumerate(items):
            block = f"user: {item['prompt']}\nsherlock: {item['response']}\n\n"
            encoded = block.encode("utf-8")
            if current and size + len(encoded) > SHARD_MAX_BYTES: flush()
            current.append(block); size += len(encoded)
            pf.write(json.dumps({
                "row": index, "source": item["source"], "dataset": item["dataset"],
                "license": item["license"], "source_split": item["source_split"], "split": item["split"],
                "conversation_id": item["conversation_id"],
            }, ensure_ascii=False) + "\n")
    flush()
    if sum(s["examples"] for s in shards) != len(items): raise RuntimeError(f"{split} shard count mismatch")
    if any(s["bytes"] > SHARD_MAX_BYTES for s in shards): raise RuntimeError(f"{split} contains oversized shard")
    return shards

def main():
    started = time.time()
    audits = {name: Counter() for name in SOURCES}
    source_errors, candidates = {}, []
    processors = {
        "taskmaster1_woz": process_taskmaster, "taskmaster2": process_taskmaster,
        "redial": process_redial, "ami_meetings": process_ami, "claire_english": process_claire,
    }
    for name, cfg in SOURCES.items():
        try:
            print(json.dumps({"event": "source-start", "source": name, "revision": cfg["revision"]}), flush=True)
            reservoir = processors[name](name, cfg, audits[name])
            audits[name]["candidate_examples"] = reservoir.total
            audits[name]["reservoir_kept"] = len(reservoir)
            audits[name]["reservoir_dropped"] = reservoir.total - len(reservoir)
            candidates.extend(reservoir.items())
            print(json.dumps({"event": "source-finished", "source": name,
                              "rows_scanned": audits[name]["rows_scanned"], "candidate_examples": reservoir.total, "reservoir_kept": len(reservoir)}), flush=True)
        except Exception as exc:
            source_errors[name] = f"{type(exc).__name__}: {exc}"
            print(json.dumps({"event": "source-error", "source": name, "error": source_errors[name]}), flush=True)
    if source_errors:
        raise RuntimeError("Refusing partial corpus build; source errors: " + json.dumps(source_errors, sort_keys=True))
    if any(audits[name]["rows_scanned"] == 0 or audits[name]["candidate_examples"] == 0 for name in SOURCES):
        raise RuntimeError("Refusing partial corpus build; at least one of the five approved sources produced no candidates.")
    candidates.sort(key=lambda x: (0 if x["split"] == "validation" else 1,
                                   x["source"], hashlib.sha256(
                                       (x["conversation_id"] + x["prompt"]).encode()).hexdigest()))
    seen_prompts, fingerprints = read_v1_prompts()
    seen_pairs, bands = set(), [defaultdict(list) for _ in range(4)]
    for index, fingerprint in enumerate(fingerprints):
        for band in range(4): bands[band][(fingerprint >> (16 * band)) & 65535].append(index)
    template_counts, kept = Counter(), []
    for item in candidates:
        pn, rn = norm(item["prompt"]), norm(item["response"])
        ph = hashlib.sha256(pn.encode()).hexdigest()
        pair = hashlib.sha256((pn + "\n" + rn).encode()).hexdigest()
        if not pn or not rn:
            audits[item["source"]]["normalised_empty"] += 1; continue
        if ph in seen_prompts:
            audits[item["source"]]["duplicate_prompt_v1_or_v2"] += 1; continue
        if pair in seen_pairs:
            audits[item["source"]]["exact_duplicate_pair"] += 1; continue
        fp, near = simhash(pn), False
        if fp >= 0:
            for band in range(4):
                for index in bands[band][(fp >> (16 * band)) & 65535][:300]:
                    if (fp ^ fingerprints[index]).bit_count() <= 3:
                        near = True; break
                if near: break
        if near:
            audits[item["source"]]["near_duplicate_prompt"] += 1; continue
        template_counts[pn] += 1
        if template_counts[pn] > 40:
            audits[item["source"]]["repeated_template_cap"] += 1; continue
        seen_prompts.add(ph); seen_pairs.add(pair)
        if fp >= 0:
            index = len(fingerprints); fingerprints.append(fp)
            for band in range(4): bands[band][(fp >> (16 * band)) & 65535].append(index)
        kept.append(item)
    selected, cap_drops = [], Counter()
    for name, cfg in SOURCES.items():
        for split, cap_key in (("train", "cap_train"), ("validation", "cap_validation")):
            group = [x for x in kept if x["source"] == name and x["split"] == split]
            group.sort(key=lambda x: hashlib.sha256((x["conversation_id"] + x["prompt"]).encode()).hexdigest())
            selected.extend(group[:cfg[cap_key]])
            cap_drops[name] += max(0, len(group) - cfg[cap_key])
    train = [x for x in selected if x["split"] == "train"]
    validation = [x for x in selected if x["split"] == "validation"]
    if len(train) < 1000 or len(validation) < 100:
        raise RuntimeError(f"Insufficient filtered corpus: train={len(train)}, validation={len(validation)}; refusing to publish.")
    train_shards, val_shards = write_shards("train", train), write_shards("validation", validation)
    source_report = {}
    for name, cfg in SOURCES.items():
        source_report[name] = {
            "dataset": cfg["repo"], "revision": cfg["revision"], "license": cfg["license"],
            "description": cfg["description"],
            "train_examples": sum(x["source"] == name for x in train),
            "validation_examples": sum(x["source"] == name for x in validation),
            "rows_scanned": audits[name]["rows_scanned"], "audit": dict(audits[name]),
            "cap_dropped": cap_drops[name], "error": source_errors.get(name),
        }
    manifest = {
        "corpus": "Sherlock AI public human conversation corpus v2", "schema_version": 2,
        "dataset_revision": "sherlock-public-conversation-v2-2026-12",
        "model_compatibility": "sherlock-conversation-corpus-v2-model-2026-12",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "train_examples": len(train), "validation_examples": len(validation),
        "total_examples": len(train) + len(validation),
        "train_bytes": sum(s["bytes"] for s in train_shards),
        "validation_bytes": sum(s["bytes"] for s in val_shards),
        "shard_max_bytes": SHARD_MAX_BYTES, "train_shards": train_shards,
        "validation_shards": val_shards,
        "source_rows_scanned": sum(a["rows_scanned"] for a in audits.values()),
        "candidate_examples": sum(a["candidate_examples"] for a in audits.values()),
        "reservoir_candidates": len(candidates), "kept_before_caps": len(kept),
        "source_errors": source_errors, "sources": source_report,
        "train_validation_prompt_overlap": 0,
        "licensing": "Mixed-source compilation. Per-row source licences are retained; no blanket licence is asserted. Claire-derived records retain CC BY-SA obligations.",
        "notes": [
            "Five human-to-human datasets are selected; Taskmaster-1 uses only the two-person WOZ subset.",
            "Only upstream train splits are scanned; validation is assigned by conversation ID. No test split is imported.",
            "Exact prompts are deduplicated against v1 and v2; near-duplicates use 64-bit SimHash.",
            "Automated checks filter maths, likely personal data/contact details, URLs, unsuitable content and unsupported markup.",
            "Every retained example has one provenance row. Shards are UTF-8, checksummed and bounded.",
            "Automated filters cannot guarantee factual correctness or prove all personal data has been removed.",
            "The v1 corpus, website, training settings and saved checkpoints are not modified by this build."
        ],
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    report = [
        "# Sherlock AI human conversation corpus v2 — full scan audit", "",
        f"Generated: {manifest['generated_utc']}",
        f"Training examples: **{len(train):,}**",
        f"Validation examples: **{len(validation):,}**",
        f"Total selected: **{len(train)+len(validation):,}**",
        f"Source rows scanned: **{manifest['source_rows_scanned']:,}**", "",
        "| Source | Licence | Train | Validation | Rows scanned | Candidates | Error |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for name, info in source_report.items():
        report.append(f"| {name} | {info['license']} | {info['train_examples']:,} | {info['validation_examples']:,} | {info['rows_scanned']:,} | {info['audit'].get('candidate_examples',0):,} | {info['error'] or 'None'} |")
    report += ["", "## Rejection audit", ""]
    for name, info in source_report.items():
        report += [f"### {name}", ""] + [f"- {key.replace('_',' ')}: {value:,}" for key, value in sorted(info["audit"].items())] + [""]
    report += [
        "## Quality and provenance", "",
        "- Each row comes from a human-to-human dialogue source listed in manifest.json.",
        "- Exact duplicates are checked against v1 and all v2 sources; near-duplicate prompts use 64-bit SimHash.",
        "- Source test splits are not imported. Conversations are assigned wholly to one split.",
        "- Automated filters are conservative but imperfect and cannot guarantee every answer is correct or free of all personal data.",
        "- Mixed licences remain attached to each row. See ATTRIBUTION.md and the provenance sidecars.",
        "- Existing v1 files and model checkpoints remain unchanged.", "",
    ]
    (OUT / "AUDIT_REPORT.md").write_text("\n".join(report), encoding="utf-8")
    attribution = [
        "# Dataset attribution and licences — corpus v2", "",
        "This is a mixed-source compilation. Every retained example has a provenance record identifying its source, pinned revision and source licence. No single blanket licence is asserted.", "",
        "| Dataset | Licence | Attribution |", "|---|---|---|",
        "| [Taskmaster-1](https://huggingface.co/datasets/google-research-datasets/taskmaster1), woz_dialogs only | CC BY 4.0 | Credit Taskmaster authors; link licence; identify modifications. Self-dialog subset excluded. |",
        "| [Taskmaster-2](https://huggingface.co/datasets/google-research-datasets/taskmaster2) | CC BY 4.0 | Credit Taskmaster authors; link licence; identify modifications. |",
        "| [ReDial](https://huggingface.co/datasets/community-datasets/re_dial) | CC BY 4.0 | Credit ReDial authors; link licence; identify modifications. |",
        "| [AMI Meeting Corpus](https://huggingface.co/datasets/lance-format/ami-meeting-corpus-lance) | CC BY 4.0 | Credit AMI corpus creators and transcript release; link licence; identify modifications. |",
        "| [Claire English Dialogue Dataset — CC BY-SA subset](https://huggingface.co/datasets/OpenLLM-France/Claire-Dialogue-English-CC-BY-SA) | CC BY-SA 4.0 | Credit Claire authors; link licence; identify modifications; preserve share-alike terms for derived records. |",
        "",
        "Pinned source revisions are in manifest.json. The attribution register is provenance documentation, not legal advice.", "",
    ]
    (OUT / "ATTRIBUTION.md").write_text("\n".join(attribution), encoding="utf-8")
    readme = [
        "# Sherlock AI public human conversation corpus v2", "",
        f"Training: **{len(train):,}** examples. Validation: **{len(validation):,}** examples. Total: **{len(train)+len(validation):,}**.",
        f"Full source rows scanned: **{manifest['source_rows_scanned']:,}**.", "",
        "Training and validation are stored as independent UTF-8 shards no larger than 256 KiB.",
        "Each split has a provenance JSONL sidecar. manifest.json contains pinned source revisions, counts and SHA-256 checksums.",
        "AUDIT_REPORT.md records full scan and rejection counts. ATTRIBUTION.md records source licences.",
        "Only actual human-to-human dialogue sources are selected; source test splits are not imported.", "",
    ]
    (OUT / "README.md").write_text("\n".join(readme), encoding="utf-8")
    print(json.dumps({
        "event": "corpus-v2-built", "train": len(train), "validation": len(validation),
        "total": len(train)+len(validation), "source_rows_scanned": manifest["source_rows_scanned"],
        "sources": source_report, "source_errors": source_errors,
        "train_shards": len(train_shards), "validation_shards": len(val_shards),
        "elapsed_seconds": round(time.time()-started, 2),
    }, indent=2), flush=True)

if __name__ == "__main__":
    main()
