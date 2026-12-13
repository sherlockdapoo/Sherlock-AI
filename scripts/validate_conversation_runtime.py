#!/usr/bin/env python3
"""Integrity and runtime-wiring checks for the active public conversation corpus."""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
import tempfile
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "public-conversation-v2.1"
MANIFEST = json.loads((DATA / "manifest.json").read_text(encoding="utf-8"))


def validate_split(split_name: str, shards: list[dict], expected_total: int) -> set[str]:
    total = 0
    prompts: set[str] = set()
    for shard in shards:
        name = shard.get("path", "")
        if Path(name).name != name or not re.fullmatch(rf"{split_name}-\d{{4}}\.txt", name):
            raise AssertionError(f"Unsafe or invalid shard path: {name!r}")
        raw = (DATA / name).read_bytes()
        if len(raw) != shard["bytes"]:
            raise AssertionError(f"{name}: byte count mismatch")
        digest = hashlib.sha256(raw).hexdigest()
        if digest != shard["sha256"]:
            raise AssertionError(f"{name}: SHA-256 mismatch")
        text = raw.decode("utf-8")
        blocks = [part.strip() for part in re.split(r"\n{2,}", text.replace("\r\n", "\n").replace("\r", "\n")) if part.strip()]
        if len(blocks) != shard["examples"]:
            raise AssertionError(f"{name}: expected {shard['examples']} examples, found {len(blocks)}")
        for index, block in enumerate(blocks, 1):
            turns = block.split("\n")
            if len(turns) not in (2, 4):
                raise AssertionError(f"{name} example {index}: expected 2 or 4 turns")
            for turn_index, line in enumerate(turns):
                expected_role = "user" if turn_index % 2 == 0 else "sherlock"
                match = re.fullmatch(r"(user|sherlock):[ \t]+(.+)", line)
                if not match or match.group(1) != expected_role or not match.group(2).strip():
                    raise AssertionError(f"{name} example {index}: invalid {expected_role} turn")
            prompts.add(" ".join(turns[0].split()).casefold())
        total += len(blocks)
    if total != expected_total:
        raise AssertionError(f"{split_name}: expected {expected_total} examples, found {total}")
    return prompts


class InlineScriptParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.scripts: list[str] = []
        self._capture = False
        self._parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag.lower() != "script":
            return
        attributes = dict(attrs)
        script_type = (attributes.get("type") or "text/javascript").lower()
        self._capture = "src" not in attributes and script_type in ("text/javascript", "application/javascript", "module")
        self._parts = []

    def handle_data(self, data: str) -> None:
        if self._capture:
            self._parts.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag.lower() == "script":
            if self._capture and "".join(self._parts).strip():
                self.scripts.append("".join(self._parts))
            self._capture = False
            self._parts = []


def main() -> None:
    if MANIFEST.get("train_examples") != 47650 or MANIFEST.get("validation_examples") != 3983:
        raise AssertionError("Manifest example totals do not match corpus v2")
    if MANIFEST.get("total_examples") != 51633:
        raise AssertionError("Manifest combined total does not match corpus v2")
    if len(MANIFEST.get("train_shards", [])) != 88 or len(MANIFEST.get("validation_shards", [])) != 8:
        raise AssertionError("Manifest shard counts do not match corpus v2")
    train_prompts = validate_split("train", MANIFEST["train_shards"], 47650)
    validation_prompts = validate_split("validation", MANIFEST["validation_shards"], 3983)
    overlap = train_prompts & validation_prompts
    if overlap:
        raise AssertionError(f"Found {len(overlap)} prompt(s) shared by training and validation")

    html = (ROOT / "index.html").read_text(encoding="utf-8")
    worker = (ROOT / "neural-worker-v02149.js").read_text(encoding="utf-8")
    required_html = [
        "https://huggingface.co/datasets/Sherlockpoo/sherlock-conversation-corpus-v2-1/resolve/a50ec348e09160f44d0a4a01ef39c6f6855df4f2/",
        "dataset-range-loader.js?v=0.22.32-human-corpus-v2.1",
        "range-index.json",
        "new DatasetRangeLoader(",
        "streamDatasetIntoWorker",
        "for (const [id, pending] of neuralPendingRequests)",
        "neuralDatasetAbortController.abort(failure)",
        "neuralRequestBusy = false",
        "stream-count-chunk",
        "stream-encode-chunk",
        "sherlock-public-conversation-v2.1-2026-12",
        "sherlock-conversation-corpus-v2.1-model-2026-12",
        "const NEURAL_CHECKPOINT_KEY = 'sherlock-gpt-neural-conversation-v2.1-latest';",
        "const NEURAL_BEST_CHECKPOINT_KEY = 'sherlock-gpt-neural-conversation-v2.1-best';",
        "const NEURAL_PREVIOUS_CHECKPOINT_KEY = 'sherlock-gpt-neural-conversation-v2-latest';",
        "const NEURAL_PREVIOUS_BEST_CHECKPOINT_KEY = 'sherlock-gpt-neural-conversation-v2-best';",
        "neural-worker-v02149.js?v=0.23.7-branchless-adamw-v1",
    ]
    for needle in required_html:
        if needle not in html:
            raise AssertionError(f"Main page is missing runtime wiring: {needle}")
    if '<option value="0.0005" selected>0.0005 · Default</option>' not in html:
        raise AssertionError("Training UI does not select 0.0005 as the default learning rate")
    if 'importScripts("webgpu-capability-probe.js?v=0.22.30-webgpu-probe-v1")' not in worker:
        raise AssertionError("Worker does not load the optional WebGPU compute probe")
    if 'message.type === "probe-webgpu"' not in worker:
        raise AssertionError("Worker does not expose the WebGPU readiness probe")
    if 'importScripts("webgpu-training-backend.js?v=0.23.4-branchless-adamw-v1")' not in worker:
        raise AssertionError("Worker does not load the default WebGPU training backend")
    if "gpuTrainingBackend.trainBatch" not in worker or "async function runGPUTrainingBatch()" not in worker:
        raise AssertionError("Worker does not dispatch real WebGPU training batches")
    gpu_backend = (ROOT / "webgpu-training-backend.js").read_text(encoding="utf-8")
    if "async verifyParity(options)" not in gpu_backend or "cpuReferenceStep" not in gpu_backend:
        raise AssertionError("WebGPU backend does not provide a CPU numerical-parity gate")
    if "gpuTrainingBackend.verifyParity" not in worker or "parity.passed" not in worker:
        raise AssertionError("Worker does not require numerical parity before enabling WebGPU")
    if 'id="neuralTrainingBackend"' not in html or 'value="webgpu" selected' not in html:
        raise AssertionError("Neural Lab does not select WebGPU as the default training backend")
    if 'value="cpu"' not in html:
        raise AssertionError("Neural Lab must retain a manual CPU fallback option")
    if "const requestedBackend = message.backend === \"cpu\" ? \"cpu\" : \"webgpu\";" not in worker:
        raise AssertionError("Worker does not default omitted backend selections to WebGPU")
    if "const DEFAULT_LEARNING_RATE = 0.0005;" not in worker:
        raise AssertionError("Worker default learning rate is not 0.0005")
    if "function normalizeNeuralHistoryPairs(values, indices)" not in html:
        raise AssertionError("Neural graph history must preserve paired x/y samples")
    if "normalizeNeuralHistoryPairs(" not in html or "neuralLossHistory, neuralLossStepHistory" not in html:
        raise AssertionError("Training loss graph is not using paired history validation")
    if "Updates every 2,500 training steps." not in html:
        raise AssertionError("Comparable diagnostics UI shows an outdated evaluation cadence")
    if "up to 8 complete answers were compared per shared subtask" not in html:
        raise AssertionError("Comparable diagnostics UI shows an outdated sample size")
    if "const COMPARABLE_EVAL_INTERVAL = 2500;" not in worker:
        raise AssertionError("Expensive comparable diagnostics must not run every 500 updates")
    if "const COMPARABLE_EVAL_EXAMPLES_PER_SUBTASK = 8;" not in worker:
        raise AssertionError("Comparable diagnostics must use a bounded per-subtask sample")
    if "function evaluateSnapshotToken(" not in worker or "new Float32Array(parameters)" not in worker:
        raise AssertionError("Comparable diagnostics must evaluate an immutable model snapshot")
    if "let budget = 96;" not in worker or "in 96-token slices while training continues" not in worker:
        raise AssertionError("Comparable diagnostics must yield in bounded slices")
    if "await evaluateComparableAsync()" in worker:
        raise AssertionError("CPU/WebGPU training must not await comparable diagnostics")
    if "comparableEvaluationInProgress" not in worker:
        raise AssertionError("Comparable diagnostics must prevent overlapping snapshots")
    if worker.count("steps % COMPARABLE_EVAL_INTERVAL === 0") != 2:
        raise AssertionError("CPU and WebGPU paths must share the same comparable-evaluation cadence")
    if "bestMacroValidationLoss" not in worker or "bestCheckpointSteps" not in worker:
        raise AssertionError("Worker does not persist and restore family-macro checkpoint metadata")
    if "validationChecksWithoutImprovement" not in worker or "adaptiveLearningRateReductions" not in worker:
        raise AssertionError("Worker does not preserve adaptive learning-rate scheduler state")
    if "validationChecksWithoutImprovement" not in html or "adaptiveLearningRateReductions" not in html:
        raise AssertionError("Main Neural Lab does not save and restore adaptive learning-rate scheduler state")
    if "hasPersistedBestCheckpoint" not in worker or "baselineEstablished" not in worker:
        raise AssertionError("Worker does not preserve legacy best checkpoints while establishing a macro baseline")
    if "hasSavedBestCheckpoint" not in html:
        raise AssertionError("Main Neural Lab does not tell the worker when a separate best checkpoint exists")
    if "learningRate: selectedNeuralLearningRate()" not in html:
        raise AssertionError("Checkpoint restore must honour the currently selected learning rate")
    if "neuralLearningRate').value = String(Number(data.learningRate))" in html:
        raise AssertionError("Restored checkpoint learning rate must not overwrite the UI selection")
    if 'data.type === "training-warning"' not in html and "data.type === 'training-warning'" not in html:
        raise AssertionError("Main Neural Lab does not surface recoverable training warnings")
    if 'type: "training-warning"' not in worker:
        raise AssertionError("Worker does not classify recoverable diagnostic failures")
    if "checkpointSaved = postLatestCheckpoint()" not in worker:
        raise AssertionError("Fatal training batch errors do not checkpoint the latest state")
    if "The latest weights and optimizer state were checkpointed." not in html:
        raise AssertionError("Main Neural Lab does not report fatal-error checkpoint recovery")
    if "bestMacroValidationLoss:" not in html or "bestCheckpointSteps:" not in html:
        raise AssertionError("Main Neural Lab does not save and restore family-macro checkpoint metadata")
    if "seven-family macro validation loss" in worker or "seven-family macro validation loss" in html:
        raise AssertionError("Macro validation status must describe the families actually represented in both splits")
    if "Check that neural-worker.js deployed correctly." in html:
        raise AssertionError("Worker error guidance points to the obsolete worker filename")
    if not re.search(r"v\d+\.\d+\.\d+</span>", html):
        raise AssertionError("Main website version badge is missing or does not use semantic versioning")
    start_marker = '} else if (message.type === "start") {'
    stop_marker = '} else if (message.type === "stop") {'
    if start_marker not in worker or stop_marker not in worker:
        raise AssertionError("Worker start/stop message handlers are missing")
    start_handler = worker[worker.index(start_marker):worker.index(stop_marker)]
    if "evaluateAsync().then(() => evaluateComparableAsync())" in start_handler:
        raise AssertionError("Expensive family diagnostics still block the first training batch")
    if 'if (running) setTimeout(activeTrainingBackend === "webgpu" ? runGPUTrainingBatch : runBatch, 0);' not in start_handler:
        raise AssertionError("Worker does not schedule training after initial validation")
    if "selectedNeuralLearningRate().toFixed(3)" in html:
        raise AssertionError("Learning-rate summaries may round 0.0005 to 0.001")
    if "function initialiseBackToTopButton()" not in html or "initialiseBackToTopButton();" not in html:
        raise AssertionError("Back-to-top control is not initialised independently of worker restore")
    worker_message_start = html.index("neuralWorker.onmessage = event => {")
    worker_message_end = html.index("neuralWorker.onerror = event => {", worker_message_start)
    if "backToTopButton.addEventListener" in html[worker_message_start:worker_message_end]:
        raise AssertionError("Back-to-top listener is incorrectly bound only after a model-loaded worker message")
    if "then restoring its best checkpoint" in html:
        raise AssertionError("Stop status still claims the latest model is replaced by the best checkpoint")
    if "Best neural checkpoint ready" in html:
        raise AssertionError("Neural Lab labels the latest saved model as the best checkpoint")
    if "Training-step target reached. The best validation checkpoint has been restored and saved." in html:
        raise AssertionError("Training-limit status contradicts latest-checkpoint save behaviour")
    if "async function validateStandaloneCurriculumText(" in html:
        raise AssertionError("The obsolete fixed-count curriculum validator is still present")
    if "STANDALONE_TRAIN_URL = 'data/sherlock-curriculum" in html:
        raise AssertionError("The main page still declares the retired curriculum as its active source")
    if "activeTrainingFamilyIndices" not in worker:
        raise AssertionError("Worker does not support sparse conversation categories")
    if "function beginStreamingDataset()" not in worker or "function finishStreamingDataset()" not in worker:
        raise AssertionError("Worker does not implement the streamed dataset protocol")
    if "trainBuffer" in html[html.index("async function loadStandaloneCurriculum"):html.index("async function loadTrainingDatasets")]:
        raise AssertionError("The legacy full-buffer loader path was unexpectedly restored in the main corpus loader")
    range_index = json.loads((DATA / "range-index.json").read_text(encoding="utf-8"))
    if range_index.get("schema") != "sherlock-conversation-byte-range-index" or range_index.get("schema_version") != 2:
        raise AssertionError("Committed byte-range index schema is invalid")
    for split_name, expected in (("train", 47650), ("validation", 3983)):
        split = range_index.get(split_name, {})
        if split.get("examples") != expected:
            raise AssertionError(f"{split_name}: range index example count mismatch")
        for shard in split.get("shards", []):
            cursor = 0
            for block in shard.get("ranges", []):
                if block.get("start") != cursor or block.get("end", 0) <= cursor or not isinstance(block.get("record_count"), int) or block["record_count"] < 1:
                    raise AssertionError(f"{shard.get('path')}: range blocks are not contiguous")
                if block["end"] - block["start"] > range_index["range_block_max_bytes"]:
                    raise AssertionError(f"{shard.get('path')}: range block exceeds configured limit")
                cursor = block["end"]
            if cursor != shard.get("bytes"):
                raise AssertionError(f"{shard.get('path')}: range index does not cover full shard")

    playground = (ROOT / "playground" / "index.html").read_text(encoding="utf-8")
    if "../neural-worker-v02149.js?v=0.23.7-branchless-adamw-v1" not in playground:
        raise AssertionError("Standalone Playground still references a stale worker cache key")
    if "learningRate:Number(record.learningRate)||0.0005" not in playground:
        raise AssertionError("Standalone Playground fallback learning rate is not 0.0005")
    if "<title>Sherlock AI · Playground 1.39</title>" not in playground or "PLAYGROUND 1.39" not in playground:
        raise AssertionError("Standalone Playground release label was not incremented")
    required_playground = [
        "const DATASET_REVISION='sherlock-public-conversation-v2-2026-12';",
        "const MODEL_COMPATIBILITY='sherlock-conversation-corpus-v2-model-2026-12';",
        "const WORKER_URL='../neural-worker-v02149.js?v=0.23.7-branchless-adamw-v1';",
        "const CLOUD_CHECKPOINT_FUNCTION=SUPABASE_URL+'/functions/v1/playground-model-checkpoint';",
        "response.body.getReader()",
        "SHARD_STORE",
        "writeShardRecord",
        "reportReceiveProgress",
    ]
    for needle in required_playground:
        if needle not in playground:
            raise AssertionError(f"Standalone Playground is missing runtime wiring: {needle}")
    if "CURRICULUM_FILES" in playground or "sherlock-curriculum-v0182" in playground:
        raise AssertionError("Standalone Playground still references the retired curriculum")

    gpu_backend_check = subprocess.run(["node", "--check", str(ROOT / "webgpu-training-backend.js")],
                                      text=True, capture_output=True)
    if gpu_backend_check.returncode:
        raise AssertionError("WebGPU training backend JavaScript syntax check failed:\\n" + gpu_backend_check.stderr)
    worker_check = subprocess.run(["node", "--check", str(ROOT / "neural-worker-v02149.js")],
                                  text=True, capture_output=True)
    if worker_check.returncode:
        raise AssertionError("Worker JavaScript syntax check failed:\\n" + worker_check.stderr)
    classifier_check = subprocess.run(["node", "--check", str(ROOT / "task-family-classifier-v1.js")],
                                       text=True, capture_output=True)
    if classifier_check.returncode:
        raise AssertionError("Task-family classifier JavaScript syntax check failed:\\n" + classifier_check.stderr)
    if 'importScripts("task-family-classifier-v1.js?v=0.21.94-validation-classifier")' not in worker:
        raise AssertionError("Worker is not loading the shared task-family classifier")
    with tempfile.TemporaryDirectory() as temporary_directory:
        for page_name, page_source in (("main", html), ("playground", playground)):
            parser = InlineScriptParser()
            parser.feed(page_source)
            for index, source in enumerate(parser.scripts):
                script_path = Path(temporary_directory) / f"{page_name}-inline-{index}.js"
                script_path.write_text(source, encoding="utf-8")
                checked = subprocess.run(["node", "--check", str(script_path)], text=True, capture_output=True)
                if checked.returncode:
                    raise AssertionError(f"{page_name} inline script {index} failed syntax check:\\n{checked.stderr}")
    print("PASS: 96 shard checksums, sizes, UTF-8, conversation structure and split separation")
    print("PASS: main runtime uses conversation corpus v2.1; separate Playground compatibility checks remain isolated")
    print("PASS: active loader, dataset revision, checkpoint namespace and worker wiring")
    print("PASS: worker and both pages' inline JavaScript syntax checks")


if __name__ == "__main__":
    main()
