#!/usr/bin/env node
"use strict";

const fs = require("node:fs");
const path = require("node:path");
const crypto = require("node:crypto");

const root = path.resolve(__dirname, "..");
const dataDir = path.join(root, "data/public-conversation-v2.1");
const index = JSON.parse(fs.readFileSync(path.join(dataDir, "range-index.json"), "utf8"));
const manifest = JSON.parse(fs.readFileSync(path.join(dataDir, "manifest.json"), "utf8"));
const workerSource = fs.readFileSync(path.join(root, "neural-worker-v02149.js"), "utf8");
const runnerSource = fs.readFileSync(path.join(root, "scripts/cloud-training-runner.cjs"), "utf8");
const expected = {
  revision: "sherlock-public-conversation-v2.1-2026-12",
  compatibility: "sherlock-conversation-corpus-v2.1-model-2026-12",
  train: 47650,
  validation: 3983,
  shards: 96,
  parameters: 167008,
  batchSize: 32,
  learningRate: 0.0005,
  weightDecay: 0.0001
};
const indexSha256 = crypto.createHash("sha256").update(JSON.stringify(index)).digest("hex");
const supportedLearningRates = new Set([
  0.0000625, 0.000078125, 0.00009375, 0.000125, 0.00015625, 0.0001875,
  0.00025, 0.0003125, 0.000375, 0.0005, 0.000625, 0.00075,
  0.001, 0.00125, 0.0015, 0.0025, 0.003, 0.005
]);

function fail(message) { throw new Error(message); }
function sha256(bytes) { return crypto.createHash("sha256").update(bytes).digest("hex"); }
function assert(condition, message) { if (!condition) fail(message); }

function verifyTrainingConfiguration() {
  const checks = [
    [/const DEFAULT_BATCH_SIZE = 32\s*;/, "worker batch size must remain 32"],
    [/const DEFAULT_LEARNING_RATE = 0\.0005\s*;/, "worker default learning rate must remain 0.0005"],
    [/const ADAMW_WEIGHT_DECAY = 0\.0001\s*;/, "AdamW weight decay must remain 0.0001"],
    [/let activeOptimizer = "adamw"\s*;/, "AdamW must remain the default optimizer"],
    [/type:\s*"start",\s*backend:\s*"cpu",\s*optimizer:\s*"adamw"/, "cloud runner must explicitly start the CPU AdamW backend"]
  ];
  for (const [pattern, message] of checks) assert(pattern.test(pattern === checks[4][0] ? runnerSource : workerSource), message);
  return {
    backend: "cpu",
    optimizer: "adamw",
    batchSize: expected.batchSize,
    learningRate: expected.learningRate,
    weightDecay: expected.weightDecay,
    trainingLimit: "time-limited; no early-stopping gate"
  };
}

async function verifyShard(shard, split, shardNumber) {
  assert(typeof shard.path === "string" && shard.path.length > 0, split + " shard " + shardNumber + " has no path");
  const target = path.resolve(dataDir, shard.path);
  assert(target.startsWith(dataDir + path.sep), "Shard path escapes the V2.1 data directory: " + shard.path);
  assert(Number.isSafeInteger(shard.bytes) && shard.bytes > 0, "Invalid shard byte count: " + shard.path);
  assert(Number.isSafeInteger(shard.examples) && shard.examples > 0, "Invalid shard record count: " + shard.path);
  assert(/^[a-f0-9]{64}$/i.test(shard.sha256 || ""), "Invalid shard SHA-256: " + shard.path);
  assert(Array.isArray(shard.ranges) && shard.ranges.length > 0, "Shard has no indexed ranges: " + shard.path);

  const handle = await fs.promises.open(target, "r");
  const wholeHash = crypto.createHash("sha256");
  let offset = 0;
  let records = 0;
  let maxRangeBytes = 0;
  try {
    const stat = await handle.stat();
    assert(stat.isFile() && stat.size === shard.bytes, "Shard size mismatch: " + shard.path);
    for (let i = 0; i < shard.ranges.length; i++) {
      const range = shard.ranges[i];
      assert(Number.isSafeInteger(range.start) && Number.isSafeInteger(range.end) &&
        range.start === offset && range.end > range.start && range.end <= shard.bytes,
        "Invalid or non-contiguous range in " + shard.path + " range " + (i + 1));
      const length = range.end - range.start;
      assert(length <= 65536, "Range exceeds the 64 KiB memory bound: " + shard.path);
      assert(Number.isSafeInteger(range.record_count) && range.record_count > 0,
        "Invalid range record count: " + shard.path);
      assert(/^[a-f0-9]{64}$/i.test(range.sha256 || ""), "Invalid range SHA-256: " + shard.path);
      const buffer = Buffer.allocUnsafe(length);
      let filled = 0;
      while (filled < length) {
        const result = await handle.read(buffer, filled, length - filled, range.start + filled);
        assert(result.bytesRead > 0, "Unexpected end of shard: " + shard.path);
        filled += result.bytesRead;
      }
      assert(sha256(buffer) === range.sha256.toLowerCase(),
        "Range checksum mismatch: " + shard.path + " range " + (i + 1));
      wholeHash.update(buffer);
      offset = range.end;
      records += range.record_count;
      maxRangeBytes = Math.max(maxRangeBytes, length);
    }
    assert(offset === shard.bytes, "Indexed ranges do not cover the complete shard: " + shard.path);
    assert(records === shard.examples, "Indexed range record total mismatch: " + shard.path);
    assert(wholeHash.digest("hex") === shard.sha256.toLowerCase(), "Full shard checksum mismatch: " + shard.path);
  } finally {
    await handle.close();
  }
  return {bytes: shard.bytes, records, ranges: shard.ranges.length, maxRangeBytes};
}

async function verifyCorpus() {
  assert(index.dataset_revision === expected.revision, "Active dataset revision is not V2.1.");
  assert(index.model_compatibility === expected.compatibility, "Active model compatibility is not V2.1.");
  assert(index.train.examples === expected.train && index.validation.examples === expected.validation,
    "V2.1 train/validation totals do not match the approved corpus.");
  assert(index.range_block_max_bytes <= 65536, "Index range block limit exceeds 64 KiB.");
  const splits = [
    ["train", manifest.train_shards, index.train.shards, expected.train],
    ["validation", manifest.validation_shards, index.validation.shards, expected.validation]
  ];
  let totalBytes = 0, totalRanges = 0;
  for (const [split, manifestShards, indexedShards, expectedRecords] of splits) {
    assert(Array.isArray(manifestShards) && manifestShards.length === indexedShards.length,
      "Manifest/index shard count mismatch: " + split);
    let splitRecords = 0;
    for (let i = 0; i < indexedShards.length; i++) {
      const a = manifestShards[i], b = indexedShards[i];
      assert(a.path === b.path && a.bytes === b.bytes && a.sha256 === b.sha256 && a.examples === b.examples,
        "Manifest/index metadata mismatch: " + split + " shard " + (i + 1));
      const result = await verifyShard(b, split, i + 1);
      totalBytes += result.bytes;
      totalRanges += result.ranges;
      splitRecords += result.records;
    }
    assert(splitRecords === expectedRecords, "Verified record total mismatch: " + split);
  }
  assert(index.train.shards.length + index.validation.shards.length === expected.shards,
    "V2.1 shard count is not 96.");
  return {
    revision: index.dataset_revision,
    trainRecords: index.train.examples,
    validationRecords: index.validation.examples,
    totalRecords: index.train.examples + index.validation.examples,
    trainShards: index.train.shards.length,
    validationShards: index.validation.shards.length,
    totalShards: expected.shards,
    indexedRanges: totalRanges,
    verifiedBytes: totalBytes,
    maxRangeBytes: index.range_block_max_bytes
  };
}

function validateCheckpoint(doc) {
  assert(doc && doc.schema === "sherlock-cloud-checkpoint" && doc.schema_version === 1 &&
    doc.checkpoint_version === 12, "Latest cloud checkpoint schema/version is incompatible.");
  assert(doc.dataset_revision === index.dataset_revision &&
    doc.model_compatibility === index.model_compatibility &&
    doc.dataset_index_sha256 === indexSha256, "Latest checkpoint belongs to a different dataset/model revision.");
  assert(doc.parameter_count === expected.parameters, "Latest checkpoint parameter count is incompatible.");
  const bytes = Buffer.from(doc.model_buffer_base64 || "", "base64");
  assert(bytes.length === expected.parameters * 3 * 4 &&
    bytes.length === doc.model_buffer_bytes, "Latest checkpoint byte length is invalid.");
  assert(sha256(bytes) === doc.model_buffer_sha256, "Latest checkpoint SHA-256 is invalid.");
  assert(doc.metadata && doc.metadata.optimizer === "adamw", "Latest checkpoint was not saved with AdamW.");
  if (doc.metadata.batchSize !== undefined)
    assert(Number(doc.metadata.batchSize) === 32, "Latest checkpoint batch size does not match the preserved 32-token configuration.");
  if (doc.metadata.weightDecay !== undefined)
    assert(Number(doc.metadata.weightDecay) === 0.0001, "Latest checkpoint weight decay does not match the preserved 0.0001 configuration.");
  const learningRate = Number(doc.metadata.learningRate);
  assert(Number.isFinite(learningRate) && supportedLearningRates.has(learningRate),
    "Latest checkpoint learning rate is unsupported by the worker; refusing a silent reset.");
  return {
    steps: Number(doc.metadata.steps) || 0,
    optimizer: doc.metadata.optimizer,
    learningRate,
    savedAt: doc.saved_at,
    bytes: bytes.length,
    sha256: doc.model_buffer_sha256
  };
}

async function verifyCloudStores() {
  const token = process.env.HF_TOKEN || "";
  assert(token.length >= 20, "HF_TOKEN is missing or too short; private V2.1 checkpoint storage cannot be verified.");
  const repoId = "Sherlockpoo/sherlock-ai-v2-1-checkpoints";
  const metricsRepoId = "Sherlockpoo/sherlock-ai-v2-1-metrics";
  const apiBase = String(process.env.HF_API_BASE_URL || "https://huggingface.co/api").replace(/\/$/, "");
  const resolveBase = String(process.env.HF_RESOLVE_BASE_URL || "https://huggingface.co").replace(/\/$/, "");
  const headers = {Authorization:"Bearer " + token};
  const repoResponse = await fetch(apiBase + "/models/" + repoId, {headers,signal:AbortSignal.timeout(20000)});
  assert(repoResponse.ok, "Private Hugging Face checkpoint repository access failed: HTTP " + repoResponse.status);
  const repo = await repoResponse.json();
  assert(repo.private === true, "V2.1 checkpoint repository must remain private.");

  const metricsRepoResponse = await fetch(apiBase + "/datasets/" + metricsRepoId, {signal:AbortSignal.timeout(20000)});
  assert(metricsRepoResponse.ok, "Public Hugging Face metrics repository is unavailable: HTTP " + metricsRepoResponse.status);
  const metricsRepo = await metricsRepoResponse.json();
  assert(metricsRepo.private === false, "V2.1 metrics repository must be public.");
  const metricsResponse = await fetch(resolveBase + "/datasets/" + metricsRepoId + "/resolve/main/metrics.json",
    {redirect:"follow",cache:"no-store",signal:AbortSignal.timeout(20000)});
  assert(metricsResponse.ok, "Public Hugging Face metrics file is unavailable: HTTP " + metricsResponse.status);
  const metrics = await metricsResponse.json();
  assert(metrics.schema === "sherlock-ai-cloud-metrics" && metrics.schema_version === 1,
    "Public Hugging Face metrics document schema is invalid.");
  assert(metrics.status && Array.isArray(metrics.history) && metrics.history.length <= 2500,
    "Public Hugging Face metrics document structure or retention limit is invalid.");

  return {
    token, repoId, metricsRepoId, resolveBase, headers,
    metricsSummary:{repository:metricsRepoId,public:true,historyRows:metrics.history.length,updatedAt:metrics.updated_at || null}
  };
}

async function readCloudCheckpoint(storeContext = null) {
  const stores = storeContext || await verifyCloudStores();
  const {repoId,resolveBase,headers,metricsSummary} = stores;
  async function readCheckpointSlot(slot) {
    const response = await fetch(resolveBase + "/" + repoId + "/resolve/main/v2.1/" + slot + "/checkpoint.json",
      {headers,redirect:"follow",signal:AbortSignal.timeout(30000)});
    if (response.status === 404) return null;
    assert(response.ok, "Hugging Face " + slot + " checkpoint read failed: HTTP " + response.status);
    const text = await response.text();
    try { return JSON.parse(text); }
    catch (_) {
      const error = new Error("Hugging Face " + slot + " checkpoint is not valid JSON.");
      error.invalidCheckpointDocument = true;
      throw error;
    }
  }
  let latestDocument = null, latestError = null;
  try { latestDocument = await readCheckpointSlot("latest"); }
  catch (error) {
    if (!error.invalidCheckpointDocument) throw error;
    latestError = error;
  }
  if (latestDocument) {
    try {
      const checkpoint = validateCheckpoint(latestDocument);
      return {available:true,source:"latest",store:"huggingface-private",repository:repoId,metrics:metricsSummary,...checkpoint};
    } catch (error) {
      latestError = error;
    }
  }
  const previousDocument = await readCheckpointSlot("previous");
  if (previousDocument) {
    try {
      const checkpoint = validateCheckpoint(previousDocument);
      return {available:true,source:"previous",fallback:true,store:"huggingface-private",repository:repoId,metrics:metricsSummary,...checkpoint};
    } catch (error) {
      return {
        available:false,store:"huggingface-private",repository:repoId,metrics:metricsSummary,
        reason:"Latest private checkpoint was missing or invalid (" +
          String(latestError && (latestError.message || latestError) || "not found").slice(0,250) +
          "), and the previous checkpoint failed validation (" +
          String(error.message || error).slice(0,350) + ")."
      };
    }
  }
  if (latestError) {
    return {
      available:false,store:"huggingface-private",repository:repoId,metrics:metricsSummary,
      reason:"Latest private checkpoint failed validation and no previous checkpoint is available: " +
        String(latestError.message || latestError).slice(0,400)
    };
  }
  return {available:false,store:"huggingface-private",repository:repoId,metrics:metricsSummary,
    reason:"No latest or previous compatible private checkpoint was found."};
}
async function main() {
  const config = verifyTrainingConfiguration();
  const corpus = await verifyCorpus();
  const stores = await verifyCloudStores();
  const manualResumePath = String(process.env.SH_CLOUD_RESUME || "").trim();
  let checkpoint;
  if (manualResumePath) {
    const resolvedResumePath = path.resolve(root, manualResumePath);
    assert(fs.existsSync(resolvedResumePath), "The selected manual resume checkpoint artifact is missing.");
    const manualDocument = JSON.parse(fs.readFileSync(resolvedResumePath, "utf8"));
    checkpoint = {
      available: true,
      source: "manual-artifact",
      store: "workflow-artifact",
      metrics: stores.metricsSummary,
      ...validateCheckpoint(manualDocument)
    };
  } else {
    checkpoint = await readCloudCheckpoint(stores);
  }
  const freshModelApprovalGranted = process.env.SH_CLOUD_ALLOW_FRESH_MODEL === "1";
  if (!checkpoint.available && !freshModelApprovalGranted) {
    fail("No compatible private V2.1 checkpoint is available. Fresh-model training is blocked unless allow_fresh_model is explicitly approved. " +
      String(checkpoint.reason || "").slice(0,500));
  }
  const result = {
    event: "cloud-training-preflight-passed",
    readOnly: true,
    noTrainingStarted: true,
    noCheckpointWrites: true,
    corpus,
    trainingConfig: config,
    checkpoint,
    requiresFreshModelApproval: !checkpoint.available && !freshModelApprovalGranted,
    freshModelApprovalGranted: !checkpoint.available && freshModelApprovalGranted
  };
  process.stdout.write(JSON.stringify(result) + "\n");
}

main().catch(error => {
  process.stderr.write(JSON.stringify({event: "cloud-training-preflight-failed", error: error.stack || String(error)}) + "\n");
  process.exitCode = 1;
});
