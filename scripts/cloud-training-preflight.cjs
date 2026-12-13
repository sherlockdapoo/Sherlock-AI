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
  assert(Number.isFinite(Number(doc.metadata.learningRate)) && Number(doc.metadata.learningRate) > 0,
    "Latest checkpoint learning rate is invalid.");
  return {
    steps: Number(doc.metadata.steps) || 0,
    optimizer: doc.metadata.optimizer,
    learningRate: Number(doc.metadata.learningRate),
    savedAt: doc.saved_at,
    bytes: bytes.length,
    sha256: doc.model_buffer_sha256
  };
}

async function readCloudCheckpoint() {
  const baseUrl = String(process.env.SUPABASE_URL || "").replace(/\/$/, "");
  const key = process.env.SUPABASE_SERVICE_ROLE_KEY || "";
  const parsedBaseUrl = new URL(baseUrl);
  const localTestHost = process.env.SH_CLOUD_PREFLIGHT_TEST_ALLOW_HTTP === "1" &&
    (parsedBaseUrl.hostname === "127.0.0.1" || parsedBaseUrl.hostname === "localhost");
  assert(parsedBaseUrl.protocol === "https:" || (parsedBaseUrl.protocol === "http:" && localTestHost),
    "SUPABASE_URL must use HTTPS outside loopback-only tests.");
  assert(key.length >= 20, "SUPABASE_SERVICE_ROLE_KEY is missing or too short.");
  const headers = {apikey: key, Authorization: "Bearer " + key};
  const statusUrl = baseUrl + "/rest/v1/sherlock_cloud_training_status?singleton=eq.true&select=status,dataset_revision,model_compatibility,checkpoint_sha256,checkpoint_bytes,updated_at";
  const statusResponse = await fetch(statusUrl, {headers, signal: AbortSignal.timeout(20000)});
  assert(statusResponse.ok, "Supabase status read failed: HTTP " + statusResponse.status);
  const statusRows = await statusResponse.json();
  assert(Array.isArray(statusRows), "Supabase status response was not an array.");
  const status = statusRows[0] || null;

  const checkpointResponse = await fetch(baseUrl + "/storage/v1/object/sherlock-model-checkpoints/v2.1/latest/checkpoint.json", {
    headers, signal: AbortSignal.timeout(30000)
  });
  const checkpointBody = await checkpointResponse.text();
  let checkpointPayload = null;
  try { checkpointPayload = checkpointBody ? JSON.parse(checkpointBody) : null; } catch (_) {}

  // Supabase Storage can expose a missing object as HTTP 400 while its
  // structured payload carries the underlying HTTP 404 / NoSuchKey result.
  const rawStorageError = checkpointPayload && checkpointPayload.error &&
    typeof checkpointPayload.error.raw === "string"
    ? (() => { try { return JSON.parse(checkpointPayload.error.raw); } catch (_) { return null; } })()
    : null;
  const missingObject = checkpointResponse.status === 404 ||
    (checkpointResponse.status === 400 && checkpointPayload &&
      (String(checkpointPayload.statusCode || checkpointPayload.status || "") === "404" ||
       checkpointPayload.error === "not_found" ||
       checkpointPayload.code === "NoSuchKey" ||
       (rawStorageError && (rawStorageError.code === "NoSuchKey" ||
         String(rawStorageError.httpStatusCode || "") === "404"))));

  if (missingObject) {
    assert(!status || status.dataset_revision !== index.dataset_revision || !status.checkpoint_sha256,
      "Supabase status advertises a V2.1 checkpoint, but the latest checkpoint object is missing.");
    return {available: false, status: status ? status.status || "unknown" : "no-status-row"};
  }
  assert(checkpointResponse.ok,
    "Supabase checkpoint read failed: HTTP " + checkpointResponse.status +
    (checkpointPayload && checkpointPayload.message ? " (" + checkpointPayload.message + ")" : ""));
  const checkpoint = validateCheckpoint(checkpointPayload);
  if (status && status.dataset_revision === index.dataset_revision) {
    assert(status.model_compatibility === index.model_compatibility,
      "Supabase status model compatibility does not match V2.1.");
    if (status.checkpoint_sha256)
      assert(status.checkpoint_sha256 === checkpoint.sha256, "Supabase status/checkpoint checksum mismatch.");
  }
  return {available: true, ...checkpoint};
}

async function main() {
  const config = verifyTrainingConfiguration();
  const corpus = await verifyCorpus();
  const checkpoint = await readCloudCheckpoint();
  const result = {
    event: "cloud-training-preflight-passed",
    readOnly: true,
    noTrainingStarted: true,
    noCheckpointWrites: true,
    corpus,
    trainingConfig: config,
    checkpoint,
    requiresFreshModelApproval: !checkpoint.available
  };
  process.stdout.write(JSON.stringify(result) + "\n");
}

main().catch(error => {
  process.stderr.write(JSON.stringify({event: "cloud-training-preflight-failed", error: error.stack || String(error)}) + "\n");
  process.exitCode = 1;
});
