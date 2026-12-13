const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const {spawn} = require("node:child_process");
const crypto = require("node:crypto");
const http = require("node:http");

const root = path.join(__dirname, "..");
const preflight = path.join(root, "scripts", "cloud-training-preflight.cjs");
const index = JSON.parse(fs.readFileSync(path.join(root, "data/public-conversation-v2.1/range-index.json"), "utf8"));
const indexSha256 = crypto.createHash("sha256").update(JSON.stringify(index)).digest("hex");
const datasetRevision = index.dataset_revision;
const compatibility = index.model_compatibility;

function runPreflight(base, statusRows, checkpoint) {
  return new Promise((resolve, reject) => {
    const child = spawn(process.execPath, [preflight], {
      cwd: root,
      env: {
        ...process.env,
        SUPABASE_URL: base,
        SUPABASE_SERVICE_ROLE_KEY: "test-service-role-key-123456",
        SH_CLOUD_PREFLIGHT_TEST_ALLOW_HTTP: "1",
        HF_TOKEN: "test-hf-token-for-private-repo",
        HF_API_BASE_URL: base + "/api",
        HF_RESOLVE_BASE_URL: base
      },
      stdio: ["ignore", "pipe", "pipe"]
    });
    let stdout = "", stderr = "";
    child.stdout.on("data", chunk => { stdout += chunk; });
    child.stderr.on("data", chunk => { stderr += chunk; });
    const timeout = setTimeout(() => child.kill("SIGKILL"), 5 * 60 * 1000);
    child.on("error", error => { clearTimeout(timeout); reject(error); });
    child.on("close", code => {
      clearTimeout(timeout);
      if (code !== 0) return reject(new Error("Preflight exited " + code + "\n" + stderr + "\n" + stdout.slice(-12000)));
      let result;
      try { result = JSON.parse(stdout.trim().split(/\r?\n/).at(-1)); }
      catch (error) { return reject(new Error("Preflight did not emit JSON: " + error.message + "\n" + stdout)); }
      resolve(result);
    });
  });
}

function mockSupabase(statusRows, checkpoint) {
  const calls = [];
  const server = http.createServer(async (req, res) => {
    for await (const _ of req) {}
    calls.push({method: req.method, url: req.url, authorization: req.headers.authorization});
    if (req.url.startsWith("/rest/v1/sherlock_cloud_training_status")) {
      res.writeHead(200, {"Content-Type":"application/json"});
      res.end(JSON.stringify(statusRows));
      return;
    }
    if (req.url === "/api/models/Sherlockpoo/sherlock-ai-v2-1-checkpoints") {
      res.writeHead(200, {"Content-Type":"application/json"}); res.end(JSON.stringify({private:true})); return;
    }
    if (req.url === "/Sherlockpoo/sherlock-ai-v2-1-checkpoints/resolve/main/v2.1/latest/checkpoint.json") {
      if (!checkpoint) {
        // Match the real Supabase Storage response observed in production:
        // outer HTTP 400 with an underlying missing-object HTTP 404.
        res.writeHead(404, {"Content-Type":"application/json"});
        res.end(JSON.stringify({error:"Entry not found"}));
      } else {
        res.writeHead(200, {"Content-Type":"application/json"});
        res.end(JSON.stringify(checkpoint));
      }
      return;
    }
    res.writeHead(404);
    res.end();
  });
  return new Promise(resolve => server.listen(0, "127.0.0.1", () => resolve({
    server,
    base: "http://127.0.0.1:" + server.address().port,
    calls
  })));
}

test("read-only cloud preflight verifies V2.1 corpus and reports when no checkpoint exists", {timeout: 1000000}, async () => {
  const staleV1Status = [{
    status: "completed",
    dataset_revision: "sherlock-public-conversation-v1-2026-12",
    model_compatibility: "sherlock-conversation-corpus-v1-model-2026-12",
    checkpoint_sha256: "d7cd2c2cf4ed66c786a08cec48a8408df0999187eb8b63de34702d55028f33f4",
    checkpoint_bytes: 2673345,
    updated_at: "2026-12-12T23:06:46.145Z"
  }];
  const mock = await mockSupabase(staleV1Status, null);
  try {
    const result = await runPreflight(mock.base, staleV1Status, null);
    assert.equal(result.event, "cloud-training-preflight-passed");
    assert.equal(result.readOnly, true);
    assert.equal(result.noTrainingStarted, true);
    assert.equal(result.noCheckpointWrites, true);
    assert.equal(result.corpus.revision, datasetRevision);
    assert.equal(result.corpus.trainRecords, 47650);
    assert.equal(result.corpus.validationRecords, 3983);
    assert.equal(result.corpus.totalRecords, 51633);
    assert.equal(result.corpus.totalShards, 96);
    assert.ok(result.corpus.indexedRanges > 0);
    assert.ok(result.corpus.maxRangeBytes <= 65536);
    assert.deepEqual(result.trainingConfig, {
      backend: "cpu",
      optimizer: "adamw",
      batchSize: 32,
      learningRate: 0.0005,
      weightDecay: 0.0001,
      trainingLimit: "time-limited; no early-stopping gate"
    });
    assert.equal(result.checkpoint.available, false);
    assert.equal(result.requiresFreshModelApproval, true);
    assert.ok(mock.calls.length >= 2);
    assert.ok(mock.calls.every(call => call.method === "GET"), "preflight must never write to Supabase");
    assert.ok(mock.calls.filter(call => call.url.startsWith("/rest/v1/")).every(call => call.authorization === "Bearer test-service-role-key-123456"));
    assert.ok(mock.calls.filter(call => call.url.startsWith("/api/") || call.url.includes("/resolve/")).every(call => call.authorization === "Bearer test-hf-token-for-private-repo"));
  } finally {
    await new Promise(resolve => mock.server.close(resolve));
  }
});

test("read-only cloud preflight rejects a missing object advertised as a V2.1 checkpoint", {timeout: 1000000}, async () => {
  const v2Status = [{
    status: "completed",
    dataset_revision: datasetRevision,
    model_compatibility: compatibility,
    checkpoint_sha256: "a".repeat(64),
    checkpoint_bytes: 2004000,
    updated_at: "2026-12-13T00:00:00.000Z"
  }];
  const mock = await mockSupabase(v2Status, null);
  try {
    await assert.rejects(
      runPreflight(mock.base, v2Status, null),
      /Supabase status advertises a V2.1 checkpoint, but the latest Hugging Face checkpoint is missing/
    );
    assert.ok(mock.calls.every(call => call.method === "GET"), "preflight must remain read-only");
  } finally {
    await new Promise(resolve => mock.server.close(resolve));
  }
});

test("read-only cloud preflight validates an existing V2.1 latest checkpoint without changing it", {timeout: 1000000}, async () => {
  const modelBytes = Buffer.alloc(167008 * 3 * 4, 7);
  const modelHash = crypto.createHash("sha256").update(modelBytes).digest("hex");
  const checkpoint = {
    schema: "sherlock-cloud-checkpoint",
    schema_version: 1,
    checkpoint_version: 12,
    dataset_revision: datasetRevision,
    model_compatibility: compatibility,
    dataset_index_sha256: indexSha256,
    parameter_count: 167008,
    model_buffer_bytes: modelBytes.length,
    model_buffer_sha256: modelHash,
    model_buffer_base64: modelBytes.toString("base64"),
    metadata: {optimizer:"adamw", learningRate:0.0005, steps:42},
    saved_at: "2026-12-13T00:00:00.000Z"
  };
  const statusRows = [{
    status: "completed",
    dataset_revision: datasetRevision,
    model_compatibility: compatibility,
    checkpoint_sha256: modelHash,
    checkpoint_bytes: modelBytes.length,
    updated_at: "2026-12-13T00:00:00.000Z"
  }];
  const mock = await mockSupabase(statusRows, checkpoint);
  try {
    const result = await runPreflight(mock.base, statusRows, checkpoint);
    assert.equal(result.checkpoint.available, true);
    assert.equal(result.checkpoint.steps, 42);
    assert.equal(result.checkpoint.optimizer, "adamw");
    assert.equal(result.checkpoint.sha256, modelHash);
    assert.equal(result.requiresFreshModelApproval, false);
    assert.ok(mock.calls.every(call => call.method === "GET"), "checkpoint validation must remain read-only");
  } finally {
    await new Promise(resolve => mock.server.close(resolve));
  }
});
