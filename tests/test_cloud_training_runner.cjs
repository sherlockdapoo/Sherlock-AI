const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const {spawn} = require("node:child_process");
const crypto = require("node:crypto");
const http = require("node:http");

const root = path.join(__dirname, "..");
const runner = path.join(root, "scripts", "cloud-training-runner.cjs");

function runSession(checkpointPath, resumePath, extraEnv = {}) {
  return new Promise((resolve, reject) => {
    const env = {
      ...process.env,
      HF_TOKEN: "test-hf-token-for-private-repo",
      PYTHONPATH: path.join(root, "tests/fixtures"),
      SH_HF_TEST_STORE_DIR: path.join(os.tmpdir(), "sherlock-hf-store-tests"),
      SH_CLOUD_CHECKPOINT: checkpointPath,
      SH_CLOUD_TRAINING_MINUTES: "2",
      SH_CLOUD_MAX_STEPS: "1",
      SH_CLOUD_DETAILED_PROFILE: "1",
      SH_CLOUD_RESUME: resumePath || "",
      ...extraEnv
    };
    const child = spawn(process.execPath, [runner], {cwd: root, env, stdio: ["ignore", "pipe", "pipe"]});
    let stdout = "", stderr = "";
    child.stdout.on("data", chunk => { stdout += chunk; });
    child.stderr.on("data", chunk => { stderr += chunk; });
    const timeout = setTimeout(() => child.kill("SIGKILL"), 8 * 60 * 1000);
    child.on("error", error => { clearTimeout(timeout); reject(error); });
    child.on("close", code => {
      clearTimeout(timeout);
      if (code !== 0) return reject(new Error("Cloud runner exited " + code + "\n" + stderr + "\n" + stdout.slice(-12000)));
      resolve(stdout);
    });
  });
}

test("CPU cloud runner trains on full v2.1 corpus and resumes its latest checkpoint", {timeout: 1000000}, async () => {
  const directory = fs.mkdtempSync(path.join(os.tmpdir(), "sherlock-cloud-runner-"));
  const checkpoint = path.join(directory, "checkpoint.json");
  try {
    const firstLog = await runSession(checkpoint, "");
    assert.match(firstLog, /"event":"runner-start".*"detailedProfiling":true/);
    assert.match(firstLog, /"event":"dataset-ready"/);
    const streamEvents = firstLog.split(/\r?\n/)
      .filter(line => line.includes('"event":"dataset-stream-complete"'))
      .map(line => JSON.parse(line));
    assert.deepEqual(streamEvents.map(event => [event.split, event.phase, event.records]), [
      ["train", "count", 47650],
      ["validation", "count", 3983],
      ["train", "encode", 47650],
      ["validation", "encode", 3983]
    ], "the cloud loader must stream every indexed split in both bounded passes");
    for (const event of streamEvents) {
      assert.equal(event.verified, true, "each stream pass must verify its indexed byte ranges");
      assert.equal(event.memoryBounded, true, "the cloud loader must report bounded range reads");
      assert.ok(event.maxBlockBytes > 0 && event.maxBlockBytes <= 65536,
        "the loader must never buffer more than one indexed 64 KiB block at a time");
      assert.ok(event.bytes > 0 && event.blocks > 0);
    }
    assert.match(firstLog, /"event":"training-complete"/);
    const first = JSON.parse(fs.readFileSync(checkpoint, "utf8"));
    assert.equal(first.schema, "sherlock-cloud-checkpoint");
    assert.equal(first.dataset_revision, "sherlock-public-conversation-v2.1-2026-12");
    assert.equal(first.model_compatibility, "sherlock-conversation-corpus-v2.1-model-2026-12");
    assert.equal(first.metadata.steps, 1);
    assert.equal(first.metadata.optimizerStep, 1);
    assert.equal(first.metadata.optimizer, "adamw");
    // Simulate a validation-driven adaptive LR reduction and verify resume keeps it.
    first.metadata.learningRate = 0.00025;
    fs.writeFileSync(checkpoint, JSON.stringify(first));
    assert.equal(first.model_buffer_bytes, 167008 * 3 * 4);
    assert.equal(crypto.createHash("sha256").update(Buffer.from(first.model_buffer_base64, "base64")).digest("hex"), first.model_buffer_sha256);

    const secondLog = await runSession(checkpoint, checkpoint);
    assert.match(secondLog, /"event":"checkpoint-restored"/);
    assert.match(secondLog, /"event":"training-complete"/);
    const second = JSON.parse(fs.readFileSync(checkpoint, "utf8"));
    assert.equal(second.metadata.steps, 2);
    assert.equal(second.metadata.optimizerStep, 2);
    assert.equal(second.metadata.optimizer, "adamw");
    assert.equal(second.metadata.learningRate, 0.00025);
  } finally {
    fs.rmSync(directory, {recursive: true, force: true});
  }
});

test("CPU runner automatically resumes the latest private cloud checkpoint and publishes status", {timeout: 1000000}, async () => {
  const directory = fs.mkdtempSync(path.join(os.tmpdir(), "sherlock-cloud-storage-"));
  const seedPath = path.join(directory, "seed-checkpoint.json");
  const outputPath = path.join(directory, "checkpoint.json");
  const calls = [];
  let reportFailuresRemaining = 1;
  const seedLog = await runSession(seedPath, "");
  assert.match(seedLog, /"event":"training-complete"/);
  assert.match(seedLog, /"runtimeProfile":\{"batches":[1-9]/, "worker progress logs should expose measured batch timings");
  const seed = JSON.parse(fs.readFileSync(seedPath, "utf8"));
  const server = http.createServer(async (req, res) => {
    const chunks = [];
    for await (const chunk of req) chunks.push(chunk);
    const body = Buffer.concat(chunks);
    calls.push({method:req.method,url:req.url,authorization:req.headers.authorization,body});
    if (req.method === "POST" && req.url.includes("/rest/v1/sherlock_cloud_training_reports") && reportFailuresRemaining > 0) {
      reportFailuresRemaining--;
      res.writeHead(520, {"Content-Type":"text/plain"});
      res.end("temporary upstream failure");
      return;
    }
    if (req.method === "GET" && req.url.includes("sherlock_cloud_training_status")) {
      res.writeHead(200, {"Content-Type":"application/json"});
      res.end(JSON.stringify([{training_series_id:777,dataset_revision:"sherlock-public-conversation-v2.1-2026-12",model_compatibility:"sherlock-conversation-corpus-v2.1-model-2026-12"}]));
      return;
    }
    if (req.method === "GET" && req.url.includes("/storage/v1/object/sherlock-model-checkpoints/v2.1/latest/checkpoint.json")) {
      res.writeHead(200, {"Content-Type":"application/json"});
      res.end(JSON.stringify(seed));
      return;
    }
    res.writeHead(200, {"Content-Type":"application/json"});
    res.end(JSON.stringify({ok:true}));
  });
  await new Promise(resolve => server.listen(0, "127.0.0.1", resolve));
  const base = "http://127.0.0.1:" + server.address().port;
  try {
    const log = await runSession(outputPath, "", {
      SUPABASE_URL:base,
      SUPABASE_SERVICE_ROLE_KEY:"test-service-role-key",
      GITHUB_RUN_ID:"12345",
      GITHUB_SERVER_URL:"https://github.com",
      GITHUB_REPOSITORY:"sherlockdapoo/Sherlock-AI",
      SH_CLOUD_SESSION_NUMBER:"1",
      SH_CLOUD_SESSIONS_TOTAL:"1",
      SH_CLOUD_MAX_STEPS:"700"
    });
    assert.match(log, /"event":"checkpoint-restored","source":"latest-private-cloud","steps":1/);
    assert.match(log, /"event":"cloud-checkpoint-persisted"/);
    assert.match(log, /"event":"cloud-persistence-retry".*"attempt":1/, "temporary Supabase failures should be retried");
    const hfStore = path.join(os.tmpdir(), "sherlock-hf-store-tests", "Sherlockpoo", "sherlock-ai-v2-1-checkpoints", "v2.1");
    const uploaded = JSON.parse(fs.readFileSync(path.join(hfStore, "latest", "checkpoint.json"), "utf8"));
    const previous = JSON.parse(fs.readFileSync(path.join(hfStore, "previous", "checkpoint.json"), "utf8"));
    assert.equal(previous.metadata.steps, 1, "previous checkpoint must be retained before latest is replaced");
    assert.equal(uploaded.metadata.steps, 701, "automatic resume must continue from the saved update and perform the requested new updates");
    const status = calls.filter(x => x.method === "POST" && x.url.includes("/rest/v1/sherlock_cloud_training_status"));
    assert.ok(status.length >= 1, "runner should publish at least one status report");
    const finalStatus = JSON.parse(status.at(-1).body.toString("utf8"));
    assert.equal(finalStatus.run_id, 12345);
    assert.equal(finalStatus.status, "completed");
    assert.equal(finalStatus.dataset_revision, "sherlock-public-conversation-v2.1-2026-12");
    assert.equal(finalStatus.training_series_id, 777);
    const reports = calls.filter(x => x.method === "POST" && x.url.includes("/rest/v1/sherlock_cloud_training_reports"));
    assert.ok(reports.length >= 1, "runner should append periodic metric reports");
    const reportRows = reports.map(x => JSON.parse(x.body.toString("utf8")));
    const report = reportRows.at(-1);
    assert.equal(report.training_series_id, 777);
    assert.equal(report.dataset_revision, "sherlock-public-conversation-v2.1-2026-12");
    assert.ok(Object.prototype.hasOwnProperty.call(report, "runtime_profile"), "reports should include the runtime profile field");
    assert.ok(report.runtime_profile && report.runtime_profile.batches > 0, "final report should include measured worker batch timings");
    assert.equal(report.runtime_profile.detailed, true, "detailed profiling setting should reach the report");
    const firstProfileIndex = reportRows.findIndex(row => row.runtime_profile && row.runtime_profile.batches > 0);
    assert.notEqual(firstProfileIndex, -1, "at least one report should publish worker timings");
    assert.ok(firstProfileIndex < reportRows.length - 1,
      "worker timings should be published during training, not only in the final stop message");
    assert.ok(reportRows.slice(firstProfileIndex).every(row => row.runtime_profile && row.runtime_profile.batches > 0),
      "evaluation reports must retain timings from throttled progress messages");
    assert.ok(Object.prototype.hasOwnProperty.call(report, "comparable_diagnostics"), "reports should include comparable diagnostic data");
    assert.ok(Object.prototype.hasOwnProperty.call(report, "backend_reason"), "reports should include backend fallback details");
  } finally {
    await new Promise(resolve => server.close(resolve));
    fs.rmSync(directory, {recursive:true, force:true});
    fs.rmSync(path.join(os.tmpdir(), "sherlock-hf-store-tests"), {recursive:true, force:true});
  }
});
