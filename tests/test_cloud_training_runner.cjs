const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const {spawn} = require("node:child_process");
const crypto = require("node:crypto");

const root = path.join(__dirname, "..");
const runner = path.join(root, "scripts", "cloud-training-runner.cjs");

function runSession(checkpointPath, resumePath) {
  return new Promise((resolve, reject) => {
    const env = {
      ...process.env,
      SH_CLOUD_CHECKPOINT: checkpointPath,
      SH_CLOUD_TRAINING_MINUTES: "1",
      SH_CLOUD_MAX_STEPS: "1",
      SH_CLOUD_RESUME: resumePath || ""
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

test("CPU cloud runner trains on full v1 corpus and resumes its latest checkpoint", {timeout: 1000000}, async () => {
  const directory = fs.mkdtempSync(path.join(os.tmpdir(), "sherlock-cloud-runner-"));
  const checkpoint = path.join(directory, "checkpoint.json");
  try {
    const firstLog = await runSession(checkpoint, "");
    assert.match(firstLog, /"event":"dataset-ready"/);
    assert.match(firstLog, /"event":"training-complete"/);
    const first = JSON.parse(fs.readFileSync(checkpoint, "utf8"));
    assert.equal(first.schema, "sherlock-cloud-checkpoint");
    assert.equal(first.dataset_revision, "sherlock-public-conversation-v1-2026-12");
    assert.equal(first.model_compatibility, "sherlock-conversation-corpus-v1-model-2026-12");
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
