const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const os = require("node:os");
const path = require("node:path");
const {spawn} = require("node:child_process");
const crypto = require("node:crypto");

const root = path.join(__dirname, "..");
const runner = path.join(root, "scripts", "cloud-training-runner.cjs");

const runnerSource = fs.readFileSync(runner, "utf8");
const preflightSource = fs.readFileSync(path.join(root, "scripts", "cloud-training-preflight.cjs"), "utf8");
const workerSource = fs.readFileSync(path.join(root, "neural-worker-v02149.js"), "utf8");
const trainingWorkflow = fs.readFileSync(path.join(root, ".github/workflows/sherlock-cpu-cloud-training.yml"), "utf8");
const metricsStoreSource = fs.readFileSync(path.join(root, "scripts", "hf-metrics-store.py"), "utf8");

test("cloud remote retry and log formatting guards remain correct", () => {
  const lines = runnerSource.split(/\r?\n/);
  const retryLine = lines.find(line => line.includes("const transient ="));
  assert.ok(retryLine, "runner must define transient HTTP retry detection");
  assert.match(retryLine, /504\)\\b/, "HTTP retry expression must use a real regex word boundary");
  assert.doesNotMatch(retryLine, /504\)\\\\b/, "HTTP retry expression must not match a literal backslash-b");
  const retryLogLine = lines.find(line => line.includes("cloud-metrics-retry"));
  const warningLogLine = lines.find(line => line.includes("cloud-metrics-warning"));
  assert.match(retryLogLine, /\\n"\);$/, "retry events must end with a real newline");
  assert.match(warningLogLine, /\\n"\);$/, "warning events must end with a real newline");
  assert.match(metricsStoreSource, /history exceeds the 2500-row retention limit/);
  assert.doesNotMatch(metricsStoreSource, /history exceeds the 500-row retention limit/);
});

test("Hugging Face checkpoint uploads are paced while stop and errors force the newest save", () => {
  assert.match(runnerSource, /const REMOTE_CHECKPOINT_INTERVAL_STEPS = 250/);
  assert.match(runnerSource, /checkpointSteps - lastRemoteCheckpointQueuedSteps < REMOTE_CHECKPOINT_INTERVAL_STEPS/);
  assert.match(runnerSource, /\(m\.type===\"stopped\" \|\| m\.type===\"error\"\) && latest/);
  assert.match(runnerSource, /queueCloudCheckpoint\(latest, true\)/);
  assert.match(runnerSource, /if\(m\.type===\"latest-checkpoint\"\)saveCheckpoint\(m\)/);
});

test("worker, runner and preflight use the same supported learning-rate set",()=>{
 const readRates=(source,name)=>{
  const start=source.indexOf("const "+name+" = new Set([");
  assert.ok(start>=0,"missing supported learning-rate set: "+name);
  const end=source.indexOf("]);",start);
  assert.ok(end>start,"unterminated supported learning-rate set: "+name);
  return [...source.slice(start,end).matchAll(/\d+\.\d+/g)].map(value=>Number(value[0])).sort((a,b)=>a-b);
 };
 assert.deepEqual(readRates(runnerSource,"supportedLearningRates"),readRates(preflightSource,"supportedLearningRates"));
 assert.deepEqual(readRates(runnerSource,"supportedLearningRates"),readRates(workerSource,"SUPPORTED_LEARNING_RATES"));
});
test("fresh model bootstrap requires an explicit workflow approval",()=>{
  assert.match(trainingWorkflow,/allow_fresh_model:[\s\S]*?required: false[\s\S]*?default: false[\s\S]*?type: boolean/);
  assert.match(trainingWorkflow,/SH_CLOUD_ALLOW_FRESH_MODEL: \$\{\{ inputs\.allow_fresh_model && '1' \|\| '0' \}\}/);
  assert.match(runnerSource,/if \(!resumeDocument && !freshModelApprovalGranted\)/);
  assert.match(runnerSource,/supportedLearningRates\.has\(Number\(m\.learningRate\)\)/);
});

function runSession(checkpointPath, resumePath, extraEnv = {}) {
  return new Promise((resolve, reject) => {
    const env = {
      ...process.env,
      HF_TOKEN: "test-hf-token-for-private-repo",
      PYTHONPATH: path.join(root, "tests/fixtures"),
      SH_HF_TEST_STORE_DIR: path.join(path.dirname(checkpointPath), "hf-store"),
      SH_CLOUD_CHECKPOINT: checkpointPath,
      SH_CLOUD_TRAINING_MINUTES: "2",
      SH_CLOUD_MAX_STEPS: "1",
      SH_CLOUD_DETAILED_PROFILE: "1",
      SH_CLOUD_ALLOW_FRESH_MODEL: "1",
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


test("CPU cloud runner refuses to start a fresh model without explicit approval",{timeout:1000000},async()=>{
  const directory=fs.mkdtempSync(path.join(os.tmpdir(),"sherlock-cloud-no-fresh-"));
  const checkpoint=path.join(directory,"checkpoint.json");
  try{
    await assert.rejects(
      runSession(checkpoint,"",{SH_CLOUD_ALLOW_FRESH_MODEL:"0"}),
      /Refusing to start a fresh model without explicit allow_fresh_model approval/
    );
    assert.equal(fs.existsSync(checkpoint),false,"a blocked fresh start must not write a checkpoint");
  }finally{
    fs.rmSync(directory,{recursive:true,force:true});
  }
});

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

test("CPU runner resumes the private checkpoint and publishes bounded public metrics",{timeout:1000000},async()=>{
  const directory=fs.mkdtempSync(path.join(os.tmpdir(),"sherlock-cloud-storage-"));
  const seedPath=path.join(directory,"seed-checkpoint.json");
  const outputPath=path.join(directory,"checkpoint.json");
  try{
    const seedLog=await runSession(seedPath,"",{
      GITHUB_RUN_ID:"777",GITHUB_SERVER_URL:"https://github.com",
      GITHUB_REPOSITORY:"sherlockdapoo/Sherlock-AI",SH_CLOUD_MAX_STEPS:"1"
    });
    assert.match(seedLog,/"event":"training-complete"/);
    assert.match(seedLog,/"runtimeProfile":\{"batches":[1-9]/,"worker progress logs should expose measured batch timings");
    const metricsPath=path.join(directory,"hf-store","Sherlockpoo","sherlock-ai-v2-1-metrics","metrics.json");
    const seedMetrics=JSON.parse(fs.readFileSync(metricsPath,"utf8"));
    assert.equal(seedMetrics.schema,"sherlock-ai-cloud-metrics");
    assert.equal(seedMetrics.status.training_series_id,777);
    assert.equal(seedMetrics.status.status,"completed");
    assert.ok(seedMetrics.history.length>0,"runner should append periodic metric history");
    const log=await runSession(outputPath,"",{
      GITHUB_RUN_ID:"12345",GITHUB_SERVER_URL:"https://github.com",
      GITHUB_REPOSITORY:"sherlockdapoo/Sherlock-AI",SH_CLOUD_SESSION_NUMBER:"1",
      SH_CLOUD_SESSIONS_TOTAL:"1",SH_CLOUD_MAX_STEPS:"700"
    });
    assert.match(log,/"event":"checkpoint-restored","source":"latest-private-cloud","steps":1/);
    assert.match(log,/"event":"cloud-checkpoint-persisted"/);
    assert.match(log,/"event":"cloud-metrics-persisted".*"store":"huggingface-public"/);
    const checkpointRoot=path.join(directory,"hf-store","Sherlockpoo","sherlock-ai-v2-1-checkpoints","v2.1");
    const uploaded=JSON.parse(fs.readFileSync(path.join(checkpointRoot,"latest","checkpoint.json"),"utf8"));
    const previous=JSON.parse(fs.readFileSync(path.join(checkpointRoot,"previous","checkpoint.json"),"utf8"));
    assert.ok(previous.metadata.steps>=1&&previous.metadata.steps<uploaded.metadata.steps,
      "previous checkpoint must be the valid checkpoint immediately preceding latest");
    assert.equal(uploaded.metadata.steps,701,"automatic resume must continue from the saved update and perform the requested new updates");
    const metrics=JSON.parse(fs.readFileSync(metricsPath,"utf8"));
    assert.equal(metrics.status.run_id,12345);
    assert.equal(metrics.status.status,"completed");
    assert.equal(metrics.status.dataset_revision,"sherlock-public-conversation-v2.1-2026-12");
    assert.equal(metrics.status.training_series_id,777,"a resumed run should retain its training series");
    assert.ok(metrics.history.length>=2,"metric history should survive a new chained workflow session");
    const report=metrics.history.at(-1);
    assert.equal(report.training_series_id,777);
    assert.equal(report.dataset_revision,"sherlock-public-conversation-v2.1-2026-12");
    assert.ok(metrics.status.runtime_profile&&metrics.status.runtime_profile.batches>0,"latest status should include measured worker batch timings");
    assert.equal(metrics.status.runtime_profile.detailed,true,"detailed profiling setting should reach the status");
    assert.ok(Object.prototype.hasOwnProperty.call(metrics.status,"comparable_diagnostics"));
    assert.ok(Object.prototype.hasOwnProperty.call(metrics.status,"backend_reason"));
    assert.ok(!Object.prototype.hasOwnProperty.call(report,"runtime_profile"),"history rows should remain compact");
    assert.ok(metrics.history.length<=2500,"public metric history must remain bounded");
  }finally{fs.rmSync(directory,{recursive:true,force:true});}
});

test("CPU runner keeps the latest checkpoint durable when the previous-slot upload is rate-limited", {timeout: 1000000}, async () => {
  const directory = fs.mkdtempSync(path.join(os.tmpdir(), "sherlock-cloud-previous-rate-limit-"));
  const checkpoint = path.join(directory, "checkpoint.json");
  const store = path.join(directory, "hf-store", "Sherlockpoo", "sherlock-ai-v2-1-checkpoints", "v2.1");
  try {
    await runSession(checkpoint, "", {SH_CLOUD_MAX_STEPS:"1"});
    const previousPath = path.join(store, "previous", "checkpoint.json");
    const previousBefore = JSON.parse(fs.readFileSync(previousPath, "utf8"));
    const log = await runSession(checkpoint, "", {
      SH_CLOUD_MAX_STEPS:"1",
      SH_HF_TEST_FAIL_PREVIOUS_UPLOAD:"1"
    });
    assert.match(log, /"event":"cloud-checkpoint-previous-warning".*"latestCheckpointPersisted":true/);
    assert.match(log, /"event":"training-complete"/);
    const latest = JSON.parse(fs.readFileSync(path.join(store, "latest", "checkpoint.json"), "utf8"));
    assert.equal(latest.metadata.steps, 2, "the newest checkpoint must be uploaded before attempting its optional backup");
    const previousAfter = JSON.parse(fs.readFileSync(previousPath, "utf8"));
    assert.equal(previousAfter.model_buffer_sha256, previousBefore.model_buffer_sha256,
      "a failed backup upload must leave the existing previous checkpoint untouched");
  } finally {
    fs.rmSync(directory, {recursive:true, force:true});
  }
});

test("CPU runner falls back to the previous private checkpoint when latest is corrupt", {timeout: 1000000}, async () => {
  const directory = fs.mkdtempSync(path.join(os.tmpdir(), "sherlock-cloud-fallback-"));
  const checkpoint = path.join(directory, "checkpoint.json");
  const store = path.join(directory, "hf-store", "Sherlockpoo", "sherlock-ai-v2-1-checkpoints", "v2.1");
  try {
    await runSession(checkpoint, "", {SH_CLOUD_MAX_STEPS:"1"});
    await runSession(checkpoint, "", {SH_CLOUD_MAX_STEPS:"1"});
    const latest = path.join(store, "latest", "checkpoint.json");
    const previous = path.join(store, "previous", "checkpoint.json");
    const previousDoc = JSON.parse(fs.readFileSync(previous, "utf8"));
    const latestDoc = JSON.parse(fs.readFileSync(latest, "utf8"));
    assert.equal(previousDoc.metadata.steps, 1);
    assert.equal(latestDoc.metadata.steps, 2);
    fs.writeFileSync(latest, "{corrupt checkpoint");
    const log = await runSession(checkpoint, "", {SH_CLOUD_MAX_STEPS:"1"});
    assert.match(log, /"event":"checkpoint-fallback-restored","source":"previous-private-cloud"/);
    assert.match(log, /"event":"checkpoint-restored","source":"previous-private-cloud","steps":1/);
    const repaired = JSON.parse(fs.readFileSync(latest, "utf8"));
    assert.equal(repaired.metadata.steps, 2, "training must continue from the valid previous checkpoint");
  } finally {
    fs.rmSync(directory, {recursive: true, force: true});
  }
});

test("explicit fresh-model approval can recover when both remote checkpoint slots are incompatible",{timeout:1000000},async()=>{
 const directory=fs.mkdtempSync(path.join(os.tmpdir(),"sherlock-cloud-corrupt-slots-"));
 const checkpoint=path.join(directory,"checkpoint.json");
 const store=path.join(directory,"hf-store","Sherlockpoo","sherlock-ai-v2-1-checkpoints","v2.1");
 try{
  for(const slot of ["latest","previous"]){
   const target=path.join(store,slot);
   fs.mkdirSync(target,{recursive:true});
   fs.writeFileSync(path.join(target,"checkpoint.json"),JSON.stringify({corrupt:true}));
  }
  const log=await runSession(checkpoint,"");
  assert.match(log,/"event":"checkpoint-incompatible"/);
  assert.match(log,/"event":"training-complete"/);
  const saved=JSON.parse(fs.readFileSync(checkpoint,"utf8"));
  assert.equal(saved.metadata.batchSize,32);
 }finally{fs.rmSync(directory,{recursive:true,force:true});}
});

test("manual resume artifact overrides damaged remote latest and previous checkpoint slots",{timeout:1000000},async()=>{
 const directory=fs.mkdtempSync(path.join(os.tmpdir(),"sherlock-cloud-manual-recovery-"));
 const checkpoint=path.join(directory,"checkpoint.json");
 const manual=path.join(directory,"manual-checkpoint.json");
 const store=path.join(directory,"hf-store","Sherlockpoo","sherlock-ai-v2-1-checkpoints","v2.1");
 try{
  await runSession(checkpoint,"");
  fs.copyFileSync(checkpoint,manual);
  for(const slot of ["latest","previous"]){
   const target=path.join(store,slot);
   fs.mkdirSync(target,{recursive:true});
   fs.writeFileSync(path.join(target,"checkpoint.json"),JSON.stringify({corrupt:true}));
  }
  const log=await runSession(checkpoint,manual);
  assert.match(log,/"event":"checkpoint-restored","source":"manual-artifact"/);
  assert.match(log,/"event":"training-complete"/);
  const latest=JSON.parse(fs.readFileSync(path.join(store,"latest","checkpoint.json"),"utf8"));
  assert.equal(latest.metadata.batchSize,32);
  const previous=JSON.parse(fs.readFileSync(path.join(store,"previous","checkpoint.json"),"utf8"));
  assert.equal(previous.model_buffer_sha256,JSON.parse(fs.readFileSync(manual,"utf8")).model_buffer_sha256);
 }finally{
  fs.rmSync(directory,{recursive:true,force:true});
 }
});

test("public metrics upload failures do not fail durable private checkpoint saves", {timeout: 1000000}, async () => {
  const directory=fs.mkdtempSync(path.join(os.tmpdir(),"sherlock-cloud-metrics-upload-failure-"));
  const checkpoint=path.join(directory,"checkpoint.json");
  try{
    const log=await runSession(checkpoint,"",{SH_HF_TEST_FAIL_METRICS_UPLOAD:"1"});
    assert.match(log,/"event":"training-complete"/);
    const latest=path.join(directory,"hf-store","Sherlockpoo","sherlock-ai-v2-1-checkpoints","v2.1","latest","checkpoint.json");
    const saved=JSON.parse(fs.readFileSync(latest,"utf8"));
    assert.equal(saved.metadata.steps,1);
    assert.equal(saved.metadata.batchSize,32);
    assert.equal(saved.dataset_revision,"sherlock-public-conversation-v2.1-2026-12");
  }finally{fs.rmSync(directory,{recursive:true,force:true});}
});

test("unavailable public metrics do not block private checkpoint restore or training", {timeout: 1000000}, async () => {
  const directory=fs.mkdtempSync(path.join(os.tmpdir(),"sherlock-cloud-metrics-download-failure-"));
  const checkpoint=path.join(directory,"checkpoint.json");
  try{
    const log=await runSession(checkpoint,"",{SH_HF_TEST_FAIL_METRICS_DOWNLOAD:"1"});
    assert.match(log,/"event":"training-complete"/);
    const latest=path.join(directory,"hf-store","Sherlockpoo","sherlock-ai-v2-1-checkpoints","v2.1","latest","checkpoint.json");
    assert.ok(fs.existsSync(latest),"private checkpoint must still be persisted");
    const metrics=path.join(directory,"hf-store","Sherlockpoo","sherlock-ai-v2-1-metrics","metrics.json");
    assert.ok(!fs.existsSync(metrics),"failed metrics reads must not overwrite remote metrics history");
  }finally{fs.rmSync(directory,{recursive:true,force:true});}
});

test("private checkpoint upload failures cannot be swallowed by later metrics writes", {timeout: 1000000}, async () => {
  const directory = fs.mkdtempSync(path.join(os.tmpdir(), "sherlock-cloud-persist-failure-"));
  const checkpoint = path.join(directory, "checkpoint.json");
  try {
    await assert.rejects(
      runSession(checkpoint, "", {SH_HF_TEST_FAIL_LATEST_UPLOAD:"1"}),
      /Cloud runner exited 1[\\s\\S]*Private cloud checkpoint persistence failed|cloud-checkpoint-persistence-failed/
    );
  } finally {
    fs.rmSync(directory, {recursive:true, force:true});
  }
});

test("local Hugging Face cache misses are not mistaken for missing remote checkpoints or metrics", {timeout: 1000000}, async () => {
  for (const repoId of [
    "Sherlockpoo/sherlock-ai-v2-1-checkpoints",
    "Sherlockpoo/sherlock-ai-v2-1-metrics"
  ]) {
    const directory = fs.mkdtempSync(path.join(os.tmpdir(), "sherlock-cloud-local-miss-"));
    try {
      await assert.rejects(
        runSession(path.join(directory, "checkpoint.json"), "", {SH_HF_TEST_LOCAL_MISS_REPO:repoId}),
        /Cloud runner exited 1/
      );
    } finally {
      fs.rmSync(directory, {recursive:true, force:true});
    }
  }
});

test("runner always clears its time-budget timer when worker start or completion fails", () => {
  assert.ok(runnerSource.includes('try {\n    await send(w,{type:"start"'));
  assert.ok(runnerSource.includes('finally {\n    clearTimeout(stopTimer);'));
  assert.ok(runnerSource.includes("done.catch(() => {});"));
  assert.ok(runnerSource.includes("if (remoteCheckpointFailure) throw new Error"));
});

test("automatic continuation is checkpoint-first and continues until the user cancels the workflow",()=>{
  assert.match(trainingWorkflow,/if:\s*>-[\s\S]*?!cancelled\(\)/);
  assert.match(trainingWorkflow,/auto_continue:[\s\S]*?default: true[\s\S]*?type: boolean/);
  assert.match(trainingWorkflow,/actions: write/);
  assert.match(trainingWorkflow,/needs: \[train-1, train-2, train-3\]/);
  assert.match(trainingWorkflow,/inputs\.auto_continue/);
  assert.match(trainingWorkflow,/inputs\.max_steps == '0'/);
  assert.match(trainingWorkflow,/createWorkflowDispatch/);
  assert.match(trainingWorkflow,/resume_run_id: ""/);
  assert.match(trainingWorkflow,/max_steps: "0"/);
  assert.equal((trainingWorkflow.match(/Restore verified V2\.1 corpus cache/g)||[]).length,3,
    "each isolated job should restore the same immutable dataset cache");
  assert.equal((trainingWorkflow.match(/Cache Python package downloads/g)||[]).length,3,
    "each isolated job should reuse pip downloads");
  assert.match(trainingWorkflow,/range-index\.json/);
  assert.match(trainingWorkflow,/manifest\.json/);
});


test("conversation-first fine-tuning excludes unrelated task families from sampling and checkpoint selection",()=>{
  assert.ok(workerSource.includes("const CONVERSATION_FAMILY_INDEX = 6;"));
  assert.ok(workerSource.includes("const familyIndex = CONVERSATION_FAMILY_INDEX;"));
  assert.ok(workerSource.includes("samplingWeight: Math.sqrt(groupedExamples.length)"));
  assert.ok(workerSource.includes("const totalWeight = subtasks.reduce((sum, subtask) => sum + subtask.samplingWeight, 0)"));
  assert.ok(workerSource.includes("activeTrainingFamilyIndices = trainExamplesByFamily[CONVERSATION_FAMILY_INDEX]"));
  assert.ok(workerSource.includes("if (familyIndex !== CONVERSATION_FAMILY_INDEX) continue;"));
  assert.ok(workerSource.includes('checkpointMetric: "conversation-family macro validation loss"'));
  assert.ok(workerSource.includes('trainingSamplingPolicy: "conversation-only-sqrt-subtask-uniform-example"'));
  assert.ok(workerSource.includes('accuracyScope: "conversation-only-next-token"'));
  assert.ok(workerSource.includes('checkpointObjective: "conversation-only-v1"'));
  assert.ok(runnerSource.includes('m.checkpointObjective === "conversation-only-v1" ? m.bestMacroValidationLoss : null'));
  assert.ok(runnerSource.includes('const sameValidationObjective = m.checkpointObjective === "conversation-only-v1"'));
  assert.ok(runnerSource.includes("accuracy:sameValidationObjective ? m.accuracy : undefined"));
  assert.ok(!workerSource.includes("activeTrainingFamilyIndices[randomInt(activeTrainingFamilyIndices.length)]"));
  assert.ok(runnerSource.includes("accuracy_scope:m.accuracyScope || \"conversation-only-next-token\""));
  assert.ok(runnerSource.includes('resumeDocument.metadata?.checkpointObjective !== "conversation-only-v1"'));
  assert.ok(runnerSource.includes('metricsDocument.status?.accuracy_scope !== "conversation-only-next-token"'));
  assert.ok(runnerSource.includes('reason:"validation-objective-changed"'));
});


test("Hugging Face persistence runs asynchronously so uploads cannot freeze worker progress", {timeout: 1000000}, async () => {
  const directory = fs.mkdtempSync(path.join(os.tmpdir(), "sherlock-cloud-async-upload-"));
  const checkpoint = path.join(directory, "checkpoint.json");
  try {
    const log = await runSession(checkpoint, "", {
      SH_CLOUD_MAX_STEPS: "550",
      SH_HF_TEST_UPLOAD_DELAY_SECONDS: "30"
    });
    const rows = log.split(/\r?\n/).filter(Boolean).map(line => {
      try { return JSON.parse(line); } catch { return null; }
    }).filter(Boolean);
    const delayedPersist = rows.findIndex(row => row.event === "cloud-checkpoint-persisted" && Number(row.steps) >= 250);
    assert.ok(delayedPersist >= 0, "the delayed 250-step private checkpoint upload must complete");
    assert.ok(rows.slice(0, delayedPersist).some(row =>
      row.type === "progress" && Number(row.steps) > 500
    ), "training must continue past 500 steps while the 250-step checkpoint upload is still in flight");
    assert.ok(rows.some(row => row.event === "training-complete"),
      "the run must finish after queued checkpoint writes drain");
  } finally {
    fs.rmSync(directory, {recursive:true, force:true});
  }
});

test("cloud runner has bounded asynchronous Hub commands and a worker-stall safe stop", () => {
  assert.match(runnerSource, /const execFileAsync = promisify\(execFile\)/);
  assert.doesNotMatch(runnerSource, /execFileSync/);
  assert.match(runnerSource, /timeout:HF_CHECKPOINT_COMMAND_TIMEOUT_MS/);
  assert.match(runnerSource, /timeout:HF_METRICS_COMMAND_TIMEOUT_MS/);
  assert.match(runnerSource, /WORKER_STALL_TIMEOUT_MS = 180 \* 1000/);
  assert.match(runnerSource, /worker-stall-detected/);
  assert.match(runnerSource, /requestSafeStop\("worker-stall"\)/);
  assert.match(runnerSource, /clearInterval\(stallTimer\)/);
});

test("session training limit reserves time for setup, checkpoint persistence and shutdown", () => {
  assert.match(runnerSource, /Math\.min\(330, Number\(process\.env\.SH_CLOUD_TRAINING_MINUTES\) \|\| 330\)/);
  assert.match(trainingWorkflow, /training_minutes:[\s\S]*?default: "330"/);
  assert.match(trainingWorkflow, /fallback>330/);
  assert.match(trainingWorkflow, /v<1\|\|v>330/);
  assert.equal((trainingWorkflow.match(/timeout-minutes: 360/g) || []).length, 3,
    "each isolated training job must retain the six-hour hosted-runner hard limit");
});
