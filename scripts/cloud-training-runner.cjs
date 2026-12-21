#!/usr/bin/env node
"use strict";
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const crypto = require("node:crypto");
const {execFile} = require("node:child_process");
const {promisify} = require("node:util");
const execFileAsync = promisify(execFile);
const {performance} = require("node:perf_hooks");
const root = path.resolve(__dirname, "..");
const dataDir = path.join(root, "data/public-conversation-v2.1");
const index = JSON.parse(fs.readFileSync(path.join(dataDir, "range-index.json"), "utf8"));
const manifest = JSON.parse(fs.readFileSync(path.join(dataDir, "manifest.json"), "utf8"));
const hfDatasetRevision = "a50ec348e09160f44d0a4a01ef39c6f6855df4f2"; // Immutable Hugging Face corpus v2.1 revision.
const hfDatasetBaseUrl = "https://huggingface.co/datasets/Sherlockpoo/sherlock-conversation-corpus-v2-1/resolve/" + hfDatasetRevision + "/";
const indexHash = crypto.createHash("sha256").update(JSON.stringify(index)).digest("hex");
const workerSource = fs.readFileSync(path.join(root, "neural-worker-v02149.js"), "utf8");
const checkpointPath = path.resolve(process.env.SH_CLOUD_CHECKPOINT || "cloud-checkpoint/checkpoint.json");
const resumePath = process.env.SH_CLOUD_RESUME || "";
const minutes = Math.max(1, Math.min(330, Number(process.env.SH_CLOUD_TRAINING_MINUTES) || 330));
const maxSteps = Math.max(0, Math.floor(Number(process.env.SH_CLOUD_MAX_STEPS) || 0));
const detailedProfiling = process.env.SH_CLOUD_DETAILED_PROFILE === "1";
const HF_CHECKPOINT_COMMAND_TIMEOUT_MS = 8 * 60 * 1000;
const HF_METRICS_COMMAND_TIMEOUT_MS = 2 * 60 * 1000;
const WORKER_STALL_TIMEOUT_MS = 180 * 1000;
const WORKER_STALL_CHECK_INTERVAL_MS = 30 * 1000;
const parameterCount = 167008;
const supportedLearningRates = new Set([
  0.0000625, 0.000078125, 0.00009375, 0.000125, 0.00015625, 0.0001875,
  0.00025, 0.0003125, 0.000375, 0.0005, 0.000625, 0.00075,
  0.001, 0.00125, 0.0015, 0.0025, 0.003, 0.005
]);
const hfCheckpointScript = path.join(root, "scripts/hf-checkpoint-store.py");
async function runHfCheckpointStore(action, file) {
  if (!process.env.HF_TOKEN) throw new Error("HF_TOKEN is required for private V2.1 checkpoint storage.");
  try {
    const result = await execFileAsync(process.env.PYTHON || "python3", [hfCheckpointScript, action, file], {
      cwd:root, env:process.env, encoding:"utf8", timeout:HF_CHECKPOINT_COMMAND_TIMEOUT_MS,
      killSignal:"SIGTERM", maxBuffer:8 * 1024 * 1024
    });
    return result.stdout;
  } catch (error) {
    if ((action === "download" || action === "download-previous") && (error.status === 3 || error.code === 3)) return "";
    const detail = error.killed || error.code === "ETIMEDOUT"
      ? "command exceeded " + Math.round(HF_CHECKPOINT_COMMAND_TIMEOUT_MS / 1000) + " seconds"
      : String(error.stderr || error.message || error);
    throw new Error("Hugging Face checkpoint " + action + " failed: " + detail.slice(0,500));
  }
}
const hfMetricsScript = path.join(root, "scripts/hf-metrics-store.py");
const metricsPath = checkpointPath + ".metrics.json";
const githubRunId = Number(process.env.GITHUB_RUN_ID) || null;
const githubRunUrl = githubRunId && process.env.GITHUB_SERVER_URL && process.env.GITHUB_REPOSITORY
  ? process.env.GITHUB_SERVER_URL + "/" + process.env.GITHUB_REPOSITORY + "/actions/runs/" + githubRunId : null;
const sessionNumber = Math.max(1, Number(process.env.SH_CLOUD_SESSION_NUMBER) || 1);
const sessionsTotal = Math.max(1, Number(process.env.SH_CLOUD_SESSIONS_TOTAL) || 1);
let trainingSeriesId = githubRunId || Date.now();
let latest = null, stoppedResolve, stoppedReject, activeWorker = null, stopRequestedBySignal = false, remoteCheckpointSource = "latest-private-cloud";
let lastWorkerActivityAt = Date.now();
let remoteQueue = Promise.resolve(), metricsQueue = Promise.resolve(), previousRemoteCheckpoint = null, remoteResumeCheckpoint = null, lastStatusPublishAt = 0, lastMetricsPublishAt = 0, lastMetricSampleAt = 0;
let remoteCheckpointFailure = null, metricsStoreAvailable = true;
// Keep local worker checkpoints frequent, but write to Hugging Face every 250 updates.
// Stop/error always flushes the newest local state to durable private storage.
const REMOTE_CHECKPOINT_INTERVAL_STEPS = 250;
let lastRemoteCheckpointQueuedSteps = -1;
let lastTelemetry = {};
let lastThroughputSample = null;
let metricsDocument = {
  schema:"sherlock-ai-cloud-metrics", schema_version:1, updated_at:null,
  status:{status:"idle",message:"Waiting for the first V2.1 cloud training session.",dataset_revision:index.dataset_revision,
    model_compatibility:index.model_compatibility,run_id:null,training_series_id:null,session_number:0,sessions_total:0,
    steps:0,examples:0,examples_per_second:null,loss:null,validation_loss:null,accuracy:null,best_accuracy:null,
    learning_rate:0.0005,optimizer:"adamw",backend:"cpu",runtime_profile:null,comparable_diagnostics:null,
    checkpoint_sha256:null,checkpoint_bytes:null,checkpoint_saved_at:null},
  history:[]
};
// Evaluation messages do not carry runtime timings. Preserve the latest worker
// profile so evaluation/checkpoint samples do not blank the live bottleneck panel.
let lastRuntimeProfile = null;
let lastComparableDiagnostics = null;

async function runHfMetricsStore(action, file) {
  if (!process.env.HF_TOKEN) throw new Error("HF_TOKEN is required for public V2.1 metrics publishing.");
  try {
    const result = await execFileAsync(process.env.PYTHON || "python3", [hfMetricsScript, action, file], {
      cwd:root, env:process.env, encoding:"utf8", timeout:HF_METRICS_COMMAND_TIMEOUT_MS,
      killSignal:"SIGTERM", maxBuffer:8 * 1024 * 1024
    });
    return result.stdout;
  } catch (error) {
    if (action === "download" && (error.status === 3 || error.code === 3)) return "";
    const details = String(error.stderr || error.message || error);
    if (action === "download" && /LocalEntryNotFoundError|LocalEntryNotFound/i.test(details)) {
      throw new Error("LocalEntryNotFoundError: local cache miss while downloading public metrics; refusing to treat it as a missing remote file.");
    }
    const reason = error.killed || error.code === "ETIMEDOUT"
      ? "command exceeded " + Math.round(HF_METRICS_COMMAND_TIMEOUT_MS / 1000) + " seconds"
      : details;
    throw new Error("Hugging Face metrics " + action + " failed: " + reason.slice(0,500));
  }
}
function enqueueRemote(task) {
  metricsQueue = metricsQueue.then(async () => {
    let lastError = null;
    for (let attempt = 1; attempt <= 3; attempt++) {
      try { await task(); return; }
      catch (error) {
        lastError = error;
        const message = error && error.message ? error.message : String(error);
        const transient = /HTTP (?:408|425|429|500|502|503|504)\b|fetch failed|ECONNRESET|ETIMEDOUT|EAI_AGAIN/i.test(message);
        if (!transient || attempt === 3) break;
        process.stdout.write(JSON.stringify({event:"cloud-metrics-retry",attempt,error:message.slice(0,300)}) + "\n");
        await new Promise(resolve => setTimeout(resolve, attempt * 1000));
      }
    }
    throw lastError || new Error("Cloud metrics publishing failed.");
  }).catch(error => {
    process.stderr.write(JSON.stringify({event:"cloud-metrics-warning",error:error.message || String(error)}) + "\n");
  });
  return metricsQueue;
}
async function restoreTrainingSeriesId() {
  if (!process.env.HF_TOKEN) throw new Error("HF_TOKEN is missing; refusing to train without durable private checkpoint storage.");
  const metricsDownload = metricsPath + ".hf-download";
  let hasMetrics = "";
  try {
    hasMetrics = await runHfMetricsStore("download", metricsDownload);
    if (hasMetrics) {
      const saved = JSON.parse(fs.readFileSync(metricsDownload, "utf8"));
      if (saved.schema !== "sherlock-ai-cloud-metrics" || saved.schema_version !== 1 ||
          !saved.status || !Array.isArray(saved.history) || saved.history.length > 2500)
        throw new Error("Public Hugging Face metrics document is incompatible or exceeds its retention limit.");
      if (saved.status.dataset_revision === index.dataset_revision &&
          saved.status.model_compatibility === index.model_compatibility) {
        metricsDocument = saved;
        if (saved.status.training_series_id) trainingSeriesId = Number(saved.status.training_series_id);
      } else {
        metricsStoreAvailable = false;
        process.stderr.write(JSON.stringify({event:"cloud-metrics-disabled",reason:"Saved metrics belong to a different dataset/model revision; refusing to overwrite their history."}) + "\n");
      }
    }
  } catch (error) {
    // A local cache miss is not evidence that the remote metrics repository is
    // unavailable. Preserve the existing fail-fast behavior for that case.
    if (/LocalEntryNotFoundError|LocalEntryNotFound/i.test(String(error.message || error))) throw error;
    metricsStoreAvailable = false;
    process.stderr.write(JSON.stringify({event:"cloud-metrics-restore-warning",error:String(error.message || error).slice(0,400),action:"Training will continue; public metrics publishing is disabled for this run to protect existing history."}) + "\n");
  } finally {
    fs.rmSync(metricsDownload, {force:true});
  }
  // An explicitly selected artifact is the recovery source of truth. Do not
  // let a corrupt remote latest/previous checkpoint prevent that manual restore.
  if (process.env.SH_CLOUD_RESUME) {
    remoteResumeCheckpoint = null;
    previousRemoteCheckpoint = null;
    return;
  }
  const freshModelApprovalGranted = process.env.SH_CLOUD_ALLOW_FRESH_MODEL === "1";
  const remotePath = checkpointPath + ".hf-download";
  const downloaded = await runHfCheckpointStore("download", remotePath);
  let doc = null;
  let latestError = null;
  if (downloaded) {
    try {
      doc = JSON.parse(fs.readFileSync(remotePath, "utf8"));
      restorePayload(doc);
    } catch (error) {
      latestError = error;
      doc = null;
      fs.rmSync(remotePath, {force:true});
    }
  }
  if (!doc) {
    const previousDownloaded = await runHfCheckpointStore("download-previous", remotePath);
    if (previousDownloaded) {
      try {
        doc = JSON.parse(fs.readFileSync(remotePath, "utf8"));
        restorePayload(doc);
        remoteCheckpointSource = "previous-private-cloud";
        process.stdout.write(JSON.stringify({event:"checkpoint-fallback-restored",source:remoteCheckpointSource,
          reason:latestError ? String(latestError.message || latestError).slice(0,300) : "latest checkpoint not found"}) + "\n");
      } catch (error) {
        fs.rmSync(remotePath, {force:true});
        if (!freshModelApprovalGranted) {
          throw new Error("Latest private checkpoint was unavailable or invalid, and the previous checkpoint also failed validation: " +
            String(error.message || error).slice(0,400));
        }
        process.stdout.write(JSON.stringify({event:"checkpoint-incompatible",reason:String(error.message || error).slice(0,350),
          action:"Explicit fresh-model approval permits a new model."}) + "\n");
        doc = null;
      }
    } else if (latestError) {
      if (!freshModelApprovalGranted) {
        throw new Error("Latest private checkpoint failed validation and no previous checkpoint is available: " +
          String(latestError.message || latestError).slice(0,400));
      }
      process.stdout.write(JSON.stringify({event:"checkpoint-incompatible",reason:String(latestError.message || latestError).slice(0,350),
        action:"Explicit fresh-model approval permits a new model."}) + "\n");
    }
  }
  if (!doc) {
    remoteResumeCheckpoint = null;
    previousRemoteCheckpoint = null;
    fs.rmSync(remotePath, {force:true});
    return;
  }
  remoteResumeCheckpoint = doc;
  previousRemoteCheckpoint = doc;
  fs.rmSync(remotePath, {force:true});
}
function publishMetrics(force) {
  if (!metricsStoreAvailable) return Promise.resolve();
  const now = Date.now();
  if (!force && now - lastMetricsPublishAt < 30000) return Promise.resolve();
  lastMetricsPublishAt = now;
  metricsDocument.updated_at = new Date(now).toISOString();
  const payload = JSON.stringify(metricsDocument);
  return enqueueRemote(async () => {
    writeAtomic(metricsPath, payload);
    await runHfMetricsStore("upload", metricsPath);
    process.stdout.write(JSON.stringify({event:"cloud-metrics-persisted",store:"huggingface-public",historyRows:metricsDocument.history.length}) + "\n");
  });
}
function queueCloudStatus(values) {
  const snapshot = {
    run_id:githubRunId, workflow_run_url:githubRunUrl, training_series_id:trainingSeriesId,
    session_number:sessionNumber, sessions_total:sessionsTotal,
    dataset_revision:index.dataset_revision, model_compatibility:index.model_compatibility,
    updated_at:new Date().toISOString(), ...values
  };
  metricsDocument.status = {...metricsDocument.status,...snapshot};
  return publishMetrics(snapshot.status !== "running");
}
function queueCloudReport(sample, force) {
  const now = Date.now();
  if (!force && now - lastMetricSampleAt < 30000) return Promise.resolve();
  lastMetricSampleAt = now;
  metricsDocument.history.push({
    training_series_id:trainingSeriesId,run_id:githubRunId,session_number:sessionNumber,
    dataset_revision:index.dataset_revision,...sample
  });
  if (metricsDocument.history.length  > 2500) metricsDocument.history.splice(0, metricsDocument.history.length - 2500);
  return publishMetrics(false);
}
function queueCloudCheckpoint(doc, force = false) {
  const checkpointSteps = Math.max(0, Number(doc && doc.metadata && doc.metadata.steps) || 0);
  // Always persist the first checkpoint of each workflow session. This seeds
  // latest/previous slots for fresh runs and manual-artifact recovery.
  if (!force && lastRemoteCheckpointQueuedSteps >= 0 &&
      checkpointSteps - lastRemoteCheckpointQueuedSteps < REMOTE_CHECKPOINT_INTERVAL_STEPS)
    return remoteQueue;
  // If this exact checkpoint is already queued, the caller can await that write.
  if (force && checkpointSteps <= lastRemoteCheckpointQueuedSteps) return remoteQueue;
  lastRemoteCheckpointQueuedSteps = checkpointSteps;
  const bytes = Buffer.from(JSON.stringify(doc));
  remoteQueue = remoteQueue.then(async () => {
    const currentFile = checkpointPath + ".hf-current", previousFile = checkpointPath + ".hf-previous";
    // The newest checkpoint is the durability priority. Upload it before the
    // optional rollback copy so a Hugging Face 429 on the backup slot cannot
    // prevent the current training state from reaching private storage.
    writeAtomic(currentFile, JSON.stringify(doc));
    await runHfCheckpointStore("upload", currentFile);
    fs.rmSync(currentFile, {force:true});
    if (previousRemoteCheckpoint) {
      writeAtomic(previousFile, JSON.stringify(previousRemoteCheckpoint));
      try {
        await runHfCheckpointStore("upload-previous", previousFile);
      } catch (error) {
        // A failed backup must not invalidate a successfully persisted latest
        // checkpoint. Keep the existing previous slot untouched and continue.
        process.stdout.write(JSON.stringify({event:"cloud-checkpoint-previous-warning",
          error:String(error.message || error).slice(0,500),
          latestCheckpointPersisted:true}) + "\n");
      } finally {
        fs.rmSync(previousFile, {force:true});
      }
    }
    previousRemoteCheckpoint = doc;
    const terminalStatus = metricsDocument.status.status === "completed" || metricsDocument.status.status === "failed";
    const terminalMessage = metricsDocument.status.message;
    metricsDocument.status = {...metricsDocument.status,run_id:githubRunId,workflow_run_url:githubRunUrl,
      training_series_id:trainingSeriesId,session_number:sessionNumber,sessions_total:sessionsTotal,
      status:terminalStatus ? metricsDocument.status.status : "running",
      dataset_revision:index.dataset_revision,model_compatibility:index.model_compatibility,
      checkpoint_sha256:doc.model_buffer_sha256,checkpoint_bytes:bytes.length,
      checkpoint_saved_at:doc.saved_at,updated_at:new Date().toISOString(),
      message:terminalStatus ? terminalMessage : "Latest checkpoint saved to private Hugging Face storage."};
    metricsDocument.updated_at = new Date().toISOString();
    lastMetricsPublishAt = Date.now();
    process.stdout.write(JSON.stringify({event:"cloud-checkpoint-persisted",store:"huggingface-private",steps:checkpointSteps,sha256:doc.model_buffer_sha256,bytes:bytes.length}) + "\n");
    // Public metrics are observational. Queue them separately so a telemetry
    // outage or rate limit cannot fail or delay a durable private checkpoint.
    publishMetrics(true);
  }).catch(error => {
    remoteCheckpointFailure = error;
    process.stderr.write(JSON.stringify({event:"cloud-checkpoint-persistence-failed",error:error.message || String(error)}) + "\n");
    throw error;
  });
  return remoteQueue;
}
function publishProgress(m) {
  // Capture worker timing data before report throttling. Progress messages arrive
  // much more frequently than cloud writes; the newest profile must survive even
  // when its own progress message is intentionally not persisted.
  const incomingProfile = m.runtimeProfile || m.runtime_profile || m.telemetry?.runtimeProfile;
  if (incomingProfile && typeof incomingProfile === "object") {
    lastRuntimeProfile = {
      batches:Number(incomingProfile.batches)||0,totalBatchMs:Number(incomingProfile.totalBatchMs)||0,
      selectionMs:Number(incomingProfile.selectionMs)||0,exampleComputeMs:Number(incomingProfile.exampleComputeMs)||0,
      optimizerMs:Number(incomingProfile.optimizerMs)||0,detailed:Boolean(incomingProfile.detailed),
      detailedExamples:Number(incomingProfile.detailedExamples)||0,forwardMs:Number(incomingProfile.forwardMs)||0,
      inputCopyMs:Number(incomingProfile.inputCopyMs)||0,hiddenMs:Number(incomingProfile.hiddenMs)||0,
      outputMs:Number(incomingProfile.outputMs)||0,backpropMs:Number(incomingProfile.backpropMs)||0,
      embeddingMs:Number(incomingProfile.embeddingMs)||0
    };
  }
  const now = Date.now();
  if (now - lastStatusPublishAt < 10000 && m.type !== "evaluation" && m.type !== "stopped") return;
  lastStatusPublishAt = now;
  const currentExamples = Math.max(0, Number(m.examples) || 0);
  let measuredExamplesPerSecond = Number.isFinite(m.examplesPerSecond) && m.examplesPerSecond >= 0
    ? m.examplesPerSecond : null;
  if (lastThroughputSample) {
    const elapsedSeconds = (now - lastThroughputSample.at) / 1000;
    const exampleDelta = currentExamples - lastThroughputSample.examples;
    if (measuredExamplesPerSecond === null && elapsedSeconds > 0 && exampleDelta >= 0) {
      measuredExamplesPerSecond = exampleDelta / elapsedSeconds;
    }
  }
  lastThroughputSample = {at:now, examples:currentExamples};
  if (m.comparableDiagnostics && typeof m.comparableDiagnostics === "object") {
    lastComparableDiagnostics = JSON.parse(JSON.stringify(m.comparableDiagnostics));
  }
  const row = {
    status:"running", steps:Number(m.steps)||0, examples:currentExamples,
    examples_per_second:measuredExamplesPerSecond,
    loss:Number.isFinite(m.loss)?m.loss:null,
    validation_loss:Number.isFinite(m.validationLoss)?m.validationLoss:null,
    accuracy:Number.isFinite(m.accuracy)?m.accuracy:null,
    accuracy_scope:m.accuracyScope || "conversation-only-next-token",
    best_accuracy:Number.isFinite(m.bestAccuracy)?m.bestAccuracy:null,
    learning_rate:Number.isFinite(m.learningRate)?m.learningRate:null,
    optimizer:m.optimizer||"adamw", backend:m.backend||"cpu",
    backend_reason:typeof m.backendReason==="string"?m.backendReason.slice(0,500):null,
    runtime_profile:lastRuntimeProfile,
    comparable_diagnostics:lastComparableDiagnostics,
    message:"Training is active on the GitHub-hosted CPU runner."
  };
  lastTelemetry = row;
  const sample = {steps:row.steps,examples:row.examples,examples_per_second:row.examples_per_second,loss:row.loss,validation_loss:row.validation_loss,accuracy:row.accuracy,accuracy_scope:row.accuracy_scope,best_accuracy:row.best_accuracy,learning_rate:row.learning_rate,recorded_at:new Date().toISOString()};
  queueCloudReport(sample, m.type === "stopped");
  queueCloudStatus(row);
}

function hash(bytes) { return crypto.createHash("sha256").update(bytes).digest("hex"); }
function writeAtomic(file, value) {
  fs.mkdirSync(path.dirname(file), {recursive:true});
  const tmp=file+".tmp"; fs.writeFileSync(tmp,value); fs.renameSync(tmp,file);
}
function ab(bytes) { return Uint8Array.from(bytes).buffer; }
function saveCheckpoint(m) {
  if (!(m.modelBuffer instanceof ArrayBuffer) || m.parameters !== parameterCount)
    throw new Error("Worker emitted an incompatible checkpoint.");
  const bytes=Buffer.from(new Uint8Array(m.modelBuffer)), metadata={...m};
  delete metadata.modelBuffer;
  const doc={
    schema:"sherlock-cloud-checkpoint",schema_version:1,checkpoint_version:12,
    dataset_revision:index.dataset_revision,model_compatibility:index.model_compatibility,
    dataset_index_sha256:indexHash,parameter_count:parameterCount,
    model_buffer_bytes:bytes.length,model_buffer_sha256:hash(bytes),
    metadata,model_buffer_base64:bytes.toString("base64"),saved_at:new Date().toISOString()
  };
  writeAtomic(checkpointPath,JSON.stringify(doc)); latest=doc; queueCloudCheckpoint(doc);
}
function makeWorker() {
  const messages=[]; let handler;
  let activeBackendReason = null;
  let context;
  const self={
    addEventListener(type,fn){if(type==="message")handler=fn;},
    postMessage(m){
      if(["started","progress","evaluation","stopped","error"].includes(m.type)) lastWorkerActivityAt = Date.now();
      if(m.type==="latest-checkpoint")saveCheckpoint(m);
      // The worker posts its final latest-checkpoint immediately before stopped/error.
      // Force that exact state to Hugging Face even when it falls between 250-step intervals.
      if((m.type==="stopped" || m.type==="error") && latest)
        queueCloudCheckpoint(latest, true);
      if(["stream-started","stream-block-accepted","stream-tokenizer-ready","ready","model-loaded","started","stopped","error"].includes(m.type))messages.push(m);
      if(m.type==="training-backend-status"){
        activeBackendReason=String(m.reason||m.message||"").slice(0,500)||null;
        queueCloudStatus({...lastTelemetry,status:"running",backend:m.backend||"cpu",
          backend_reason:activeBackendReason,
          message:m.fallback?"Worker changed backend: "+String(m.reason||"fallback").slice(0,240):"Worker backend confirmed: "+String(m.backend||"cpu")});
      }
      if(["started","progress","evaluation","stopped"].includes(m.type))publishProgress({...m,backendReason:activeBackendReason});
      if(m.type==="started")queueCloudStatus({...lastTelemetry,status:"running",message:"Cloud worker started training."});
      if(m.type==="stopped")queueCloudStatus({...lastTelemetry,status:"completed",message:"Training session stopped at a safe checkpoint boundary.",steps:Number(m.steps)||lastTelemetry.steps||0});
      if(m.type==="error")queueCloudStatus({...lastTelemetry,status:"failed",message:String(m.message||"Cloud worker error").slice(0,500)});
      if(["started","progress","evaluation","training-backend-status","stopped","error"].includes(m.type)){
        const safe={...m};delete safe.modelBuffer;
        process.stdout.write(JSON.stringify({time:new Date().toISOString(),...safe})+"\n");
      }
      if(m.type==="error"&&stoppedReject)stoppedReject(new Error(m.message||"Worker error"));
      if(m.type==="stopped"&&stoppedResolve)stoppedResolve(m);
    }
  };
  context=vm.createContext({
    self,
    importScripts(...urls){
      for(const url of urls){
        const file=String(url).split("?")[0];
        if(file==="task-family-classifier-v1.js")
          vm.runInContext(fs.readFileSync(path.join(root,file),"utf8"),context,{filename:file});
        // WebGPU modules are intentionally not loaded in this CPU-only process.
      }
    },
    TextDecoder,TextEncoder,Uint8Array,Uint32Array,Float32Array,
    ArrayBuffer,DataView,console,performance,crypto:crypto.webcrypto,
    setTimeout,clearTimeout,setInterval,clearInterval
  });
  vm.runInContext(workerSource,context,{filename:"neural-worker-v02149.js"});
  if(typeof self.sherlockTaskFamilyIndex!=="function")throw new Error("Production task-family classifier did not load.");
  // The context n-gram index is an inference-only optimisation and is not used by training.
  // Omitting it keeps the headless CPU trainer memory-bounded, as in the corpus parity test.
  vm.runInContext("buildCorpusContextIndex = function () {};",context);
  if(typeof handler!=="function")throw new Error("Worker message handler was not registered.");
  return {messages,handler};
}
async function send(w,data,type) {
  const before=w.messages.length; await w.handler({data});
  const fresh=w.messages.slice(before),err=fresh.find(x=>x.type==="error");
  if(err)throw new Error(err.message);
  const result=type?fresh.find(x=>x.type===type):fresh.at(-1);
  if(!result)throw new Error("No "+(type||"")+" acknowledgement for "+data.type);
  return result;
}
async function ensureHuggingFaceCorpus() {
  const splitSpecs = [
    ["train", manifest.train_shards, index.train.shards],
    ["validation", manifest.validation_shards, index.validation.shards]
  ];
  for (const [split, manifestShards, indexedShards] of splitSpecs) {
    if (!Array.isArray(manifestShards) || manifestShards.length !== indexedShards.length)
      throw new Error("Hugging Face corpus manifest/index shard count mismatch: " + split);
    for (let i = 0; i < indexedShards.length; i++) {
      const a = manifestShards[i], b = indexedShards[i];
      if (a.path !== b.path || a.bytes !== b.bytes || a.sha256 !== b.sha256 || a.examples !== b.examples)
        throw new Error("Hugging Face corpus manifest/index mismatch: " + split + " shard " + (i + 1));
    }
  }
  const manifestResponse = await fetch(hfDatasetBaseUrl + "manifest.json", {
    cache: "no-store", signal: AbortSignal.timeout(60000)
  });
  if (!manifestResponse.ok) throw new Error("Could not read pinned Hugging Face manifest: HTTP " + manifestResponse.status);
  const remoteManifest = await manifestResponse.json();
  if (JSON.stringify(remoteManifest) !== JSON.stringify(manifest))
    throw new Error("Pinned Hugging Face manifest differs from the checked-in corpus manifest.");

  const shards = [...index.train.shards, ...index.validation.shards];
  let downloaded = 0, reused = 0, totalBytes = 0;
  process.stdout.write(JSON.stringify({event:"huggingface-corpus-sync-start",revision:hfDatasetRevision,shards:shards.length}) + "\n");
  for (const shard of shards) {
    const target = path.join(dataDir, shard.path);
    let raw = null;
    try {
      const existing = fs.readFileSync(target);
      if (existing.length === shard.bytes && hash(existing) === shard.sha256) {
        raw = existing;
        reused++;
      }
    } catch (_) {}
    if (!raw) {
      let lastError = null;
      for (let attempt = 1; attempt <= 3; attempt++) {
        try {
          const response = await fetch(hfDatasetBaseUrl + encodeURIComponent(shard.path), {
            cache: "no-store", signal: AbortSignal.timeout(120000)
          });
          if (!response.ok) throw new Error("HTTP " + response.status);
          const candidate = Buffer.from(await response.arrayBuffer());
          if (candidate.length !== shard.bytes || hash(candidate) !== shard.sha256)
            throw new Error("size or SHA-256 mismatch");
          writeAtomic(target, candidate);
          raw = candidate;
          downloaded++;
          break;
        } catch (error) {
          lastError = error;
          if (attempt < 3) await new Promise(resolve => setTimeout(resolve, attempt * 1500));
        }
      }
      if (!raw) throw new Error("Could not fetch verified Hugging Face shard " + shard.path + ": " + (lastError?.message || "unknown error"));
    }
    totalBytes += raw.length;
  }
  process.stdout.write(JSON.stringify({event:"huggingface-corpus-sync-complete",revision:hfDatasetRevision,shards:shards.length,downloaded,reused,bytes:totalBytes,verified:true}) + "\n");
}
async function stream(w,split,phase) {
  if (split !== "train" && split !== "validation") throw new Error("Unknown cloud dataset split: " + split);
  if (phase !== "count" && phase !== "encode") throw new Error("Unknown cloud dataset stream phase: " + phase);
  const shards = index[split].shards;
  let id = phase === "count" ? (split === "train" ? 100 : 10000) : (split === "train" ? 20000 : 30000);
  let blocks = 0, bytesRead = 0, records = 0, maxBlockBytes = 0;
  const maxIndexedBlockBytes = Number(index.range_block_max_bytes) || 65536;

  for (let si = 0; si < shards.length; si++) {
    const shard = shards[si];
    const target = path.join(dataDir, shard.path);
    const handle = await fs.promises.open(target, "r");
    try {
      const stat = await handle.stat();
      if (!stat.isFile() || stat.size !== shard.bytes)
        throw new Error("Shard size changed before streaming: " + shard.path);
      let nextOffset = 0, shardRecords = 0;

      for (let bi = 0; bi < shard.ranges.length; bi++) {
        const range = shard.ranges[bi];
        if (!Number.isSafeInteger(range.start) || !Number.isSafeInteger(range.end) ||
            range.start !== nextOffset || range.end <= range.start || range.end > shard.bytes ||
            range.end - range.start > maxIndexedBlockBytes ||
            !Number.isSafeInteger(range.record_count) || range.record_count < 1 ||
            !/^[a-f0-9]{64}$/i.test(range.sha256 || "")) {
          throw new Error("Invalid or non-contiguous indexed range in " + shard.path + " block " + (bi + 1));
        }

        const length = range.end - range.start;
        const buffer = Buffer.allocUnsafe(length);
        let filled = 0;
        while (filled < length) {
          const read = await handle.read(buffer, filled, length - filled, range.start + filled);
          if (!read.bytesRead) throw new Error("Unexpected end of shard while reading " + shard.path + " block " + (bi + 1));
          filled += read.bytesRead;
        }
        if (hash(buffer) !== range.sha256.toLowerCase())
          throw new Error("Range SHA-256 integrity failure: " + shard.path + " block " + (bi + 1));

        const result = await send(w, {
          type: phase === "count" ? "stream-count-chunk" : "stream-encode-chunk",
          id: id++, split, buffer: ab(buffer),
          finalBlock: si === shards.length - 1 && bi === shard.ranges.length - 1,
          lastBlockOfShard: bi === shard.ranges.length - 1
        }, "stream-block-accepted");
        if (Number(result.records) !== range.record_count)
          throw new Error("Worker record count mismatch: " + shard.path + " block " + (bi + 1));

        nextOffset = range.end;
        shardRecords += range.record_count;
        records += range.record_count;
        bytesRead += length;
        blocks++;
        maxBlockBytes = Math.max(maxBlockBytes, length);
      }

      if (nextOffset !== shard.bytes || shardRecords !== shard.examples)
        throw new Error("Indexed ranges do not cover the complete shard: " + shard.path);
    } finally {
      await handle.close();
    }
  }

  if (records !== index[split].examples)
    throw new Error("Streamed " + split + " record total does not match the corpus index.");
  process.stdout.write(JSON.stringify({
    event: "dataset-stream-complete", split, phase, blocks, bytes: bytesRead,
    records, maxBlockBytes, memoryBounded: true, verified: true
  }) + "\n");
  return {split, phase, blocks, bytesRead, records, maxBlockBytes};
}
function restorePayload(doc) {
  if(doc.schema!=="sherlock-cloud-checkpoint"||doc.schema_version!==1||
    doc.checkpoint_version!==12||doc.dataset_revision!==index.dataset_revision||
    doc.model_compatibility!==index.model_compatibility||doc.dataset_index_sha256!==indexHash||
    doc.parameter_count!==parameterCount)throw new Error("Checkpoint metadata is incompatible with this model or dataset.");
  const bytes=Buffer.from(doc.model_buffer_base64||"","base64");
  if(bytes.length!==parameterCount*3*4||bytes.length!==doc.model_buffer_bytes||
    hash(bytes)!==doc.model_buffer_sha256)throw new Error("Checkpoint length or checksum validation failed.");
  const m=doc.metadata;
  if (!m || m.optimizer !== "adamw")
    throw new Error("Checkpoint optimizer is incompatible; expected AdamW.");
  if (m.batchSize !== undefined && Number(m.batchSize) !== 32)
    throw new Error("Checkpoint batch size does not match the preserved 32-token configuration.");
  if (m.weightDecay !== undefined && Number(m.weightDecay) !== 0.0001)
    throw new Error("Checkpoint weight decay does not match the preserved 0.0001 configuration.");
  if (!Number.isFinite(Number(m.learningRate)) || !supportedLearningRates.has(Number(m.learningRate)))
    throw new Error("Checkpoint learning rate is unsupported by the worker; refusing a silent reset.");
  const sameValidationObjective = m.checkpointObjective === "conversation-only-v1";
  return {type:"load-model",checkpointVersion:12,parameterCount,modelBuffer:ab(bytes),
    optimizer:m.optimizer,batchSize:Number(m.batchSize||32),weightDecay:Number(m.weightDecay??0.0001),
    learningRate:m.learningRate,accuracy:sameValidationObjective ? m.accuracy : undefined,
    bestAccuracy:sameValidationObjective ? m.bestAccuracy : undefined,
    validationLoss:sameValidationObjective ? m.validationLoss : undefined,
    bestValidationLoss:sameValidationObjective ? m.bestValidationLoss : undefined,
    perplexity:sameValidationObjective ? m.perplexity : undefined,
    evaluations:sameValidationObjective ? m.evaluations : 0,
    validationSamples:sameValidationObjective ? m.validationSamples : 0,steps:m.steps,examples:m.examples,
    totalExamples:m.totalExamples,loss:m.loss,
    bestMacroValidationLoss:m.checkpointObjective === "conversation-only-v1" ? m.bestMacroValidationLoss : null,
    bestCheckpointSteps:m.bestCheckpointSteps,validationChecksWithoutImprovement:m.validationChecksWithoutImprovement,
    adaptiveLearningRateReductions:m.adaptiveLearningRateReductions,optimizerStep:m.optimizerStep,randomState:m.randomState};
}
async function main(){
  await ensureHuggingFaceCorpus();
  if (process.env.SH_CLOUD_DATASET_SYNC_ONLY === "1") {
    process.stdout.write(JSON.stringify({event:"dataset-sync-check-passed",revision:hfDatasetRevision}) + "\n");
    return;
  }
  if(index.dataset_revision!=="sherlock-public-conversation-v2.1-2026-12"||
    index.model_compatibility!=="sherlock-conversation-corpus-v2.1-model-2026-12")
    throw new Error("Unexpected active corpus/model compatibility.");
  await restoreTrainingSeriesId();
  process.stdout.write(JSON.stringify({event:"runner-start",backend:"cpu",train:index.train.examples,validation:index.validation.examples,resume:!!resumePath,minutes,maxSteps,detailedProfiling})+"\n");
  const w=makeWorker(),done=new Promise((resolve,reject)=>{stoppedResolve=resolve;stoppedReject=reject;});
  done.catch(() => {});
  activeWorker=w;
  await send(w,{type:"stream-init-start",id:1},"stream-started");
  await stream(w,"train","count");await stream(w,"validation","count");
  const counted=await send(w,{type:"stream-count-finish",id:2},"stream-tokenizer-ready");
  await stream(w,"train","encode");await stream(w,"validation","encode");
  const ready=await send(w,{type:"stream-encode-finish",id:3,initializeModel:true},"ready");
  if(ready.parameters!==parameterCount||ready.trainTokens!==counted.trainTokens||ready.validationTokens!==counted.validationTokens)
    throw new Error("Streamed dataset initialization mismatch.");
  process.stdout.write(JSON.stringify({event:"dataset-ready",parameters:ready.parameters,vocabulary:ready.vocabularySize,trainTokens:ready.trainTokens,validationTokens:ready.validationTokens})+"\n");
  let resumeLearningRate=0.0005;
  const resumeDocument = resumePath
    ? JSON.parse(fs.readFileSync(path.resolve(resumePath),"utf8"))
    : remoteResumeCheckpoint;
  if (resumeDocument && (resumeDocument.metadata?.checkpointObjective !== "conversation-only-v1" ||
      metricsDocument.status?.accuracy_scope !== "conversation-only-next-token")) {
    const previousTrainingSeriesId = trainingSeriesId;
    trainingSeriesId = githubRunId || Date.now();
    process.stdout.write(JSON.stringify({event:"training-series-reset",reason:"validation-objective-changed",
      previousTrainingSeriesId,trainingSeriesId}) + String.fromCharCode(10));
  }
  const freshModelApprovalGranted = process.env.SH_CLOUD_ALLOW_FRESH_MODEL === "1";
  if (!resumeDocument && !freshModelApprovalGranted) {
    throw new Error("No compatible saved checkpoint was found. Refusing to start a fresh model without explicit allow_fresh_model approval.");
  }
  if(resumeDocument){
    const loaded=await send(w,restorePayload(resumeDocument),"model-loaded");
    resumeLearningRate=loaded.learningRate;
    if(resumePath)queueCloudCheckpoint(resumeDocument);
    await remoteQueue;
    process.stdout.write(JSON.stringify({event:"checkpoint-restored",source:resumePath?"manual-artifact":remoteCheckpointSource,steps:loaded.steps,learningRate:resumeLearningRate,cloudCheckpointPersisted:true,checkpointStore:"huggingface-private"})+"\n");
  } else {
    process.stdout.write(JSON.stringify({event:"checkpoint-not-found",freshModelApprovalGranted:true,message:"No compatible saved checkpoint was found; explicit approval permits a fresh model."})+"\n");
  }
  const requestSafeStop=(reason)=>{if(stopRequestedBySignal)return;stopRequestedBySignal=true;process.stdout.write(JSON.stringify({event:"safe-stop-requested",reason})+"\n");w.handler({data:{type:"stop"}}).catch(stoppedReject);};
  process.once("SIGINT",()=>requestSafeStop("SIGINT"));
  process.once("SIGTERM",()=>requestSafeStop("SIGTERM"));
  const stopTimer=setTimeout(()=>{process.stdout.write(JSON.stringify({event:"time-budget-reached"})+"\n");requestSafeStop("time-budget");},minutes*60000);
  const stallTimer=setInterval(()=>{
    if(stopRequestedBySignal || !activeWorker) return;
    const idleMs=Date.now()-lastWorkerActivityAt;
    if(idleMs>=WORKER_STALL_TIMEOUT_MS){
      process.stdout.write(JSON.stringify({event:"worker-stall-detected",idle_ms:idleMs,threshold_ms:WORKER_STALL_TIMEOUT_MS})+"\n");
      requestSafeStop("worker-stall");
    }
  },WORKER_STALL_CHECK_INTERVAL_MS);
  let result;
  try {
    await send(w,{type:"start",backend:"cpu",optimizer:"adamw",learningRate:resumeLearningRate,maxSteps,detailedProfiling},"started");
    result = await done;
  } finally {
    clearTimeout(stopTimer);
    clearInterval(stallTimer);
    activeWorker = null;
  }
  if(!latest)throw new Error("Training stopped without a durable latest checkpoint.");
  await remoteQueue;
  await metricsQueue;
  if (remoteCheckpointFailure) throw new Error("Private cloud checkpoint persistence failed: " +
    String(remoteCheckpointFailure.message || remoteCheckpointFailure).slice(0,500));
  process.stdout.write(JSON.stringify({event:"training-complete",steps:result.steps,stopReason:result.stopReason,checkpointSha256:latest.model_buffer_sha256})+"\n");
}
main().catch(e=>{process.stderr.write(JSON.stringify({event:"training-failed",error:e.stack||String(e)})+"\n");process.exitCode=1;});
