const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const source = fs.readFileSync(path.join(__dirname, "..", "neural-worker-v02149.js"), "utf8");
const records = [
  "user: Could you explain how computer memory works?\nsherlock: RAM stores information temporarily while programs are running.",
  "user: What is a folder used for?\nsherlock: A folder organises files so related information is easier to find.",
  "user: Why should software be updated?\nsherlock: Updates can fix defects, improve security and add useful features."
];
const corpus = new TextEncoder().encode(records.join("\n\n") + "\n\n").buffer;

function createWorker() {
  const messages = [];
  const timers = [];
  let handler;
  let clock = 0;
  const self = {
    addEventListener(type, callback) { if (type === "message") handler = callback; },
    postMessage(message) { messages.push(message); },
    sherlockTaskFamilyIndex() { return 6; }
  };
  const context = vm.createContext({
    self, importScripts() {}, TextDecoder, TextEncoder, console,
    performance: {now: () => ++clock},
    setTimeout(callback) { timers.push(callback); return timers.length; },
    clearTimeout() {}
  });
  vm.runInContext(source, context, {filename: "neural-worker-v02149.js"});
  assert.equal(typeof handler, "function");
  return {messages, timers, handler};
}

async function send(worker, data) {
  const before = worker.messages.length;
  await worker.handler({data});
  assert.ok(worker.messages.length > before, "worker must acknowledge " + data.type);
  const result = worker.messages.slice(before).findLast(message =>
    ["ready", "model-loaded", "started", "stopped", "error"].includes(message.type)
  ) || worker.messages[worker.messages.length - 1];
  assert.notEqual(result.type, "error", result.message || "worker error");
  return result;
}

async function trainUntilStopped(worker, maxSteps) {
  await send(worker, {type: "start", backend: "cpu", optimizer: "adamw", learningRate: 0.0005, maxSteps});
  let guard = 0;
  while (!worker.messages.some(message => message.type === "stopped")) {
    assert.ok(worker.timers.length, "worker should yield until it reaches the requested update limit");
    worker.timers.shift()();
    for (let i = 0; i < 12; i++) await Promise.resolve();
    assert.ok(++guard < 2000, "training should finish within bounded worker slices");
  }
  return worker.messages.findLast(message => message.type === "stopped");
}

async function initialise(worker) {
  const ready = await send(worker, {type: "init", trainBuffer: corpus.slice(0), validationBuffer: corpus.slice(0)});
  assert.equal(ready.type, "ready");
}

function checkpointMessage(worker) {
  const message = worker.messages.findLast(item => item.type === "latest-checkpoint");
  assert.ok(message, "stopping must emit the latest checkpoint");
  assert.equal(message.parameters, 167008);
  assert.equal(message.modelBuffer.byteLength, 167008 * 3 * Float32Array.BYTES_PER_ELEMENT);
  return message;
}

function restorePayload(checkpoint) {
  return {
    type: "load-model",
    checkpointVersion: 12,
    parameterCount: checkpoint.parameters,
    modelBuffer: checkpoint.modelBuffer.slice(0),
    optimizer: checkpoint.optimizer,
    learningRate: checkpoint.learningRate,
    accuracy: checkpoint.accuracy,
    bestAccuracy: checkpoint.bestAccuracy,
    validationLoss: checkpoint.validationLoss,
    bestValidationLoss: checkpoint.bestValidationLoss,
    perplexity: checkpoint.perplexity,
    evaluations: checkpoint.evaluations,
    validationSamples: checkpoint.validationSamples,
    steps: checkpoint.steps,
    examples: checkpoint.examples,
    totalExamples: checkpoint.totalExamples,
    loss: checkpoint.loss,
    bestMacroValidationLoss: checkpoint.bestMacroValidationLoss,
    bestCheckpointSteps: checkpoint.bestCheckpointSteps,
    validationChecksWithoutImprovement: checkpoint.validationChecksWithoutImprovement,
    adaptiveLearningRateReductions: checkpoint.adaptiveLearningRateReductions,
    optimizerStep: checkpoint.optimizerStep,
    randomState: checkpoint.randomState
  };
}

test("latest checkpoint round-trips weights, AdamW moments and optimizer progress", {timeout: 180000}, async () => {
  const uninterrupted = createWorker();
  await initialise(uninterrupted);
  await trainUntilStopped(uninterrupted, 2);
  const expected = checkpointMessage(uninterrupted);

  const firstSession = createWorker();
  await initialise(firstSession);
  await trainUntilStopped(firstSession, 1);
  const saved = checkpointMessage(firstSession);

  const resumed = createWorker();
  await initialise(resumed);
  const loaded = await send(resumed, restorePayload(saved));
  assert.equal(loaded.type, "model-loaded");
  assert.equal(loaded.steps, saved.steps);
  assert.equal(loaded.learningRate, 0.0005);
  assert.equal(loaded.optimizer, "adamw");
  await trainUntilStopped(resumed, 1);
  const actual = checkpointMessage(resumed);

  assert.equal(actual.steps, expected.steps, "resumed training must continue the global update count");
  assert.equal(actual.optimizerStep, expected.optimizerStep, "AdamW bias-correction step must continue");
  assert.equal(actual.randomState, expected.randomState, "random state must continue");
  assert.equal(actual.optimizer, expected.optimizer);
  assert.equal(actual.learningRate, expected.learningRate);
  assert.deepEqual(
    Array.from(new Float32Array(actual.modelBuffer)),
    Array.from(new Float32Array(expected.modelBuffer)),
    "weights and both AdamW moment arrays must match uninterrupted training"
  );
});

test("checkpoint loader rejects a corrupted model buffer without accepting partial state", async () => {
  const worker = createWorker();
  await initialise(worker);
  const invalid = await worker.handler({data: {
    type: "load-model", checkpointVersion: 12, parameterCount: 167008,
    modelBuffer: new ArrayBuffer(16), optimizer: "adamw", learningRate: 0.0005
  }});
  const error = worker.messages.findLast(message => message.type === "error");
  assert.ok(error, "invalid checkpoint must be rejected");
  assert.match(error.message, /does not match this model version/);
});
