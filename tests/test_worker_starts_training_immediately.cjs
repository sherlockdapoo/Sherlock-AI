const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const source = fs.readFileSync(path.join(__dirname, "..", "neural-worker-v02149.js"), "utf8");

function createWorker() {
  const messages = [];
  const timers = [];
  let handler = null;
  let clock = 0;
  const self = {
    addEventListener(type, callback) {
      if (type === "message") handler = callback;
    },
    postMessage(message) { messages.push(message); },
    sherlockTaskFamilyIndex() { return 6; }
  };
  const context = vm.createContext({
    self,
    importScripts() {},
    TextDecoder,
    TextEncoder,
    console,
    performance: {now: () => ++clock},
    setTimeout(callback) {
      timers.push(callback);
      return timers.length;
    },
    clearTimeout() {}
  });
  vm.runInContext(source, context, {filename: "neural-worker-v02149.js"});
  assert.equal(typeof handler, "function");
  return {messages, timers, handler, context};
}

function bytes(text) {
  return new TextEncoder().encode(text).buffer;
}

async function send(worker, data) {
  await worker.handler({data});
  return worker.messages[worker.messages.length - 1];
}

const records = [
  [
    "user: Could you explain how computer memory works and give me a clear example?",
    "sherlock: Computer memory stores information that a device needs to use. RAM holds information temporarily while programs are running. For example, when you open a browser, the device keeps the active page and its working data in RAM so the processor can access it quickly."
  ].join("\n"),
  [
    "user: What is the difference between a file and a folder?",
    "sherlock: A file stores information such as text, an image, or a program. A folder organises files and other folders. Think of a folder as a container that helps you find related files."
  ].join("\n"),
  [
    "user: Why is it useful to keep software updated?",
    "sherlock: Software updates can repair defects, improve security, and add features. Installing trusted updates helps devices work reliably and protects information."
  ].join("\n")
];
const corpus = records.join("\n\n") + "\n\n";

test("worker performs a training batch before running startup diagnostics", async () => {
  const worker = createWorker();
  const ready = await send(worker, {
    type: "init",
    trainBuffer: bytes(corpus),
    validationBuffer: bytes(corpus)
  });
  assert.equal(ready.type, "ready");
  assert.ok(ready.trainingTargetTokens > 0);

  await send(worker, {
    type: "start",
    optimizer: "adamw",
    learningRate: 0.0005,
    maxSteps: 1
  });
  assert.ok(
    worker.messages.some(message => message.type === "started"),
    "worker should acknowledge start even when validation-progress follows synchronously"
  );
  assert.ok(worker.timers.length > 0, "start should schedule the first training batch");

  // Finish the lightweight initial token validation. The worker should then
  // schedule training directly instead of running the expensive seven-family
  // comparable diagnostic before the first optimizer update.
  let guard = 0;
  while (!worker.messages.some(message => message.type === "evaluation")) {
    assert.ok(worker.timers.length > 0, "initial validation should keep yielding worker tasks");
    worker.timers.shift()();
    await Promise.resolve();
    await Promise.resolve();
    guard++;
    assert.ok(guard < 100, "initial validation should complete in bounded worker slices");
  }
  await Promise.resolve();
  await Promise.resolve();

  assert.ok(worker.timers.length > 0, "training should be scheduled after initial validation");
  worker.timers.shift()();

  assert.ok(
    worker.messages.some(message => message.type === "stopped" && message.steps === 1),
    "the first task after initial validation should perform one training update, not a comparable-diagnostic family"
  );
});


test("worker stops exactly at maxSteps when the limit lands on a validation boundary", async () => {
  const worker = createWorker();
  const ready = await send(worker, {
    type: "init",
    trainBuffer: bytes(corpus),
    validationBuffer: bytes(corpus)
  });
  assert.equal(ready.type, "ready");

  await send(worker, {
    type: "start",
    optimizer: "adamw",
    learningRate: 0.0005,
    maxSteps: 50
  });

  let guard = 0;
  while (!worker.messages.some(message => message.type === "stopped")) {
    assert.ok(worker.timers.length > 0, "worker should keep scheduling tasks until the limit is reached");
    worker.timers.shift()();
    for (let turn = 0; turn < 8; turn++) await Promise.resolve();
    guard++;
    assert.ok(guard < 500, "training should stop in a bounded number of worker tasks");
  }

  const stopped = worker.messages.find(message => message.type === "stopped");
  assert.equal(stopped.stopReason, "limit");
  assert.equal(stopped.steps, 50, "training must not perform an extra update after a validation boundary");
});


test("question classifier recognises unpunctuated questions and imperative explanations", () => {
  const worker = createWorker();
  for (const prompt of ["Explain RAM", "Define photosynthesis", "What is RAM"]) {
    const result = vm.runInContext("detectQuestionType(" + JSON.stringify(prompt) + ")", worker.context);
    assert.equal(result.key, "factual", prompt + " should be routed as a general question");
  }
  const arithmetic = vm.runInContext('detectQuestionType("What is 2 plus 2")', worker.context);
  assert.equal(arithmetic.key, "math", "arithmetic phrased as a what-is question should remain on the maths route");
});


test("worker restores the persisted family-macro best metric and checkpoint step", async () => {
  const worker = createWorker();
  const ready = await send(worker, {
    type: "init",
    trainBuffer: bytes(corpus),
    validationBuffer: bytes(corpus)
  });
  assert.equal(ready.type, "ready");

  const parameterCount = 167008;
  const modelBuffer = new ArrayBuffer(parameterCount * 3 * Float32Array.BYTES_PER_ELEMENT);
  const loaded = await send(worker, {
    type: "load-model",
    optimizer: "adamw",
    checkpointVersion: 12,
    parameterCount,
    modelBuffer,
    steps: 700,
    bestMacroValidationLoss: 0.42,
    bestCheckpointSteps: 500,
    validationChecksWithoutImprovement: 2,
    adaptiveLearningRateReductions: 1
  });
  assert.equal(loaded.type, "model-loaded");
  assert.equal(vm.runInContext("bestMacroValidationLoss", worker.context), 0.42,
    "resume must retain the best macro validation loss instead of resetting it to Infinity");
  assert.equal(vm.runInContext("bestSteps", worker.context), 500,
    "resume must retain the step associated with the best family checkpoint");
  assert.equal(vm.runInContext("bestCheckpointStepsSent", worker.context), 500,
    "resume must not resend an unchanged best checkpoint");
  assert.equal(vm.runInContext("validationChecksWithoutImprovement", worker.context), 2,
    "resume must preserve adaptive learning-rate plateau patience");
  assert.equal(vm.runInContext("adaptiveLearningRateReductions", worker.context), 1,
    "resume must preserve the number of adaptive learning-rate reductions");

  await send(worker, {
    type: "load-model",
    optimizer: "adamw",
    checkpointVersion: 12,
    parameterCount,
    modelBuffer: new ArrayBuffer(parameterCount * 3 * Float32Array.BYTES_PER_ELEMENT),
    steps: 700,
    bestMacroValidationLoss: null,
    bestCheckpointSteps: 0
  });
  assert.equal(vm.runInContext("bestMacroValidationLoss", worker.context), Infinity,
    "a missing persisted metric must remain unknown, not be coerced from null to zero");
});


test("worker preserves a legacy best checkpoint when its macro score is not yet available", async () => {
  const worker = createWorker();
  const ready = await send(worker, {
    type: "init",
    trainBuffer: bytes(corpus),
    validationBuffer: bytes(corpus)
  });
  assert.equal(ready.type, "ready");

  const parameterCount = 167008;
  await send(worker, {
    type: "load-model",
    optimizer: "adamw",
    checkpointVersion: 12,
    parameterCount,
    modelBuffer: new ArrayBuffer(parameterCount * 3 * Float32Array.BYTES_PER_ELEMENT),
    steps: 500,
    bestMacroValidationLoss: null,
    bestCheckpointSteps: 200,
    hasSavedBestCheckpoint: true
  });

  const previousBestWrites = worker.messages.filter(message => message.type === "checkpoint").length;
  vm.runInContext("running = true", worker.context);
  const evaluation = vm.runInContext("evaluateComparableAsync()", worker.context);
  let settled = false;
  evaluation.then(() => { settled = true; }, () => { settled = true; });
  let guard = 0;
  while (!settled) {
    if (worker.timers.length) worker.timers.shift()();
    await Promise.resolve();
    await Promise.resolve();
    guard++;
    assert.ok(guard < 100, "comparable evaluation should finish in bounded worker slices");
  }
  await evaluation;

  assert.equal(worker.messages.filter(message => message.type === "checkpoint").length, previousBestWrites,
    "the first score after restoring an older checkpoint must establish a baseline without replacing the saved best");
  assert.ok(Number.isFinite(vm.runInContext("bestMacroValidationLoss", worker.context)),
    "the first comparable evaluation should establish a usable macro baseline");
  assert.equal(vm.runInContext("bestSteps", worker.context), 500);
});


test("legacy checkpoint learning rate does not overwrite the selected UI default", () => {
  const html = fs.readFileSync(path.join(__dirname, "..", "index.html"), "utf8");
  const loadStart = html.indexOf("type: 'load-model'");
  assert.notEqual(loadStart, -1, "the UI must have a model restore message");
  const loadEnd = html.indexOf("}, [buffer]);", loadStart);
  assert.notEqual(loadEnd, -1, "the model restore message must be complete");
  const restoreMessage = html.slice(loadStart, loadEnd);
  assert.match(
    restoreMessage,
    /learningRate:\s*selectedNeuralLearningRate\(\)/,
    "restoring weights must use the current UI selection, not record.learningRate"
  );
  const handlerStart = html.indexOf("data.type === 'model-loaded'");
  const handlerEnd = html.indexOf("data.type === 'validation-progress'", handlerStart);
  assert.ok(handlerStart >= 0 && handlerEnd > handlerStart, "model-loaded handler must exist");
  const handler = html.slice(handlerStart, handlerEnd);
  assert.doesNotMatch(
    handler,
    /neuralLearningRate'\)\.value\s*=\s*String\(Number\(data\.learningRate\)\)/,
    "the restored checkpoint must not overwrite the selected learning rate"
  );
});

test("a recoverable comparable-diagnostic failure does not stop training", async () => {
  const worker = createWorker();
  vm.runInContext(`
    running = true; steps = 499; activeBatchSize = 1;
    trainTargetPositions = new Uint32Array([1]);
    sampleBalancedTrainingPosition = () => 1;
    trainExample = () => 0.25; applyOptimizer = () => {};
    evaluateAsync = () => Promise.resolve(null);
    evaluateComparableAsync = () => Promise.reject(new Error("temporary diagnostic failure"));
    runBatch();
  `, worker.context);
  for (let turn = 0; turn < 8; turn++) await Promise.resolve();
  assert.equal(vm.runInContext("running", worker.context), true,
    "a diagnostic-only failure must not silently stop optimizer updates");
  assert.ok(worker.messages.some(message =>
    message.type === "training-warning" && message.stage === "comparable-evaluation" && message.recoverable === true
  ), "the worker must report a structured recoverable diagnostic warning");
  assert.ok(worker.timers.length > 0, "the worker must schedule the next training slice");
});

test("a recoverable validation failure does not silently stop training", async () => {
  const worker = createWorker();
  vm.runInContext(`
    running = true; steps = 49; activeBatchSize = 1;
    trainTargetPositions = new Uint32Array([1]);
    sampleBalancedTrainingPosition = () => 1;
    trainExample = () => 0.25; applyOptimizer = () => {};
    evaluateAsync = () => Promise.reject(new Error("temporary validation failure"));
    runBatch();
  `, worker.context);
  for (let turn = 0; turn < 8; turn++) await Promise.resolve();
  assert.equal(vm.runInContext("running", worker.context), true,
    "a recoverable validation failure must not silently stop optimizer updates");
  assert.ok(worker.messages.some(message =>
    message.type === "training-warning" && message.stage === "validation" && message.recoverable === true
  ), "the worker must report a structured recoverable validation warning");
  assert.ok(worker.timers.length > 0, "the worker must schedule the next training slice");
});


test("latest checkpoint round-trips adaptive learning-rate state", async () => {
  const worker = createWorker();
  const ready = await send(worker, {
    type: "init",
    trainBuffer: bytes(corpus),
    validationBuffer: bytes(corpus)
  });
  assert.equal(ready.type, "ready");
  const parameterCount = 167008;
  await send(worker, {
    type: "load-model",
    optimizer: "adamw",
    checkpointVersion: 12,
    parameterCount,
    modelBuffer: new ArrayBuffer(parameterCount * 3 * Float32Array.BYTES_PER_ELEMENT),
    steps: 700,
    validationChecksWithoutImprovement: 2,
    adaptiveLearningRateReductions: 1
  });
  vm.runInContext("postLatestCheckpoint()", worker.context);
  const checkpoint = worker.messages.filter(message => message.type === "latest-checkpoint").at(-1);
  assert.equal(checkpoint.validationChecksWithoutImprovement, 2,
    "latest checkpoint must save adaptive plateau patience");
  assert.equal(checkpoint.adaptiveLearningRateReductions, 1,
    "latest checkpoint must save the adaptive reduction count");
});

test("UI checkpoint storage and restore carry adaptive learning-rate state", () => {
  const html = fs.readFileSync(path.join(__dirname, "..", "index.html"), "utf8");
  const saveStart = html.indexOf("async function saveNeuralCheckpoint(");
  const saveEnd = html.indexOf("async function ", saveStart + 20);
  const saveFunction = html.slice(saveStart, saveEnd);
  assert.ok(saveFunction.includes("validationChecksWithoutImprovement:"),
    "IndexedDB latest checkpoint must persist plateau patience");
  assert.ok(saveFunction.includes("adaptiveLearningRateReductions:"),
    "IndexedDB latest checkpoint must persist adaptive reductions");

  const restoreStart = html.indexOf("type: 'load-model'");
  const restoreEnd = html.indexOf("}, [buffer]);", restoreStart);
  const restoreMessage = html.slice(restoreStart, restoreEnd);
  assert.ok(restoreMessage.includes("validationChecksWithoutImprovement:"),
    "model restore must pass plateau patience to the worker");
  assert.ok(restoreMessage.includes("adaptiveLearningRateReductions:"),
    "model restore must pass adaptive reductions to the worker");
});
