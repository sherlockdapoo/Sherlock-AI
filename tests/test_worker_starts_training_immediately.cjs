const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const source = fs.readFileSync(path.join(__dirname, "..", "neural-worker-v02149.js"), "utf8");

test("CPU worker uses the tuned slice size while retaining exact per-batch step-limit checks", () => {
  assert.match(source, /const BATCHES_PER_SLICE = 16;/);
  assert.match(source, /if \(activeMaxSteps > 0 && steps - runStartSteps >= activeMaxSteps\)/);
});

test("forward pass reuses cached embedding views and refreshes them after checkpoint restore", () => {
  const worker = createWorker();
  const result = JSON.parse(vm.runInContext(`JSON.stringify((() => {
    vocabularySize = VOCAB;
    parameters.fill(0);
    for (let j = 0; j < EMBED; j++) parameters[EMBED_OFFSET + 7 * EMBED + j] = 700 + j;
    contextCodes.fill(7);
    const firstView = embeddingRowViews[7];
    forwardContext(false);
    const firstValues = Array.from(inputVector.slice(0, EMBED));
    forwardContext(false);
    const reusedView = firstView === embeddingRowViews[7];
    parameters = new Float32Array(PARAMS);
    for (let j = 0; j < EMBED; j++) parameters[EMBED_OFFSET + 7 * EMBED + j] = 7000 + j;
    refreshEmbeddingRowViews();
    const refreshedView = firstView !== embeddingRowViews[7];
    forwardContext(false);
    return {firstValues, restoredValues: Array.from(inputVector.slice(0, EMBED)), reusedView, refreshedView};
  })())`, worker.context));
  assert.deepEqual(result.firstValues, Array.from({length: 12}, (_, j) => 700 + j));
  assert.deepEqual(result.restoredValues, Array.from({length: 12}, (_, j) => 7000 + j));
  assert.equal(result.reusedView, true, "normal forward passes must reuse the same embedding row view");
  assert.equal(result.refreshedView, true, "restoring parameters must rebuild views against the restored array");
});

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

test("worker rejects an unsupported checkpoint learning rate instead of silently resetting it",async()=>{
 const worker=createWorker();
 const ready=await send(worker,{type:"init",trainBuffer:bytes(corpus),validationBuffer:bytes(corpus)});
 assert.equal(ready.type,"ready");
 const result=await send(worker,{
  type:"load-model",optimizer:"adamw",learningRate:0.0001,checkpointVersion:12,
  parameterCount:167008,modelBuffer:new ArrayBuffer(167008*3*Float32Array.BYTES_PER_ELEMENT)
 });
 assert.equal(result.type,"error");
 assert.match(result.message,/Saved checkpoint learning rate is unsupported/);
 assert.equal(vm.runInContext("activeLearningRate",worker.context),0.0005);
});

test("worker rejects an unsupported requested learning rate before starting training",async()=>{
 const worker=createWorker();
 const ready=await send(worker,{type:"init",trainBuffer:bytes(corpus),validationBuffer:bytes(corpus)});
 assert.equal(ready.type,"ready");
 const result=await send(worker,{type:"start",optimizer:"adamw",learningRate:0.0001,maxSteps:1});
 assert.equal(result.type,"error");
 assert.match(result.message,/Requested learning rate is unsupported/);
 assert.equal(worker.messages.some(message=>message.type==="started"),false);
});

test("worker rejects checkpoints with a different batch size or weight decay",async()=>{
 const worker=createWorker();
 const ready=await send(worker,{type:"init",trainBuffer:bytes(corpus),validationBuffer:bytes(corpus)});
 assert.equal(ready.type,"ready");
 const base={type:"load-model",optimizer:"adamw",learningRate:0.0005,checkpointVersion:12,
  parameterCount:167008,modelBuffer:new ArrayBuffer(167008*3*Float32Array.BYTES_PER_ELEMENT)};
 const batchResult=await send(worker,{...base,batchSize:64});
 assert.equal(batchResult.type,"error");
 assert.match(batchResult.message,/batch size does not match/);
 const decayResult=await send(worker,{...base,batchSize:32,weightDecay:0.001});
 assert.equal(decayResult.type,"error");
 assert.match(decayResult.message,/weight decay does not match/);
});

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
    running = true; steps = 2499; activeBatchSize = 1;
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
  assert.equal(checkpoint.validationChecksWithoutImprovement, 2);
  assert.equal(checkpoint.adaptiveLearningRateReductions, 1);
});


test("fatal batch errors checkpoint the latest state before reporting a stop", async () => {
  const worker = createWorker();
  const ready = await send(worker, {
    type: "init",
    trainBuffer: bytes(corpus),
    validationBuffer: bytes(corpus)
  });
  assert.equal(ready.type, "ready");
  vm.runInContext(`
    running = true;
    activeBatchSize = 1;
    trainTargetPositions = new Uint32Array([1]);
    sampleBalancedTrainingPosition = () => 1;
    trainExample = () => { throw new Error("synthetic batch failure"); };
    runBatch();
  `, worker.context);
  const latest = worker.messages.filter(message => message.type === "latest-checkpoint").at(-1);
  const failure = worker.messages.filter(message => message.type === "error").at(-1);
  assert.ok(latest, "the latest weights and optimizer state must be emitted before the fatal error");
  assert.equal(failure.checkpointSaved, true, "the error must report whether the latest state was checkpointed");
  assert.equal(vm.runInContext("running", worker.context), false);
});


test("worker runs selected WebGPU batches and syncs GPU weights before checkpointing", async () => {
  const worker = createWorker();
  let trainCalls = 0;
  let gpuState = null;
  let initialParameter = 0;
  worker.context.self.SherlockWebGPUTrainingBackend = {
    WebGPUTrainingBackend: class {
      status() { return {available: true, backend: "webgpu"}; }
      async initialize(state) {
        initialParameter = state.parameters[0];
        gpuState = {
          parameters: new Float32Array(state.parameters),
          firstMoment: new Float32Array(state.firstMoment),
          secondMoment: new Float32Array(state.secondMoment)
        };
        return {available: true, backend: "webgpu"};
      }
      async trainBatch(batch) {
        assert.equal(batch.contexts.length, 32 * 48);
        assert.equal(batch.targets.length, 32);
        assert.equal(batch.dropoutMask.length, 32 * 96);
        trainCalls++;
        gpuState.parameters[0] += 1;
        return {loss: 0.25, backend: "webgpu"};
      }
      async verifyParity() { return {passed: true}; }
      async readState() { return gpuState; }
      async dispose() {}
    }
  };
  const ready = await send(worker, {
    type: "init",
    trainBuffer: bytes(corpus),
    validationBuffer: bytes(corpus)
  });
  assert.equal(ready.type, "ready");
  await send(worker, {
    type: "start",
    backend: "webgpu",
    optimizer: "adamw",
    learningRate: 0.0005,
    maxSteps: 1
  });
  assert.ok(worker.messages.some(message =>
    message.type === "training-backend-status" && message.backend === "webgpu"
  ), "worker should confirm the selected WebGPU backend");
  let guard = 0;
  while (!worker.messages.some(message => message.type === "evaluation")) {
    assert.ok(worker.timers.length > 0, "initial validation should continue yielding");
    const task = worker.timers.shift();
    await task();
    for (let turn = 0; turn < 3; turn++) await Promise.resolve();
    guard++;
    assert.ok(guard < 100, "initial validation should finish");
  }
  for (let turn = 0; turn < 4; turn++) await Promise.resolve();
  assert.ok(worker.timers.length > 0, "WebGPU batch should be scheduled after initial validation");
  await worker.timers.shift()();
  assert.equal(trainCalls, 1);
  const stopped = worker.messages.find(message => message.type === "stopped");
  assert.equal(stopped.steps, 1);
  assert.equal(vm.runInContext("parameters[0]", worker.context), initialParameter + 1,
    "GPU weights must be copied back before the latest checkpoint is emitted");
});

test("worker falls back to CPU when WebGPU initialization is unavailable", async () => {
  const worker = createWorker();
  worker.context.self.SherlockWebGPUTrainingBackend = {
    WebGPUTrainingBackend: class {
      async initialize() { return {available: false, reason: "no-adapter"}; }
      async dispose() {}
    }
  };
  await send(worker, {type: "init", trainBuffer: bytes(corpus), validationBuffer: bytes(corpus)});
  await send(worker, {type: "start", backend: "webgpu", optimizer: "adamw", learningRate: 0.0005, maxSteps: 1});
  assert.ok(worker.messages.some(message =>
    message.type === "training-backend-status" && message.backend === "cpu" && message.fallback === true
  ), "unsupported WebGPU must be reported as a CPU fallback");
});


test("worker rolls back to the last synced checkpoint and resumes on CPU after WebGPU device loss", async () => {
  const worker = createWorker();
  let calls = 0;
  let gpuState = null;
  worker.context.self.SherlockWebGPUTrainingBackend = {
    WebGPUTrainingBackend: class {
      status() { return {available: true, backend: "webgpu"}; }
      async initialize(state) {
        gpuState = {
          parameters: new Float32Array(state.parameters),
          firstMoment: new Float32Array(state.firstMoment),
          secondMoment: new Float32Array(state.secondMoment)
        };
        return {available: true, backend: "webgpu"};
      }
      async trainBatch() {
        calls++;
        if (calls === 1) {
          gpuState.parameters[0] += 5;
          return {loss: 0.5};
        }
        throw new Error("synthetic GPU device loss");
      }
      async verifyParity() { return {passed: true}; }
      async readState() { throw new Error("device lost before state readback"); }
      async dispose() {}
    }
  };
  await send(worker, {type: "init", trainBuffer: bytes(corpus), validationBuffer: bytes(corpus)});
  await send(worker, {type: "start", backend: "webgpu", optimizer: "adamw", learningRate: 0.0005, maxSteps: 2});
  let guard = 0;
  while (!worker.messages.some(message => message.type === "evaluation")) {
    assert.ok(worker.timers.length > 0);
    await worker.timers.shift()();
    for (let turn = 0; turn < 3; turn++) await Promise.resolve();
    guard++;
    assert.ok(guard < 100);
  }
  for (let turn = 0; turn < 4; turn++) await Promise.resolve();
  await worker.timers.shift()();
  assert.ok(worker.messages.some(message =>
    message.type === "training-backend-status" &&
    message.backend === "cpu" &&
    message.fallback === true &&
    message.checkpointSaved === true
  ), "device loss must checkpoint the last CPU-synced state before fallback");
  assert.ok(worker.timers.length > 0, "CPU fallback should schedule resumed training");
  await worker.timers.shift()();
  const stopped = worker.messages.find(message => message.type === "stopped");
  assert.equal(stopped.steps, 2, "CPU must resume from the last committed update count");
  assert.equal(stopped.backend, "cpu");
});


test("an unrelated worker message error does not terminate an active training run", async () => {
  const worker = createWorker();
  vm.runInContext("running = true", worker.context);
  await send(worker, {type: "stream-init-start", id: 900});
  assert.equal(vm.runInContext("running", worker.context), true,
    "a rejected dataset-replacement request must not stop the already-running trainer");
  assert.ok(worker.messages.some(message =>
    message.type === "error" && /Stop training before replacing the dataset/.test(message.message)
  ), "the unrelated request error must still be reported to its caller");
});

test("loss sampling catches up after progress messages skip exact modulo boundaries", () => {
  const html = fs.readFileSync(path.join(__dirname, "..", "index.html"), "utf8");
  const start = html.indexOf("function shouldRecordNeuralLossSample(");
  const end = html.indexOf("\n}", start);
  assert.ok(start >= 0 && end > start, "the loss sampling decision must be a testable pure helper");
  const helper = vm.runInNewContext("(" + html.slice(start, end + 2) + ");");
  assert.equal(helper(1, 0, 5, false), true);
  assert.equal(helper(4, 1, 5, false), false);
  assert.equal(helper(8, 1, 5, false), true,
    "a progress event at update 8 must record the accumulated interval even though 8 is not divisible by 5");
  assert.equal(helper(8, 8, 5, false), false, "the same update must not be duplicated");
  assert.equal(helper(9, 8, 5, true), true, "a stop event must capture the final update");
});


test("missing GPU loss readback is not plotted as a zero training loss", () => {
  const html = fs.readFileSync(path.join(__dirname, "..", "index.html"), "utf8");
  const start = html.indexOf("function finiteNeuralMetric(");
  const end = html.indexOf("\n}", start);
  assert.ok(start >= 0 && end > start, "loss metric normalization must be a testable pure helper");
  const helper = vm.runInNewContext("(" + html.slice(start, end + 2) + ");");
  assert.equal(helper(null), null);
  assert.equal(helper(undefined), null);
  assert.equal(helper(""), null);
  assert.equal(helper(0), 0, "a real numeric zero must remain a valid metric");
  assert.equal(helper("0.375"), 0.375);
  assert.equal(helper(NaN), null);
});


test("restoring a checkpoint without a measured training loss does not emit a false zero", async () => {
  const worker = createWorker();
  await send(worker, {type: "init", trainBuffer: bytes(corpus), validationBuffer: bytes(corpus)});
  const loaded = await send(worker, {
    type: "load-model",
    optimizer: "adamw",
    checkpointVersion: 12,
    parameterCount: 167008,
    modelBuffer: new ArrayBuffer(167008 * 3 * Float32Array.BYTES_PER_ELEMENT),
    steps: 100,
    examples: 3200,
    loss: null
  });
  assert.equal(loaded.type, "model-loaded");
  assert.equal(loaded.loss, null,
    "a checkpoint with no valid GPU loss readback must keep training loss unmeasured after restore");
});


test("worker attempts WebGPU by default when the start message omits a backend", async () => {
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
    maxSteps: 1
  });
  const backendStatus = worker.messages.find(message => message.type === "training-backend-status");
  assert.ok(backendStatus, "worker must report which backend was selected");
  assert.equal(backendStatus.fallback, true,
    "test worker has no GPU module, so the default WebGPU request must explicitly fall back");
  assert.equal(backendStatus.reason, "webgpu-module-unavailable");
});

test("Neural Lab selects WebGPU as the default backend", () => {
  const html = fs.readFileSync(path.join(__dirname, "..", "index.html"), "utf8");
  assert.match(html, /<option value="webgpu" selected>/);
  assert.doesNotMatch(html, /<option value="cpu" selected>/);
});


test("2,500-update comparable diagnostics interleave with training instead of pausing it", async () => {
  const worker = createWorker();
  const ready = await send(worker, {
    type: "init",
    trainBuffer: bytes(corpus),
    validationBuffer: bytes(corpus)
  });
  assert.equal(ready.type, "ready");
  const evaluatorParity = vm.runInContext(`
    (() => {
      const snapshot = new Float32Array(parameters);
      const scratch = {
        input: new Float32Array(INPUT),
        hidden: new Float32Array(HIDDEN),
        active: new Uint8Array(HIDDEN),
        probabilities: new Float32Array(VOCAB)
      };
      const position = trainTargetPositions[0];
      const snapshotLoss = evaluateSnapshotToken(
        trainData, position, trainContextStartByPosition[position], snapshot, scratch
      );
      forward(trainData, position, trainContextStartByPosition[position], false);
      const referenceLoss = -Math.log(Math.max(probabilities[tokenAt(trainData, position)], 1e-9));
      return Math.abs(snapshotLoss - referenceLoss);
    })()
  `, worker.context);
  assert.ok(evaluatorParity < 1e-6,
    "snapshot evaluator must match the existing forward-pass loss exactly");

  vm.runInContext(`
    running = true;
    steps = 2499;
    activeBatchSize = 1;
    trainTargetPositions = new Uint32Array([48]);
    trainData = new Uint16Array(1048);
    validationData = new Uint16Array(1048);
    trainContextStartByPosition = new Uint32Array(1048);
    validationContextStartByPosition = new Uint32Array(1048);
    trainExamplesByFamily = TASK_FAMILY_NAMES.map(() => []);
    validationExamplesByFamily = TASK_FAMILY_NAMES.map(() => []);
    const longExamples = Array.from({length: 8}, () => ({
      subtask: "general-conversation",
      contextStart: 0,
      positions: Uint32Array.from({length: 1000}, (_, index) => index + 48)
    }));
    trainExamplesByFamily[6] = longExamples;
    validationExamplesByFamily[6] = longExamples.map(example => ({
      ...example, positions: new Uint32Array(example.positions)
    }));
    activeTrainingFamilyIndices = [6];
    sampleBalancedTrainingPosition = () => 48;
    trainExample = () => 0.25;
    applyOptimizer = () => {};
    evaluateAsync = () => Promise.resolve(null);
    runBatch();
  `, worker.context);

  for (let turn = 0; turn < 8; turn++) await Promise.resolve();
  assert.equal(vm.runInContext("steps", worker.context), 2500,
    "the first scheduled batch should reach the diagnostic boundary");
  assert.equal(vm.runInContext("comparableEvaluationInProgress", worker.context), true,
    "the comparable evaluator should have started");

  assert.ok(worker.timers.length >= 2,
    "the evaluator slice and next training slice should both be scheduled");
  worker.timers.shift()();
  for (let turn = 0; turn < 4; turn++) await Promise.resolve();
  assert.equal(vm.runInContext("comparableEvaluationInProgress", worker.context), true,
    "the deliberately long diagnostic should still be in progress");

  worker.timers.shift()();
  const expectedConcurrentUpdates = vm.runInContext("BATCHES_PER_SLICE", worker.context);
  assert.equal(vm.runInContext("steps", worker.context), 2500 + expectedConcurrentUpdates,
    "one complete worker slice should run while the comparable evaluator is still processing its snapshot");
  assert.equal(vm.runInContext("comparableEvaluationInProgress", worker.context), true,
    "training must not wait for the complete comparable evaluation");
});
