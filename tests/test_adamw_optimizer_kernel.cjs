"use strict";
const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const {performance} = require("node:perf_hooks");

const workerSource = fs.readFileSync(path.join(__dirname, "..", "neural-worker-v02149.js"), "utf8");
const start = workerSource.indexOf("function applyOptimizer(batchCount) {");
const end = workerSource.indexOf("\nfunction predict(", start);
assert.ok(start >= 0 && end > start, "worker AdamW optimizer function must be present");
const optimizerSource = workerSource.slice(start, end);

const PARAMS = 167008;
const EMBED_OFFSET = 0;
const W1_OFFSET = 12288;
const B1_OFFSET = 67584;
const W2_OFFSET = 67680;
const B2_OFFSET = 165984;
const RANGES = [
  [EMBED_OFFSET, W1_OFFSET],
  [W1_OFFSET, B1_OFFSET],
  [B1_OFFSET, W2_OFFSET],
  [W2_OFFSET, B2_OFFSET],
  [B2_OFFSET, PARAMS]
];

function makeState(optimizer) {
  const state = {
    gradients: new Float32Array(PARAMS),
    parameters: new Float32Array(PARAMS),
    firstMoment: new Float32Array(PARAMS),
    secondMoment: new Float32Array(PARAMS),
    ranges: RANGES.map(range => range.slice()),
    optimizer,
    learningRate: 0.0005
  };
  for (let i = 0; i < PARAMS; i++) {
    state.parameters[i] = ((i % 31) - 15) * 0.0007;
    state.firstMoment[i] = ((i % 13) - 6) * 0.00003;
    state.secondMoment[i] = 0.0002 + (i % 17) * 0.00001;
  }
  refillGradients(state, 0);
  return state;
}

function refillGradients(state, round) {
  for (let i = 0; i < PARAMS; i++) {
    state.gradients[i] = (((i * 7 + round * 11) % 29) - 14) * 0.45;
  }
}

function referenceApply(state, batchCount, step) {
  const gradients = state.gradients;
  const parameters = state.parameters;
  const firstMoment = state.firstMoment;
  const secondMoment = state.secondMoment;
  const inverseBatch = 1 / batchCount;
  let squaredNorm = 0;
  for (const [start, end] of state.ranges) {
    for (let i = start; i < end; i++) {
      gradients[i] *= inverseBatch;
      squaredNorm += gradients[i] * gradients[i];
    }
  }
  const norm = Math.sqrt(squaredNorm);
  const clip = norm > 5 ? 5 / norm : 1;
  const correction1 = 1 - Math.pow(0.9, step);
  const correction2 = 1 - Math.pow(0.999, step);
  const sqrtCorrection2 = Math.sqrt(correction2);
  const updateScale = state.learningRate * sqrtCorrection2 / correction1;
  const scaledEpsilon = 1e-8 * sqrtCorrection2;
  const decay = state.optimizer === "adamw" ? state.learningRate * 0.0001 : 0;
  for (const [start, end] of state.ranges) {
    const useDecay = decay !== 0 && (start === EMBED_OFFSET || start === W1_OFFSET || start === W2_OFFSET);
    for (let i = start; i < end; i++) {
      const gradient = gradients[i] * clip;
      const gradientSquared = gradient * gradient;
      const m = 0.9 * firstMoment[i] + 0.1 * gradient;
      const v = 0.999 * secondMoment[i] + 0.001 * gradientSquared;
      firstMoment[i] = m;
      secondMoment[i] = v;
      const adaptiveUpdate = updateScale * m / (Math.sqrt(v) + scaledEpsilon);
      const weightDecay = useDecay ? decay * parameters[i] : 0;
      parameters[i] -= adaptiveUpdate + weightDecay;
      gradients[i] = 0;
    }
  }
}

function attachOptimizer(state) {
  const context = vm.createContext({state});
  vm.runInContext(`
    const gradients = state.gradients;
    const parameters = state.parameters;
    const firstMoment = state.firstMoment;
    const secondMoment = state.secondMoment;
    const activeOptimizerRanges = state.ranges;
    const activeOptimizer = state.optimizer;
    const activeLearningRate = state.learningRate;
    const ADAMW_WEIGHT_DECAY = 0.0001;
    const EMBED_OFFSET = 0;
    const W1_OFFSET = 12288;
    const W2_OFFSET = 67680;
    let optimizerStep = 0;
    ${optimizerSource}
    globalThis.runOptimizer = batchCount => applyOptimizer(batchCount);
    globalThis.readOptimizerStep = () => optimizerStep;
  `, context);
  return context;
}

function assertArraysEqual(actual, expected, label) {
  assert.equal(Buffer.compare(Buffer.from(actual.buffer), Buffer.from(expected.buffer)), 0, label);
}

test("specialized AdamW and Adam hot loops preserve exact parameter and moment updates", () => {
  for (const optimizer of ["adamw", "adam"]) {
    const expected = makeState(optimizer);
    const actual = makeState(optimizer);
    const context = attachOptimizer(actual);
    for (let round = 0; round < 4; round++) {
      refillGradients(expected, round);
      refillGradients(actual, round);
      referenceApply(expected, 32, round + 1);
      context.runOptimizer(32);
    }
    assertArraysEqual(actual.parameters, expected.parameters, optimizer + " parameter updates");
    assertArraysEqual(actual.firstMoment, expected.firstMoment, optimizer + " first moments");
    assertArraysEqual(actual.secondMoment, expected.secondMoment, optimizer + " second moments");
    assertArraysEqual(actual.gradients, expected.gradients, optimizer + " cleared gradients");
    assert.equal(context.readOptimizerStep(), 4);
  }
});

function attachReference(state) {
  const context = vm.createContext({state});
  vm.runInContext(`
    const gradients = state.gradients;
    const parameters = state.parameters;
    const firstMoment = state.firstMoment;
    const secondMoment = state.secondMoment;
    const activeOptimizerRanges = state.ranges;
    const activeOptimizer = state.optimizer;
    const activeLearningRate = state.learningRate;
    const ADAMW_WEIGHT_DECAY = 0.0001;
    const EMBED_OFFSET = 0;
    const W1_OFFSET = 12288;
    const W2_OFFSET = 67680;
    let optimizerStep = 0;
    function runReference(batchCount) {
      let squaredNorm = 0;
      const inverseBatch = 1 / batchCount;
      for (let rangeIndex = 0; rangeIndex < activeOptimizerRanges.length; rangeIndex++) {
        const range = activeOptimizerRanges[rangeIndex];
        for (let i = range[0]; i < range[1]; i++) {
          gradients[i] *= inverseBatch;
          squaredNorm += gradients[i] * gradients[i];
        }
      }
      const norm = Math.sqrt(squaredNorm);
      const clip = norm > 5 ? 5 / norm : 1;
      optimizerStep++;
      const correction1 = 1 - Math.pow(0.9, optimizerStep);
      const correction2 = 1 - Math.pow(0.999, optimizerStep);
      const sqrtCorrection2 = Math.sqrt(correction2);
      const updateScale = activeLearningRate * sqrtCorrection2 / correction1;
      const scaledEpsilon = 1e-8 * sqrtCorrection2;
      const decay = activeOptimizer === "adamw" ? activeLearningRate * ADAMW_WEIGHT_DECAY : 0;
      for (let rangeIndex = 0; rangeIndex < activeOptimizerRanges.length; rangeIndex++) {
        const range = activeOptimizerRanges[rangeIndex];
        const start = range[0], end = range[1];
        const useWeightDecay = decay !== 0 && (
          start === EMBED_OFFSET || start === W1_OFFSET || start === W2_OFFSET
        );
        for (let i = start; i < end; i++) {
          const gradient = gradients[i] * clip;
          const gradientSquared = gradient * gradient;
          const m = 0.9 * firstMoment[i] + 0.1 * gradient;
          const v = 0.999 * secondMoment[i] + 0.001 * gradientSquared;
          firstMoment[i] = m;
          secondMoment[i] = v;
          const adaptiveUpdate = updateScale * m / (Math.sqrt(v) + scaledEpsilon);
          const weightDecay = useWeightDecay ? decay * parameters[i] : 0;
          parameters[i] -= adaptiveUpdate + weightDecay;
          gradients[i] = 0;
        }
      }
    }
    globalThis.runReference = runReference;
  `, context);
  return context;
}

test("specialized optimizer benchmark reports the hot-loop comparison", () => {
  const rounds = 60;
  const reference = makeState("adamw");
  const optimized = makeState("adamw");
  const referenceContext = attachReference(reference);
  const optimizedContext = attachOptimizer(optimized);

  for (let i = 0; i < 5; i++) {
    refillGradients(reference, i);
    refillGradients(optimized, i);
    referenceContext.runReference(32);
    optimizedContext.runOptimizer(32);
  }

  const baselineStart = performance.now();
  for (let i = 0; i < rounds; i++) {
    refillGradients(reference, i + 5);
    referenceContext.runReference(32);
  }
  const baselineMs = performance.now() - baselineStart;

  const optimizedStart = performance.now();
  for (let i = 0; i < rounds; i++) {
    refillGradients(optimized, i + 5);
    optimizedContext.runOptimizer(32);
  }
  const optimizedMs = performance.now() - optimizedStart;
  const speedup = baselineMs / optimizedMs;
  console.log("AdamW optimizer hot-loop benchmark: reference=" + baselineMs.toFixed(1) +
    "ms optimized=" + optimizedMs.toFixed(1) + "ms ratio=" + speedup.toFixed(3) + "x");
  assertArraysEqual(optimized.parameters, reference.parameters, "benchmark parameter parity");
});
