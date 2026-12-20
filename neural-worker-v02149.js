/* Sherlock AI v0.19.1: expanded-capacity neural model; v0.18.6 conversation curriculum. */
"use strict";

importScripts("task-family-classifier-v1.js?v=0.21.94-validation-classifier");
try {
  importScripts("webgpu-training-backend.js?v=0.23.4-branchless-adamw-v1");
} catch (error) {
  console.warn("WebGPU training backend unavailable; CPU remains active.", error);
}
try {
  importScripts("webgpu-capability-probe.js?v=0.22.30-webgpu-probe-v1");
} catch (error) {
  // WebGPU is optional; a missing probe must never prevent CPU training.
  console.warn("WebGPU capability probe unavailable; continuing with CPU training.", error);
}

const VOCAB = 1024;
const CONTEXT = 48;
const EMBED = 12;
const INPUT = CONTEXT * EMBED;
const HIDDEN = 96;
const HIDDEN_DROPOUT_RATE = 0.15;
const HIDDEN_DROPOUT_SCALE = 1 / (1 - HIDDEN_DROPOUT_RATE);
const UNK_ID = 0;
const SPACE_ID = 1;
const NEWLINE_ID = 2;
const EOS_ID = 3;
const EOS_TOKEN = "\uE000";
const EMBED_OFFSET = 0;
const W1_OFFSET = VOCAB * EMBED;
const B1_OFFSET = W1_OFFSET + HIDDEN * INPUT;
const W2_OFFSET = B1_OFFSET + HIDDEN;
const B2_OFFSET = W2_OFFSET + VOCAB * HIDDEN;
const PARAMS = B2_OFFSET + VOCAB;

const DEFAULT_BATCH_SIZE = 32;
const PERMANENT_MAX_STEPS = 0;
let activeBatchSize = DEFAULT_BATCH_SIZE;
let activeMaxSteps = 0;
let runStartSteps = 0;
const DEFAULT_LEARNING_RATE = 0.0005;
const SUPPORTED_LEARNING_RATES = new Set([
  0.0000625, 0.000078125, 0.00009375, 0.000125, 0.00015625, 0.0001875,
  0.00025, 0.0003125, 0.000375, 0.0005, 0.000625, 0.00075,
  0.001, 0.00125, 0.0015, 0.0025, 0.003, 0.005
]);
function parseLearningRate(value, label) {
  if (value === undefined || value === null || value === "") return DEFAULT_LEARNING_RATE;
  const learningRate = Number(value);
  if (!Number.isFinite(learningRate) || !SUPPORTED_LEARNING_RATES.has(learningRate))
    throw new Error(label + " is unsupported by this worker; refusing a silent reset.");
  return learningRate;
}
let activeLearningRate = DEFAULT_LEARNING_RATE;
const ADAMW_WEIGHT_DECAY = 0.0001;
let activeOptimizer = "adamw";
let gpuTrainingBackend = null;
let activeTrainingBackend = "cpu";
let gpuBatchInFlight = false;
let gpuSyncedMeta = null;
const GPU_CHECKPOINT_INTERVAL = 10;
const GPU_LOSS_READBACK_INTERVAL = 5;
const gpuContextBatch = new Uint32Array(DEFAULT_BATCH_SIZE * CONTEXT);
const gpuTargetBatch = new Uint32Array(DEFAULT_BATCH_SIZE);
const gpuDropoutBatch = new Float32Array(DEFAULT_BATCH_SIZE * HIDDEN);
const EVAL_EVERY = 50;
// Keep expensive answer-level macro diagnostics off the hot path: a short sample
// every 2,500 updates is enough for checkpoint/LR trend decisions without
// forcing a long training pause every 500 updates.
const COMPARABLE_EVAL_INTERVAL = 2500;
let comparableEvaluationInProgress = false;
const COMPARABLE_EVAL_EXAMPLES_PER_SUBTASK = 8;
const EVAL_SAMPLES = 640;
const EVAL_CHUNK_SIZE = 40; // Yield between validation slices so Stop can be handled.
const MIN_VALIDATION_IMPROVEMENT = 0.001;
// Validation-driven LR reduction; never stops training or rolls back latest weights.
const VALIDATION_PLATEAU_PATIENCE = 3;
const VALIDATION_LR_REDUCTION_FACTOR = 0.5;
const MIN_ADAPTIVE_LEARNING_RATE = 0.0000625;
let validationChecksWithoutImprovement = 0;
let adaptiveLearningRateReductions = 0;
const BATCHES_PER_SLICE = 16; // Sixteen batches reduce worker scheduling overhead; max-step limits remain checked after every batch.
const PROGRESS_INTERVAL_MS = 500;
const NETWORK_SNAPSHOT_INTERVAL_MS = 1000;
let lastProgressMessageAt = -Infinity;
let lastNetworkSnapshotAt = -Infinity;
let profilingBatchMs = 0;
let profilingSelectionMs = 0;
let profilingExampleMs = 0;
let profilingOptimizerMs = 0;
let profilingBatches = 0;
let detailedProfiling = false;
let detailedProfileActive = false;
let profileForwardMs = 0;
let profileInputCopyMs = 0;
let profileHiddenMs = 0;
let profileOutputMs = 0;
let profileBackpropMs = 0;
let profileEmbeddingMs = 0;
let detailedProfileExamples = 0;

let trainData = null;
let validationData = null;
let trainContextStartByPosition = new Uint32Array(0);
let validationContextStartByPosition = new Uint32Array(0);
let trainTargetPositions = new Uint32Array(0);
let trainTargetPositionsByFamily = [];
let validationTargetPositions = new Uint32Array(0);
let validationTargetPositionsByFamily = [];
let trainExamplesByFamily = [];
let trainExamplesByFamilyAndSubtask = [];
let activeTrainingFamilyIndices = [];
let validationExamplesByFamily = [];
let latestComparableDiagnostics = null;
let lastStopRestoreInfo = null;
let corpusBigramCounts = new Map();
let corpusTrigramCounts = new Map();
let corpusFourgramCounts = new Map();
let corpusContextIndexReady = false;

// Conversation is the target behaviour for this assistant. Other task families remain
// in the corpus for audit visibility, but are not mixed into conversational fine-tuning.
const CONVERSATION_FAMILY_INDEX = 6;
const TASK_FAMILY_NAMES = [
  "arithmetic",
  "percentages",
  "unit conversions",
  "word problems",
  "number sequences",
  "letter/instruction tasks",
  "conversation"
];
let vocabulary = new Array(VOCAB).fill(null);
let tokenToId = new Map();
let vocabularySize = 0;
let activeOptimizerRanges = [];
let trainingUnknownRate = 0;
let validationUnknownRate = 0;
let mathUnknownRate = 0;
let parameters = new Float32Array(PARAMS);
// Cache embedding row views once instead of allocating 48 subarray views per example.
let embeddingRowViews = Array.from({length: VOCAB}, (_, code) =>
  parameters.subarray(EMBED_OFFSET + code * EMBED, EMBED_OFFSET + (code + 1) * EMBED)
);
function refreshEmbeddingRowViews() {
  embeddingRowViews = Array.from({length: VOCAB}, (_, code) =>
    parameters.subarray(EMBED_OFFSET + code * EMBED, EMBED_OFFSET + (code + 1) * EMBED)
  );
}
let gradients = new Float32Array(PARAMS);
let firstMoment = new Float32Array(PARAMS);
let secondMoment = new Float32Array(PARAMS);
let bestParameters = null;
let bestFirstMoment = new Float32Array(PARAMS);
let bestSecondMoment = new Float32Array(PARAMS);
let bestOptimizerStep = 0;
let bestRandomState = 0x5A17C0DE;
let bestSteps = 0;
let bestExamples = 0;
let bestMovingLoss = 0;
let evaluationInProgress = false;
let stopRequested = false;
let stopRequestReason = "manual";
let bestCheckpointStepsSent = -1;
let bestAccuracy = -1;
let latestAccuracy = null;
let latestLoss = 0;
let latestValidationLoss = null;
let latestPerplexity = null;
let bestValidationLoss = Infinity;
let bestMacroValidationLoss = Infinity;
let hasPersistedBestCheckpoint = false;
let evaluationCount = 0;
let validationSamples = 0;
let running = false;
let initialized = false;
let steps = 0;
let examplesSeen = 0;
// Monotonic count of all training examples processed, including work later rolled back to the best checkpoint.
let totalExamplesSeen = 0;
let optimizerStep = 0;
let randomState = 0x5A17C0DE;
let reportAt = 0;
let reportExamples = 0;
let lastReportedSpeed = 0;
let movingLoss = 0;
let lossInitialized = false;

const inputVector = new Float32Array(INPUT);
const embeddingInputGradient = new Float32Array(INPUT);
const hiddenVector = new Float32Array(HIDDEN);
const probabilities = new Float32Array(VOCAB);
const hiddenDelta = new Float32Array(HIDDEN);
const contextCodes = new Uint16Array(CONTEXT);
const activeHiddenIndices = new Uint8Array(HIDDEN);
const hiddenDropoutMask = new Float32Array(HIDDEN);
const batchPositions = new Uint32Array(DEFAULT_BATCH_SIZE);
let activeHiddenCount = 0;

function randomUnit() {
  let x = randomState >>> 0;
  x ^= x << 13;
  x ^= x >>> 17;
  x ^= x << 5;
  randomState = x >>> 0;
  return randomState / 4294967296;
}
function randomInt(max) {
  return Math.floor(randomUnit() * max);
}
function tokenAt(data, index) {
  return index >= 0 && index < data.length ? data[index] : SPACE_ID;
}
function normaliseToken(token) {
  if (token[0] === "\n") return "\n\n";
  if (token[0] === " " || token[0] === "\t") return " ";
  return token;
}
function walkTokens(text, callback) {
  const pattern = /[a-z]+(?:'[a-z]+)?|[0-9]|[ \t]+|\n+|[^a-z0-9\s]/g;
  let match;
  let tokenIndex = 0;
  while ((match = pattern.exec(text)) !== null) {
    callback(normaliseToken(match[0]), match.index, tokenIndex);
    tokenIndex++;
  }
}

// Preserve whole-word tokens when available. For an out-of-vocabulary word,
// fall back to the already-reserved alphabet tokens instead of collapsing the
// entire word to <unk>. The same expanded stream is used for encoding and
// target-position indexing so training/evaluation positions remain aligned.
function walkEncodedTokens(text, callback) {
  let tokenIndex = 0;
  let fallbackWords = 0;
  let fallbackCharacters = 0;
  walkTokens(text, (token, offset) => {
    if (tokenToId.has(token)) {
      callback(token, offset, tokenIndex++);
      return;
    }
    if (/^[a-z]+(?:'[a-z]+)?$/.test(token)) {
      fallbackWords++;
      for (const character of token) {
        if (tokenToId.has(character)) {
          callback(character, offset, tokenIndex++);
          fallbackCharacters++;
        } else {
          callback(character, offset, tokenIndex++);
        }
      }
      return;
    }
    callback(token, offset, tokenIndex++);
  });
  return {totalTokens: tokenIndex, fallbackWords, fallbackCharacters};
}

// Insert a dedicated target at the end of each Sherlock response.
function markAssistantEndTokens(text) {
  const rolePattern = /(?:^|\n)(user|sherlock):[ \t]*/g;
  let output = "";
  let cursor = 0;
  let activeRole = null;
  let match;
  while ((match = rolePattern.exec(text)) !== null) {
    output += text.slice(cursor, match.index);
    if (activeRole === "sherlock") output += EOS_TOKEN;
    output += match[0];
    cursor = rolePattern.lastIndex;
    activeRole = match[1];
  }
  output += text.slice(cursor);
  if (activeRole === "sherlock") output += EOS_TOKEN;
  return output;
}

// Classify each prompt for Balanced Learning's task-family sampler.
function taskFamilyIndex(prompt) {
  return self.sherlockTaskFamilyIndex(prompt);
}

function taskSubtaskName(prompt, familyIndex) {
  const value = String(prompt || "").toLowerCase().replace(/^user:\s*/, "");
  if (familyIndex === 5) {
    if (/\breverse\b/.test(value)) return "reverse-word-order";
    if (/\balphabetical\b/.test(value) && /\bwords?\b/.test(value)) return "alphabetical-word-order";
    if (/\balphabet\b|\bletters?\b/.test(value)) return "alphabetical-letter-order";
    if (/\bsentence\b|\bwrite\b/.test(value)) return "sentence-writing";
    return "other-instruction";
  }
  if (familyIndex === 6) {
    if (/\b(?:practis|practice|learn|study|revision|investigat|investigation|exercise|routine|improve|starting point|first step|get started|beginner-friendly|find gaps|check what i know|check whether|suggest|recommend|outline|inquiry|activity|collect evidence|useful exercise|practical way|what should i include|what points should i cover|clear explanation|organise my thoughts|structure for explaining)\b/.test(value))
      return "learning-guidance";
    if (/^(?:why|what|how|where|when|which|who|does|do|is|are|can|could)\b/.test(value))
      return "factual-question";
    if (/\b(?:talk|help me|tell me|explain)\b/.test(value)) return "open-conversation";
    return "general-conversation";
  }
  return "core-task";
}

function collectAssistantTrainingTargets(text, tokenCount) {
  const ranges = [];
  const rolePattern = /(?:^|\n)(user|sherlock):[ \t]*/g;
  let activeRole = null, bodyStart = 0, exampleStartOffset = 0, activeFamily = -1, promptStart = 0, match;
  while ((match = rolePattern.exec(text)) !== null) {
    if (activeRole === "user") activeFamily = taskFamilyIndex(text.slice(bodyStart, match.index));
    else if (activeRole === "sherlock" && bodyStart < match.index)
      ranges.push([bodyStart, match.index, exampleStartOffset, activeFamily, promptStart]);
    activeRole = match[1];
    if (activeRole === "user") {
      exampleStartOffset = match.index + (text[match.index] === "\n" ? 1 : 0);
      promptStart = exampleStartOffset;
    }
    bodyStart = rolePattern.lastIndex;
  }
  if (activeRole === "sherlock" && bodyStart < text.length)
    ranges.push([bodyStart, text.length, exampleStartOffset, activeFamily, promptStart]);
  const positions = [], positionsByFamily = TASK_FAMILY_NAMES.map(() => []), examplesByFamily = TASK_FAMILY_NAMES.map(() => []);
  const contextStartByPosition = new Uint32Array(tokenCount);
  let rangeIndex = 0, tokenIndex = 0, exampleStartTokenIndex = 0, startResolved = false, activeExample = null;
  walkEncodedTokens(text, (_token, offset) => {
    while (rangeIndex < ranges.length && offset >= ranges[rangeIndex][1]) { rangeIndex++; startResolved = false; activeExample = null; }
    const range = ranges[rangeIndex];
    if (range) {
      if (!startResolved && offset >= range[2]) {
        exampleStartTokenIndex = tokenIndex; startResolved = true;
        if (range[3] >= 0 && range[3] < examplesByFamily.length) {
          const prompt = text.slice(range[4], range[0]).trim().slice(0, 500);
          activeExample = {positions: [], contextStart: exampleStartTokenIndex,
            prompt,
            subtask: taskSubtaskName(prompt, range[3]),
            answer: text.slice(range[0], range[1]).replace(/\uE000/g, "").trim().slice(0, 700)};
          examplesByFamily[range[3]].push(activeExample);
        }
      }
      if (offset >= range[0] && offset < range[1]) {
        positions.push(tokenIndex); contextStartByPosition[tokenIndex] = exampleStartTokenIndex;
        if (range[3] >= 0 && range[3] < positionsByFamily.length) {
          positionsByFamily[range[3]].push(tokenIndex);
          if (activeExample) activeExample.positions.push(tokenIndex);
        }
      }
    }
    tokenIndex++;
  });
  return {
    positions: Uint32Array.from(positions),
    positionsByFamily: positionsByFamily.map(group => Uint32Array.from(group)),
    examplesByFamily: examplesByFamily.map(group => group.map(item => ({...item, positions: Uint32Array.from(item.positions)}))),
    contextStartByPosition
  };
}
function evaluateSnapshotToken(data, position, contextStart, snapshotParameters, scratch) {
  const {input, hidden, active, probabilities} = scratch;
  for (let slot = 0; slot < CONTEXT; slot++) {
    const sourceIndex = position - CONTEXT + slot;
    let code = sourceIndex >= contextStart ? tokenAt(data, sourceIndex) : SPACE_ID;
    if (code >= vocabularySize) code = UNK_ID;
    const source = EMBED_OFFSET + code * EMBED;
    input.set(snapshotParameters.subarray(source, source + EMBED), slot * EMBED);
  }
  let activeCount = 0;
  for (let k = 0; k < HIDDEN; k++) {
    let sum = snapshotParameters[B1_OFFSET + k];
    const row = W1_OFFSET + k * INPUT;
    for (let j = 0; j < INPUT; j++) sum += snapshotParameters[row + j] * input[j];
    const activation = sum > 0 ? sum : 0;
    hidden[k] = activation;
    if (activation > 0) active[activeCount++] = k;
  }
  let maximum = -Infinity;
  for (let c = 0; c < vocabularySize; c++) {
    let sum = snapshotParameters[B2_OFFSET + c];
    const row = W2_OFFSET + c * HIDDEN;
    for (let n = 0; n < activeCount; n++) {
      const k = active[n];
      sum += snapshotParameters[row + k] * hidden[k];
    }
    probabilities[c] = sum;
    if (sum > maximum) maximum = sum;
  }
  let denominator = 0;
  for (let c = 0; c < vocabularySize; c++) {
    const value = Math.exp(probabilities[c] - maximum);
    probabilities[c] = value;
    denominator += value;
  }
  const targetProbability = probabilities[tokenAt(data, position)] / Math.max(denominator, 1e-20);
  return -Math.log(Math.max(targetProbability, 1e-9));
}

function evaluateComparableAsync() {
  if (!trainData || !validationData || !running || stopRequested) return Promise.resolve(null);
  if (comparableEvaluationInProgress) return Promise.resolve(null);
  comparableEvaluationInProgress = true;
  const snapshot = {
    parameters: new Float32Array(parameters),
    firstMoment: new Float32Array(firstMoment),
    secondMoment: new Float32Array(secondMoment),
    steps, examples: examplesSeen, optimizerStep, randomState: randomState >>> 0,
    movingLoss, learningRate: activeLearningRate, latestAccuracy, latestValidationLoss
  };
  const scratch = {
    input: new Float32Array(INPUT), hidden: new Float32Array(HIDDEN),
    active: new Uint8Array(HIDDEN), probabilities: new Float32Array(VOCAB)
  };
  const groups = [];
  const jobs = [];
  const groupBySubtask = examples => {
    const grouped = new Map();
    for (const example of examples) {
      const key = example.subtask || "unclassified";
      if (!grouped.has(key)) grouped.set(key, []);
      grouped.get(key).push(example);
    }
    return grouped;
  };
  for (let familyIndex = 0; familyIndex < TASK_FAMILY_NAMES.length; familyIndex++) {
    if (familyIndex !== CONVERSATION_FAMILY_INDEX) continue;
    const trainGroups = groupBySubtask(trainExamplesByFamily[familyIndex] || []);
    const validationGroups = groupBySubtask(validationExamplesByFamily[familyIndex] || []);
    const sharedSubtasks = Array.from(trainGroups.keys()).filter(key => validationGroups.has(key)).sort();
    const family = {familyIndex, subtasks: [], trainingLoss: null, validationLoss: null,
      trainingTargetTokens: 0, validationTargetTokens: 0, samples: 0};
    for (const subtask of sharedSubtasks) {
      const trainExamples = trainGroups.get(subtask);
      const validationExamples = validationGroups.get(subtask);
      const samples = Math.min(COMPARABLE_EVAL_EXAMPLES_PER_SUBTASK, trainExamples.length, validationExamples.length);
      if (!samples) continue;
      const record = {subtask, samples, trainingExamples: trainExamples.length,
        validationExamples: validationExamples.length, trainingScores: [], validationScores: []};
      family.subtasks.push(record);
      for (let sample = 0; sample < samples; sample++) {
        const trainIndex = Math.min(trainExamples.length - 1,
          Math.floor((sample + 0.5) * trainExamples.length / samples));
        const validationIndex = Math.min(validationExamples.length - 1,
          Math.floor((sample + 0.5) * validationExamples.length / samples));
        jobs.push({record, trainExample: trainExamples[trainIndex],
          validationExample: validationExamples[validationIndex], side: 0, cursor: 0, totalLoss: 0});
      }
    }
    groups.push(family);
  }

  let jobIndex = 0;
  let aggregateTrainingLoss = 0;
  let aggregateValidationLoss = 0;
  let aggregateFamilies = 0;
  const finish = (resolve, value) => {
    comparableEvaluationInProgress = false;
    resolve(value);
  };
  return new Promise((resolve, reject) => {
    const processChunk = () => {
      if (!running || stopRequested) { finish(resolve, null); return; }
      try {
        let budget = 96;
        while (budget > 0 && jobIndex < jobs.length) {
          const job = jobs[jobIndex];
          const example = job.side === 0 ? job.trainExample : job.validationExample;
          const data = job.side === 0 ? trainData : validationData;
          const chunkStart = job.cursor;
          const end = Math.min(example.positions.length, chunkStart + budget);
          for (; job.cursor < end; job.cursor++) {
            const position = example.positions[job.cursor];
            job.totalLoss += evaluateSnapshotToken(data, position,
              example.contextStart, snapshot.parameters, scratch);
          }
          budget -= end - chunkStart;
          if (job.cursor < example.positions.length) break;
          const score = {loss: job.totalLoss / example.positions.length,
            targetTokens: example.positions.length};
          if (job.side === 0) {
            job.record.trainingScores.push(score);
            job.side = 1; job.cursor = 0; job.totalLoss = 0;
          } else {
            job.record.validationScores.push(score);
            jobIndex++;
          }
        }
        if (jobIndex < jobs.length) { setTimeout(processChunk, 0); return; }

        for (const family of groups) {
          const subtaskResults = family.subtasks.map(record => {
            if (!record.trainingScores.length || !record.validationScores.length)
              throw new Error("Subtask-matched evaluation found an empty answer in " +
                TASK_FAMILY_NAMES[family.familyIndex] + " / " + record.subtask + ".");
            const trainingLoss = record.trainingScores.reduce((sum, item) => sum + item.loss, 0) / record.trainingScores.length;
            const validationLoss = record.validationScores.reduce((sum, item) => sum + item.loss, 0) / record.validationScores.length;
            const trainingTargetTokens = record.trainingScores.reduce((sum, item) => sum + item.targetTokens, 0);
            const validationTargetTokens = record.validationScores.reduce((sum, item) => sum + item.targetTokens, 0);
            return {subtask: record.subtask, samples: record.samples,
              trainingExamples: record.trainingExamples, validationExamples: record.validationExamples,
              trainingLoss, validationLoss, trainingTargetTokens, validationTargetTokens};
          });
          if (!subtaskResults.length) {
            family.samples = 0; family.subtaskCount = 0; family.subtasks = [];
            continue;
          }
          family.trainingLoss = subtaskResults.reduce((sum, item) => sum + item.trainingLoss, 0) / subtaskResults.length;
          family.validationLoss = subtaskResults.reduce((sum, item) => sum + item.validationLoss, 0) / subtaskResults.length;
          family.trainingTargetTokens = subtaskResults.reduce((sum, item) => sum + item.trainingTargetTokens, 0);
          family.validationTargetTokens = subtaskResults.reduce((sum, item) => sum + item.validationTargetTokens, 0);
          family.samples = subtaskResults.reduce((sum, item) => sum + item.samples, 0);
          family.subtaskCount = subtaskResults.length;
          family.subtasks = subtaskResults;
          aggregateTrainingLoss += family.trainingLoss;
          aggregateValidationLoss += family.validationLoss;
          aggregateFamilies++;
        }
        if (!aggregateFamilies)
          throw new Error("Subtask-matched diagnostics could not find any shared task families and subtasks.");
        const trainingMacroLoss = aggregateTrainingLoss / aggregateFamilies;
        const validationMacroLoss = aggregateValidationLoss / aggregateFamilies;
        const macroBaselineMissing = !Number.isFinite(bestMacroValidationLoss);
        const preserveExistingBestForBaseline = macroBaselineMissing && hasPersistedBestCheckpoint;
        const macroImproved = validationMacroLoss < bestMacroValidationLoss - MIN_VALIDATION_IMPROVEMENT;
        let learningRateAdjustment = null;
        if (macroImproved || preserveExistingBestForBaseline) validationChecksWithoutImprovement = 0;
        else {
          validationChecksWithoutImprovement++;
          if (validationChecksWithoutImprovement >= VALIDATION_PLATEAU_PATIENCE &&
              activeLearningRate > MIN_ADAPTIVE_LEARNING_RATE) {
            const previousLearningRate = activeLearningRate;
            activeLearningRate = Math.max(MIN_ADAPTIVE_LEARNING_RATE,
              activeLearningRate * VALIDATION_LR_REDUCTION_FACTOR);
            adaptiveLearningRateReductions++;
            validationChecksWithoutImprovement = 0;
            learningRateAdjustment = {previousLearningRate, learningRate: activeLearningRate,
              reductions: adaptiveLearningRateReductions, afterNonImprovingChecks: VALIDATION_PLATEAU_PATIENCE};
            self.postMessage({type: "learning-rate-adjusted", ...learningRateAdjustment, steps: snapshot.steps,
              reason: "Present-family macro validation loss failed to improve for three consecutive 2,500-update evaluations."});
          }
        }
        if (preserveExistingBestForBaseline) {
          bestMacroValidationLoss = validationMacroLoss;
          bestSteps = snapshot.steps;
        } else if (macroImproved) {
          bestMacroValidationLoss = validationMacroLoss;
          if (Number.isFinite(snapshot.latestValidationLoss)) bestValidationLoss = snapshot.latestValidationLoss;
          if (Number.isFinite(snapshot.latestAccuracy)) bestAccuracy = snapshot.latestAccuracy;
          bestParameters = snapshot.parameters;
          bestFirstMoment.set(snapshot.firstMoment);
          bestSecondMoment.set(snapshot.secondMoment);
          bestOptimizerStep = snapshot.optimizerStep;
          bestRandomState = snapshot.randomState;
          bestSteps = snapshot.steps;
          bestExamples = snapshot.examples;
          bestMovingLoss = snapshot.movingLoss;
          postBestCheckpoint();
        }
        latestComparableDiagnostics = {
          steps: snapshot.steps, evaluatedAt: new Date().toISOString(),
          sampling: "Up to 8 complete conversational answers per shared conversation subtask; scored from an immutable model snapshot in 96-token slices while training continues; per-example mean token cross-entropy; dropout disabled; square-root subtask weighting",
          evaluationUnit: "complete-answer", checkpointMetric: "conversation-family macro validation loss",
          checkpointImproved: macroImproved && !preserveExistingBestForBaseline,
          baselineEstablished: preserveExistingBestForBaseline, bestMacroValidationLoss,
          learningRate: activeLearningRate, learningRateReductions: adaptiveLearningRateReductions,
          validationChecksWithoutImprovement, learningRateAdjustment, families: groups,
          trainingMacroLoss, validationMacroLoss, comparableFamilies: aggregateFamilies
        };
        self.postMessage({type: "diagnostic-evaluation", ...latestComparableDiagnostics});
        finish(resolve, latestComparableDiagnostics);
      } catch (error) {
        comparableEvaluationInProgress = false;
        reject(error);
      }
    };
    setTimeout(processChunk, 0);
  });
}
function evaluateIndividualExampleLossAudit() {
  if (!validationData || !validationExamplesByFamily.length) throw new Error("Load the validation dataset before running the example-loss audit.");
  if (running) throw new Error("Stop training before running the individual-example audit so the model weights remain stable.");
  const selectedFamilies = [5, 6];
  const results = [];
  for (const familyIndex of selectedFamilies) {
    const examples = validationExamplesByFamily[familyIndex] || [];
    const scored = [];
    for (const example of examples) {
      if (!example.positions.length) continue;
      let totalLoss = 0;
      for (const position of example.positions) {
        forward(validationData, position, example.contextStart, false);
        totalLoss += -Math.log(Math.max(probabilities[tokenAt(validationData, position)], 1e-9));
      }
      scored.push({family: TASK_FAMILY_NAMES[familyIndex], loss: totalLoss / example.positions.length,
        targetTokens: example.positions.length, prompt: example.prompt, answer: example.answer});
    }
    scored.sort((a, b) => b.loss - a.loss);
    results.push({family: TASK_FAMILY_NAMES[familyIndex], examplesScored: scored.length, top: scored.slice(0, 10)});
  }
  self.postMessage({type: "individual-example-loss-audit", steps, evaluatedAt: new Date().toISOString(), scope: "letter/instruction and conversation only", checkpointRestore: lastStopRestoreInfo, families: results});
}

function sampleBalancedTrainingPosition() {
  if (!activeTrainingFamilyIndices.length)
    throw new Error("Balanced Learning has no available conversation categories.");
  if (!activeTrainingFamilyIndices.includes(CONVERSATION_FAMILY_INDEX))
    throw new Error("Conversation-first training has no usable conversational examples.");
  const familyIndex = CONVERSATION_FAMILY_INDEX;
  const subtasks = trainExamplesByFamilyAndSubtask[familyIndex] || [];
  const totalWeight = subtasks.reduce((sum, subtask) => sum + subtask.samplingWeight, 0);
  if (!(totalWeight > 0)) throw new Error("Conversation-first training has no weighted conversational subtasks.");
  let draw = randomUnit() * totalWeight;
  let selectedSubtask = subtasks[subtasks.length - 1];
  for (const subtask of subtasks) {
    draw -= subtask.samplingWeight;
    if (draw < 0) { selectedSubtask = subtask; break; }
  }
  const examples = selectedSubtask.examples;
  const example = examples[randomInt(examples.length)];
  if (!example || !example.positions || !example.positions.length)
    throw new Error("Balanced Learning selected an empty conversation response.");
  return example.positions[randomInt(example.positions.length)];
}
function refreshOptimizerRanges() {
  activeOptimizerRanges = [
    [EMBED_OFFSET, vocabularySize * EMBED],
    [W1_OFFSET, B1_OFFSET],
    [B1_OFFSET, W2_OFFSET],
    [W2_OFFSET, W2_OFFSET + vocabularySize * HIDDEN],
    [B2_OFFSET, B2_OFFSET + vocabularySize]
  ];
}
// Frozen v0.18.6 token IDs reconstructed from the exact training corpus
// used by existing checkpoints. Never reorder these IDs when adding data.
const STABLE_VOCABULARY_V0186 = [":",",",".","0","1","2","sherlock","user","4","3","5","6","8","7","9","the","?","what","is","are","to","a","in","how","many","of","by","sequence","and","number","these","order","alphabet","letters","percent","this","next","convert","into","pencils","find","books","follow","instruction","plus","use","stickers","marbles","metres","has","each","i","numbers","there","remain","continue","%","centimetres","shop","x","t","altogether","v","b","r","y","out","c","l","o","s","f","e","g","h","p","j","u","d","q","z","w","m","n","you","calculate","put","finding","complete","equal","term","k","multiplied","kilometres","write","work","bag","boxes","it","cards","alphabetical","letter","equally","box","sells","at","more","following","grams","value","millimetres","arrange","sort","does","divide","kilograms","minus","when","added","comes","minutes","shared","using","with","look","ascending","descending","group","change","bags","after","get","total","which","result","can","between","(",")","packs","places","groups","hours","on","have","new","do","then","receives","them","full","teacher","amount","contains","word","away","seconds","one","from","library","child","children","words","world","sentence","that","\"","add","an","decrease","falls","increase","its","largest","left","percentage","position","puts","reduced","shelves","smallest","sum","taken","used","me","help","for","holds","go","sold","we","about","before","litres","millilitres","!","now","answer","another","had","lent","clear","days","was","reduce","starting","river","th","across","adds","among","borrowed","difference","discount","division","explored","idea","if","move","multiply","price","product","pupil","pupils","reach","read","receive","remaining","remains","removed","represents","reverse","rises","rows","shares","their","topic","visited","wide","given","gives","question","am","day","-","explain","your","good","hello","hi","needed","or","task","try","strawberry","something","hey","tell","watermelon","need","papaya","rocket","want","bird","fox","inventor","robot","back","ideas","tomato","make","pencil","planet","problem","cloud","today","fig","give","grape","melon","bridge","through","time","blue","kiwi","plum","us","apricot","explanation","milligrams","explore","forest","forward","orange","small","castle","interesting","pear","lemon","date","garden","start","stone","let","project","step","yellow","apple","green","ready","school","example","useful","will","part","questions","banana","silver","berry","could","like","peach","quince","raspberry","take","would","understand","build","cherry","simple","window","choose","st","mango","thunder","solve","learning","nd","puzzle","rd","whenever","difficult","not","see","show","test","curious","first","main","practice","smaller","steps","clever","enormous","bright","ask","practise","some","together","later","science","again","break","goodbye","learn","problems","share","should","clearer","fine","method","return","short","so","welcome","working","ancient","brave","careful","cheerful","colourful","friendly","gentle","glowing","mysterious","patient","peaceful","powerful","quiet","sleepy","swift","tiny","talk","conversation","mind","send","feel","think","all","begin","bye","come","confusing","feels","great","helped","made","my","stuck","studying","sure","things","where","why","afternoon","answers","approach","asking","be","become","carefully","check","checking","connect","course","describing","details","different","easier","evening","everything","examples","few","goal","hiya","important","keep","key","little","may","mistakes","morning","needs","parts","pause","progress","reasoning","remember","review","same","separate","simpler","still","subject","tool","unclear","were","yes","challenge","discover","hear","here","interested","nice","shall","skill","solving","started","tricky","abilities","better","cannot","circle","country","creative","designed","detail","experiment","fact","finished","frustrated","happen","having","inspiration","know","lost","makes","market","mean","mistake","motivation","overwhelmed","picture","plan","please","revise","sense","spider","study","teach","thank","thanks","way","worried","yet","zipper","absolutely","action","adapt","although","appear","around","basic","basics","because","begins","best","biology","but","calculator","camera","care","causing","changes","checked","choosing","clarify","clearly","closely","compare","confidence","connections","create","curiosity","decide","did","discoveries","distant","down","easiest","encourages","energy","engineering","enjoy","especially","every","everyday","evidence","examine","experimental","explaining","explanations","exploring","familiar","family","far","fascinating","finish","focusing","followed","frustrating","galaxies","giving","glad","goes","guitar","happy","hope","identify","immediately","include","incomplete","incorrect","information","interactive","interests","investigate","investigation","island","jacket","known","language","larger","lead","lesson","level","manageable","mathematics","model","moment","most","nature","normal","notes","notice","objects","ocean","often","once","ordinary","other","own","pace","patterns","physics","pieces","point","points","possible","prototype","quiz","rather","reasonable","rely","request","rest","right","seems","several","shape","shells","shorter","similar","skills","solution","solves","sounds","space","splitting","station","stays","steady","structured","summaries","summer","supporting","surprising","systems","tackle","tasks","technology","telling","than","topics","tried","trouble","two","understanding","up","version","well","whole","worked","workload","works","worth","yourself","beach","candle","dragon","music","purple","rabbit","shadow","travel","tunnel","valley","dinner","hammer","kitten","ladder","mirror","monkey","mountain","people","pocket","rainbow","village","winter","carpet","colour","computer","friend","ticket"];

function buildTokenizer(trainingText) {
  const counts = new Map();
  walkTokens(trainingText, token => counts.set(token, (counts.get(token) || 0) + 1));
  buildTokenizerFromCounts(counts);
}
function buildTokenizerFromCounts(counts) {
  const rankedAdditions = Array.from(counts.entries())
    .filter(([token]) => token !== " " && token !== "\n\n" && token !== EOS_TOKEN)
    .sort((a, b) => b[1] - a[1] || (a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : 0));

  vocabulary = new Array(VOCAB).fill(null);
  vocabulary[UNK_ID] = "<unk>";
  vocabulary[SPACE_ID] = " ";
  vocabulary[NEWLINE_ID] = "\n\n";
  vocabulary[EOS_ID] = EOS_TOKEN;
  tokenToId = new Map([
    ["<unk>", UNK_ID],
    [" ", SPACE_ID],
    ["\n\n", NEWLINE_ID],
    [EOS_TOKEN, EOS_ID]
  ]);
  vocabularySize = 4;
  // Preserve all legacy IDs. Newly encountered tokens use only free rows.
  for (const token of STABLE_VOCABULARY_V0186) {
    if (tokenToId.has(token) || vocabularySize >= VOCAB) continue;
    tokenToId.set(token, vocabularySize);
    vocabulary[vocabularySize] = token;
    vocabularySize++;
  }
  // Reserve punctuation needed by character-fallback words and the corpus.
  // All legacy stable token IDs remain unchanged.
  for (const token of ["'", ";"]) {
    if (tokenToId.has(token) || vocabularySize >= VOCAB) continue;
    tokenToId.set(token, vocabularySize);
    vocabulary[vocabularySize] = token;
    vocabularySize++;
  }
  for (const [token] of rankedAdditions) {
    if (tokenToId.has(token) || vocabularySize >= VOCAB) continue;
    tokenToId.set(token, vocabularySize);
    vocabulary[vocabularySize] = token;
    vocabularySize++;
  }
  refreshOptimizerRanges();
}
function encodeText(text) {
  const ids = [];
  let unknown = 0;
  const walk = walkEncodedTokens(text, token => {
    const id = tokenToId.get(token);
    if (id === undefined) {
      ids.push(UNK_ID);
      unknown++;
    } else {
      ids.push(id);
    }
  });
  return {
    data: Uint16Array.from(ids),
    unknownRate: walk.totalTokens ? unknown * 100 / walk.totalTokens : 0,
    totalTokens: walk.totalTokens,
    unknownTokens: unknown,
    fallbackWords: walk.fallbackWords,
    fallbackCharacters: walk.fallbackCharacters
  };
}

function diagnoseUnknownTokens(trainBuffer, validationBuffer) {
  const decoder = new TextDecoder("utf-8");
  const trainingText = markAssistantEndTokens(decoder.decode(new Uint8Array(trainBuffer)).toLowerCase());
  const validationText = markAssistantEndTokens(decoder.decode(new Uint8Array(validationBuffer)).toLowerCase());
  // Diagnose against the exact active tokenizer mapping.
  const knownTokens = new Set(tokenToId.keys());

  let totalTokens = 0;
  let unknownTokens = 0;
  const missingCounts = new Map();
  const walk = walkEncodedTokens(validationText, token => {
    totalTokens++;
    if (!knownTokens.has(token)) {
      unknownTokens++;
      missingCounts.set(token, (missingCounts.get(token) || 0) + 1);
    }
  });
  const topUnknownTokens = Array.from(missingCounts.entries())
    .sort((a, b) => b[1] - a[1] || (a[0] < b[0] ? -1 : a[0] > b[0] ? 1 : 0))
    .slice(0, 15)
    .map(([token, count]) => ({token, count}));
  return {
    vocabularySize: knownTokens.size,
    totalTokens,
    unknownTokens,
    unknownRate: totalTokens ? unknownTokens * 100 / totalTokens : 0,
    uniqueUnknownTokens: missingCounts.size,
    fallbackWords: walk.fallbackWords,
    fallbackCharacters: walk.fallbackCharacters,
    topUnknownTokens
  };
}
function initialiseParameters() {
  parameters.fill(0);
  gradients.fill(0);
  firstMoment.fill(0);
  secondMoment.fill(0);
  for (let i = EMBED_OFFSET; i < W1_OFFSET; i++)
    parameters[i] = (randomUnit() * 2 - 1) * 0.08;
  const w1Scale = Math.sqrt(2 / INPUT);
  for (let i = W1_OFFSET; i < B1_OFFSET; i++)
    parameters[i] = (randomUnit() * 2 - 1) * w1Scale;
  const w2Scale = Math.sqrt(2 / HIDDEN);
  for (let i = W2_OFFSET; i < B2_OFFSET; i++)
    parameters[i] = (randomUnit() * 2 - 1) * w2Scale;
  bestParameters = null;
  bestFirstMoment.fill(0);
  bestSecondMoment.fill(0);
  bestOptimizerStep = 0;
  bestRandomState = randomState >>> 0;
  bestSteps = 0;
  bestExamples = 0;
  bestMovingLoss = 0;
  evaluationInProgress = false;
  stopRequested = false;
  stopRequestReason = "manual";
  bestCheckpointStepsSent = -1;
  bestAccuracy = -1;
  latestAccuracy = null;
  latestLoss = 0;
  latestValidationLoss = null;
  latestPerplexity = null;
  bestValidationLoss = Infinity;
  bestMacroValidationLoss = Infinity;
  hasPersistedBestCheckpoint = false;
  validationChecksWithoutImprovement = 0;
  adaptiveLearningRateReductions = 0;
  evaluationCount = 0;
  validationSamples = 0;
  steps = 0;
  examplesSeen = 0;
  totalExamplesSeen = 0;
  optimizerStep = 0;
  movingLoss = 0;
  lossInitialized = false;
}
function forwardContext(training = false) {
  const profileStart = detailedProfileActive ? performance.now() : 0;
  for (let slot = 0; slot < CONTEXT; slot++) {
    const code = contextCodes[slot] < vocabularySize ? contextCodes[slot] : UNK_ID;
    const destination = slot * EMBED;
    // Use the native typed-array copy for each contiguous embedding row.
    inputVector.set(embeddingRowViews[code], destination);
  }

  const embeddingEnd = detailedProfileActive ? performance.now() : 0;
  // Collect active ReLU units as each hidden activation is computed. This
  // avoids a second pass over hiddenVector without changing activation values.
  activeHiddenCount = 0;
  for (let k = 0; k < HIDDEN; k++) {
    let sum = parameters[B1_OFFSET + k];
    const row = W1_OFFSET + k * INPUT;
    for (let j = 0; j < INPUT; j++)
      sum += parameters[row + j] * inputVector[j];
    const activation = sum > 0 ? sum : 0;
    const dropoutScale = training
      ? (randomUnit() < HIDDEN_DROPOUT_RATE ? 0 : HIDDEN_DROPOUT_SCALE)
      : 1;
    hiddenDropoutMask[k] = dropoutScale;
    hiddenVector[k] = activation * dropoutScale;
    if (hiddenVector[k] > 0) activeHiddenIndices[activeHiddenCount++] = k;
  }

  const hiddenEnd = detailedProfileActive ? performance.now() : 0;
  let maximum = -Infinity;
  for (let c = 0; c < vocabularySize; c++) {
    let sum = parameters[B2_OFFSET + c];
    const row = W2_OFFSET + c * HIDDEN;
    // ReLU makes many hidden activations exactly zero. Reuse a compact index
    // list so output projection avoids multiplying by inactive neurons.
    for (let n = 0; n < activeHiddenCount; n++) {
      const k = activeHiddenIndices[n];
      sum += parameters[row + k] * hiddenVector[k];
    }
    probabilities[c] = sum;
    if (sum > maximum) maximum = sum;
  }
  const outputEnd = detailedProfileActive ? performance.now() : 0;
  let denominator = 0;
  for (let c = 0; c < vocabularySize; c++) {
    const value = Math.exp(probabilities[c] - maximum);
    probabilities[c] = value;
    denominator += value;
  }
  const inverse = 1 / Math.max(denominator, 1e-20);
  for (let c = 0; c < vocabularySize; c++) probabilities[c] *= inverse;
  if (detailedProfileActive) {
    profileInputCopyMs += embeddingEnd - profileStart;
    profileHiddenMs += hiddenEnd - embeddingEnd;
    profileForwardMs += hiddenEnd - profileStart;
    profileOutputMs += (outputEnd - hiddenEnd) + (performance.now() - outputEnd);
  }
  return probabilities;
}
function forward(data, position, contextStart = 0, training = false) {
  for (let slot = 0; slot < CONTEXT; slot++) {
    const sourceIndex = position - CONTEXT + slot;
    contextCodes[slot] = sourceIndex >= contextStart ? tokenAt(data, sourceIndex) : SPACE_ID;
  }
  return forwardContext(training);
}
function trainExample(position) {
  detailedProfileActive = detailedProfiling;
  const target = tokenAt(trainData, position);
  const probs = forward(trainData, position, trainContextStartByPosition[position], true);
  const targetProbability = Math.max(probs[target], 1e-9);
  const loss = -Math.log(targetProbability);
  const backpropStart = detailedProfileActive ? performance.now() : 0;

  hiddenDelta.fill(0);
  for (let c = 0; c < vocabularySize; c++) {
    const delta = probs[c] - (c === target ? 1 : 0);
    if (delta === 0) continue;
    gradients[B2_OFFSET + c] += delta;
    const row = W2_OFFSET + c * HIDDEN;
    // Inactive ReLU units have zero activation and zero backpropagated delta.
    // Visit only active units to avoid zero-gradient reads and writes.
    for (let n = 0; n < activeHiddenCount; n++) {
      const k = activeHiddenIndices[n];
      gradients[row + k] += delta * hiddenVector[k];
      hiddenDelta[k] += delta * parameters[row + k];
    }
  }

  // The forward pass already records active ReLU units in ascending index order.
  // Only those units can have non-zero hidden deltas, so skip the full-width scan.
  for (let n = 0; n < activeHiddenCount; n++) {
    const k = activeHiddenIndices[n];
    const delta = hiddenDelta[k] * hiddenDropoutMask[k];
    if (delta === 0) continue;
    gradients[B1_OFFSET + k] += delta;
    const row = W1_OFFSET + k * INPUT;
    for (let j = 0; j < INPUT; j++)
      gradients[row + j] += delta * inputVector[j];
  }

  const backpropEnd = detailedProfileActive ? performance.now() : 0;
  // Compute embedding gradients in W1's contiguous row-major layout first.
  // This improves memory locality compared with repeatedly jumping between rows
  // for each individual embedding dimension.
  embeddingInputGradient.fill(0);
  // Reuse the ascending active-ReLU list; inactive units have zero delta.
  // This preserves the accumulation order while skipping guaranteed-zero rows.
  for (let n = 0; n < activeHiddenCount; n++) {
    const k = activeHiddenIndices[n];
    const delta = hiddenDelta[k] * hiddenDropoutMask[k];
    if (delta === 0) continue;
    const row = W1_OFFSET + k * INPUT;
    for (let inputIndex = 0; inputIndex < INPUT; inputIndex++)
      embeddingInputGradient[inputIndex] += delta * parameters[row + inputIndex];
  }
  for (let slot = 0; slot < CONTEXT; slot++) {
    const code = contextCodes[slot];
    const embeddingRow = EMBED_OFFSET + code * EMBED;
    const inputStart = slot * EMBED;
    for (let j = 0; j < EMBED; j++)
      gradients[embeddingRow + j] += embeddingInputGradient[inputStart + j];
  }
  if (detailedProfileActive) {
    profileBackpropMs += backpropEnd - backpropStart;
    profileEmbeddingMs += performance.now() - backpropEnd;
    detailedProfileExamples++;
  }
  detailedProfileActive = false;
  return loss;
}
function applyOptimizer(batchCount) {
  // Only active token rows can receive gradients. Keeping the full checkpoint
  // arrays intact while processing active rows avoids work on unused vocab slots.
  // Cache typed arrays and scalar settings locally in this hot path.
  const activeRanges = activeOptimizerRanges;
  const gradientValues = gradients;
  const parameterValues = parameters;
  const firstMoments = firstMoment;
  const secondMoments = secondMoment;
  let squaredNorm = 0;
  const inverseBatch = 1 / batchCount;
  for (let rangeIndex = 0; rangeIndex < activeRanges.length; rangeIndex++) {
    const range = activeRanges[rangeIndex];
    const start = range[0];
    const end = range[1];
    for (let i = start; i < end; i++) {
      gradientValues[i] *= inverseBatch;
      squaredNorm += gradientValues[i] * gradientValues[i];
    }
  }
  const norm = Math.sqrt(squaredNorm);
  const clip = norm > 5 ? 5 / norm : 1;
  optimizerStep++;
  const correction1 = 1 - Math.pow(0.9, optimizerStep);
  const correction2 = 1 - Math.pow(0.999, optimizerStep);
  const learningRate = activeLearningRate;
  // Algebraically fold Adam's bias corrections into batch-level constants.
  // This removes two divisions per parameter from the optimiser hot loop.
  const sqrtCorrection2 = Math.sqrt(correction2);
  const updateScale = learningRate * sqrtCorrection2 / correction1;
  const scaledEpsilon = 1e-8 * sqrtCorrection2;
  const decay = activeOptimizer === "adamw" ? learningRate * ADAMW_WEIGHT_DECAY : 0;

  for (let rangeIndex = 0; rangeIndex < activeRanges.length; rangeIndex++) {
    const range = activeRanges[rangeIndex];
    const start = range[0];
    const end = range[1];
    const useWeightDecay = decay !== 0 && (
      start === EMBED_OFFSET ||
      start === W1_OFFSET ||
      start === W2_OFFSET
    );
    for (let i = start; i < end; i++) {
      const gradient = gradientValues[i] * clip;
      const gradientSquared = gradient * gradient;
      const m = 0.9 * firstMoments[i] + 0.1 * gradient;
      const v = 0.999 * secondMoments[i] + 0.001 * gradientSquared;
      firstMoments[i] = m;
      secondMoments[i] = v;
      // Equivalent to lr * (m / correction1) /
      // (sqrt(v / correction2) + epsilon), with constants precomputed.
      const adaptiveUpdate = updateScale * m / (Math.sqrt(v) + scaledEpsilon);
      const weightDecay = useWeightDecay ? decay * parameterValues[i] : 0;
      parameterValues[i] -= adaptiveUpdate + weightDecay;
      gradientValues[i] = 0;
    }
  }
}
function predict(data, position, contextStart = 0) {
  forward(data, position, contextStart);
  let best = 0;
  let bestValue = probabilities[0];
  for (let c = 1; c < vocabularySize; c++) {
    if (probabilities[c] > bestValue) {
      best = c;
      bestValue = probabilities[c];
    }
  }
  return {token: best, loss: -Math.log(Math.max(bestValue, 1e-9))};
}
function postLatestCheckpoint() {
  if (!(parameters instanceof Float32Array)) return false;
  const checkpointState = new Float32Array(PARAMS * 3);
  checkpointState.set(parameters, 0);
  checkpointState.set(firstMoment, PARAMS);
  checkpointState.set(secondMoment, PARAMS * 2);
  const checkpointBuffer = checkpointState.buffer;
  self.postMessage({
    type: 'latest-checkpoint', optimizer: activeOptimizer, learningRate: activeLearningRate,
    checkpointObjective: "conversation-only-v1",
    accuracyScope: "conversation-only-next-token",
    accuracy: latestAccuracy, bestAccuracy,
    validationLoss: latestValidationLoss,
    bestValidationLoss: Number.isFinite(bestValidationLoss) ? bestValidationLoss : null,
    perplexity: latestPerplexity, evaluations: evaluationCount, validationSamples,
    steps, examples: examplesSeen, totalExamples: totalExamplesSeen, loss: lossInitialized ? movingLoss : null,
    batchSize: activeBatchSize,
    bestMacroValidationLoss: Number.isFinite(bestMacroValidationLoss) ? bestMacroValidationLoss : null,
    bestCheckpointSteps: bestSteps,
    validationChecksWithoutImprovement,
    adaptiveLearningRateReductions,
    maxSteps: activeMaxSteps, runSteps: Math.max(0, steps - runStartSteps),
    optimizerStep, randomState: randomState >>> 0, parameters: PARAMS,
    assistantTargetMetrics: true, trainingTargetTokens: trainTargetPositions.length,
    validationTargetTokens: validationTargetPositions.length, modelBuffer: checkpointBuffer
  }, [checkpointBuffer]);
  return true;
}
async function syncWebGPUState() {
  if (!gpuTrainingBackend) return false;
  const state = await gpuTrainingBackend.readState();
  parameters.set(state.parameters);
  firstMoment.set(state.firstMoment);
  secondMoment.set(state.secondMoment);
  gpuSyncedMeta = {
    steps, examplesSeen, optimizerStep, randomState: randomState >>> 0,
    movingLoss, lossInitialized
  };
  return true;
}
function restoreLastWebGPUCheckpointMeta() {
  if (!gpuSyncedMeta) return;
  steps = gpuSyncedMeta.steps;
  examplesSeen = gpuSyncedMeta.examplesSeen;
  optimizerStep = gpuSyncedMeta.optimizerStep;
  randomState = gpuSyncedMeta.randomState >>> 0;
  movingLoss = gpuSyncedMeta.movingLoss;
  lossInitialized = gpuSyncedMeta.lossInitialized;
}
function postBestCheckpoint() {
  if (!(bestParameters instanceof Float32Array) || bestCheckpointStepsSent === bestSteps)
    return false;
  const checkpointState = new Float32Array(PARAMS * 3);
  checkpointState.set(bestParameters, 0);
  checkpointState.set(bestFirstMoment, PARAMS);
  checkpointState.set(bestSecondMoment, PARAMS * 2);
  const checkpointBuffer = checkpointState.buffer;
  self.postMessage({
    type: "checkpoint",
    checkpointObjective: "conversation-only-v1",
    accuracyScope: "conversation-only-next-token",
    optimizer: activeOptimizer,
    learningRate: activeLearningRate,
    accuracy: bestAccuracy,
    bestAccuracy,
    validationLoss: bestValidationLoss,
    bestValidationLoss,
    perplexity: Math.exp(bestValidationLoss),
    evaluations: evaluationCount,
    validationSamples,
    steps: bestSteps,
    bestMacroValidationLoss: Number.isFinite(bestMacroValidationLoss) ? bestMacroValidationLoss : null,
    bestCheckpointSteps: bestSteps,
    validationChecksWithoutImprovement,
    adaptiveLearningRateReductions,
    examples: bestExamples,
    totalExamples: totalExamplesSeen,
    loss: bestMovingLoss,
    batchSize: activeBatchSize,
    maxSteps: activeMaxSteps,
    runSteps: Math.max(0, bestSteps - runStartSteps),
    optimizerStep: bestOptimizerStep,
    randomState: bestRandomState >>> 0,
    parameters: PARAMS,
    assistantTargetMetrics: true,
    trainingTargetTokens: trainTargetPositions.length,
    validationTargetTokens: validationTargetPositions.length,
    modelBuffer: checkpointBuffer
  }, [checkpointBuffer]);
  bestCheckpointStepsSent = bestSteps;
  hasPersistedBestCheckpoint = true;
  return true;
}
function evaluateAsync() {
  const conversationalValidationPositions = validationTargetPositionsByFamily[CONVERSATION_FAMILY_INDEX] || new Uint32Array(0);
  if (!validationData || conversationalValidationPositions.length === 0)
    return Promise.resolve(null);
  if (evaluationInProgress)
    return Promise.reject(new Error("A validation pass is already running."));
  evaluationInProgress = true;
  const count = Math.min(EVAL_SAMPLES, conversationalValidationPositions.length);
  const stride = Math.max(1, Math.floor(validationTargetPositions.length / count));
  let cursor = 0;
  let correct = 0;
  let totalLoss = 0;
  let total = 0;
  const evaluationNumber = evaluationCount + 1;

  return new Promise((resolve, reject) => {
    const processChunk = () => {
      // A manual Stop exits at the next validation slice so the UI stays responsive.
      // The runBatch continuation then restores the best checkpoint and reports "stopped".
      if (!running || stopRequested) {
        evaluationInProgress = false;
        resolve(null);
        return;
      }
      try {
        const end = Math.min(count, cursor + EVAL_CHUNK_SIZE);
        for (; cursor < end; cursor++) {
          const position = conversationalValidationPositions[Math.min(cursor * stride, conversationalValidationPositions.length - 1)];
          const result = predict(validationData, position, validationContextStartByPosition[position]);
          const target = tokenAt(validationData, position);
          if (result.token === target) correct++;
          totalLoss += -Math.log(Math.max(probabilities[target], 1e-9));
          total++;
        }
        self.postMessage({
          type: "validation-progress",
          evaluation: evaluationNumber,
          completed: cursor,
          total: count,
          steps,
          stopRequested
        });
        if (cursor < count) {
          setTimeout(processChunk, 0);
          return;
        }
        if (!total) {
          evaluationInProgress = false;
          resolve(null);
          return;
        }

        const score = correct * 100 / total;
        const validationLoss = totalLoss / total;
        const perplexity = Math.exp(validationLoss);
        latestAccuracy = score;
        latestValidationLoss = validationLoss;
        latestPerplexity = perplexity;
        evaluationCount++;
        validationSamples = total;

        // The ordinary token-weighted validation pass is diagnostic only.
        // Best-checkpoint selection is performed by the present-family macro
        // evaluation after each 500-step checkpoint comparison.
        postLatestCheckpoint();
        // Always report the completed check, including when a new best checkpoint was saved.
        self.postMessage({
          type: "evaluation",
          accuracyScope: "conversation-only-next-token",
          optimizer: activeOptimizer,
          learningRate: activeLearningRate,
          accuracy: score,
          bestAccuracy,
          validationLoss,
          bestValidationLoss,
          perplexity,
          evaluations: evaluationCount,
          improved: false,
          checkpointSelection: "present-family macro validation loss every 2,500 updates",
          validationSamples: total,
          steps,
          examples: examplesSeen,
          totalExamples: totalExamplesSeen,
          loss: lossInitialized ? movingLoss : null,
          batchSize: activeBatchSize,
          maxSteps: activeMaxSteps,
          runSteps: Math.max(0, steps - runStartSteps),
          optimizerStep,
          randomState: randomState >>> 0,
          parameters: PARAMS,
          assistantTargetMetrics: true,
          trainingTargetTokens: trainTargetPositions.length,
          validationTargetTokens: validationTargetPositions.length
        });
        evaluationInProgress = false;
        resolve({accuracy: score, validationLoss, perplexity, samples: total, evaluations: evaluationCount});
      } catch (error) {
        evaluationInProgress = false;
        reject(error);
      }
    };
    self.postMessage({
      type: "validation-progress",
      evaluation: evaluationNumber,
      completed: 0,
      total: count,
      steps,
      stopRequested
    });
    setTimeout(processChunk, 0);
  });
}
function evaluateMathText(text) {
  const encoded = encodeText(text);
  const data = encoded.data;
  mathUnknownRate = encoded.unknownRate;
  if (!data || data.length <= CONTEXT + 2) throw new Error("The separate GSM8K held-out text is too short.");
  const available = data.length - CONTEXT - 1;
  const count = Math.min(EVAL_SAMPLES, available);
  const stride = Math.max(1, Math.floor(available / count));
  let correct = 0;
  let totalLoss = 0;
  let total = 0;
  for (let i = 0; i < count; i++) {
    const position = CONTEXT + i * stride;
    if (position >= data.length) break;
    const result = predict(data, position);
    const target = tokenAt(data, position);
    if (result.token === target) correct++;
    totalLoss += -Math.log(Math.max(probabilities[target], 1e-9));
    total++;
  }
  if (!total) throw new Error("No GSM8K tokens were available for evaluation.");
  const loss = totalLoss / total;
  return {
    accuracy: correct * 100 / total,
    loss,
    perplexity: Math.exp(loss),
    samples: total,
    tokens: data.length,
    unknownRate: mathUnknownRate,
    vocabularySize
  };
}
function networkSnapshot() {
  const inputIds = Array.from({length: 12}, (_, i) => Math.floor(i * (INPUT - 1) / 11));
  const hiddenIds = Array.from({length: 16}, (_, i) => Math.floor(i * (HIDDEN - 1) / 15));
  const outputIds = Array.from({length: 12}, (_, i) => Math.floor(i * (vocabularySize - 1) / 11));
  const input = inputIds.map(i => inputVector[i]);
  const hidden = hiddenIds.map(i => hiddenVector[i]);
  const output = outputIds.map(i => probabilities[i]);
  const w1 = [], w2 = [];
  for (const h of hiddenIds) for (const i of inputIds) w1.push(parameters[W1_OFFSET + h * INPUT + i]);
  for (const o of outputIds) for (const h of hiddenIds) w2.push(parameters[W2_OFFSET + o * HIDDEN + h]);
  let top = 0;
  for (let i = 1; i < vocabularySize; i++) if (probabilities[i] > probabilities[top]) top = i;
  const token = vocabulary[top] || "<unk>";
  const label = token.replace(/\n/g, "↵").slice(0, 14);
  return {input, hidden, output, w1, w2, topCharacter: JSON.stringify(label) + " · " + (probabilities[top] * 100).toFixed(2) + "%"};
}
function progressPayload() {
  const now = performance.now();
  if (reportAt === 0) {
    reportAt = now;
    reportExamples = examplesSeen;
  } else if (now - reportAt >= 500) {
    const elapsed = now - reportAt;
    const measured = Math.max(0, (examplesSeen - reportExamples) * 1000 / elapsed);
    lastReportedSpeed = lastReportedSpeed > 0
      ? lastReportedSpeed * 0.65 + measured * 0.35
      : measured;
    reportAt = now;
    reportExamples = examplesSeen;
  }
  const payload = {
    steps,
    backend: activeTrainingBackend,
    examples: examplesSeen,
    totalExamples: totalExamplesSeen,
    epochs: trainTargetPositions.length ? totalExamplesSeen / trainTargetPositions.length : 0,
    trainingTargetTokens: trainTargetPositions.length,
    validationTargetTokens: validationTargetPositions.length,
    accuracy: latestAccuracy,
    bestAccuracy,
    loss: lossInitialized ? movingLoss : null,
    validationLoss: latestValidationLoss,
    bestValidationLoss: Number.isFinite(bestValidationLoss) ? bestValidationLoss : null,
    perplexity: latestPerplexity,
    evaluations: evaluationCount,
    validationSamples,
    examplesPerSecond: lastReportedSpeed,
    parameters: PARAMS,
    batchSize: activeBatchSize,
    maxSteps: activeMaxSteps,
    runSteps: Math.max(0, steps - runStartSteps),
    optimizer: activeOptimizer,
    learningRate: activeLearningRate,
    vocabularySize,
    trainingUnknownRate,
    validationUnknownRate,
    trainTokens: trainData ? trainData.length : 0,
    validationTokens: validationData ? validationData.length : 0,
    runtimeProfile: { batches: profilingBatches, totalBatchMs: Math.round(profilingBatchMs), selectionMs: Math.round(profilingSelectionMs), exampleComputeMs: Math.round(profilingExampleMs), optimizerMs: Math.round(profilingOptimizerMs), detailed: detailedProfiling, detailedExamples: detailedProfileExamples, forwardMs: Math.round(profileForwardMs), inputCopyMs: Math.round(profileInputCopyMs), hiddenMs: Math.round(profileHiddenMs), outputMs: Math.round(profileOutputMs), backpropMs: Math.round(profileBackpropMs), embeddingMs: Math.round(profileEmbeddingMs) },
    comparableDiagnostics: latestComparableDiagnostics
  };
  if (now - lastNetworkSnapshotAt >= NETWORK_SNAPSHOT_INTERVAL_MS) {
    payload.network = networkSnapshot();
    lastNetworkSnapshotAt = now;
  }
  return payload;
}
async function runGPUTrainingBatch() {
  if (!running) return;
  if (!gpuTrainingBackend || !gpuTrainingBackend.status().available) {
    const reason = gpuTrainingBackend ? gpuTrainingBackend.status().reason : "gpu-backend-unavailable";
    restoreLastWebGPUCheckpointMeta();
    if (gpuTrainingBackend) {
      try { await gpuTrainingBackend.dispose(); } catch (_) {}
    }
    gpuTrainingBackend = null;
    activeTrainingBackend = "cpu";
    const checkpointSaved = postLatestCheckpoint();
    self.postMessage({
      type: "training-backend-status", backend: "cpu", fallback: true,
      reason: reason || "gpu-backend-unavailable", checkpointSaved, steps
    });
    if (stopRequested) finishStop(stopRequestReason);
    else if (running) setTimeout(runBatch, 0);
    return;
  }
  if (stopRequested) {
    try { await syncWebGPUState(); } catch (_) { restoreLastWebGPUCheckpointMeta(); }
    gpuBatchInFlight = false;
    finishStop(stopRequestReason);
    return;
  }
  if (activeMaxSteps > 0 && steps - runStartSteps >= activeMaxSteps) {
    try { await syncWebGPUState(); } catch (_) { restoreLastWebGPUCheckpointMeta(); }
    gpuBatchInFlight = false;
    finishStop("limit");
    return;
  }
  gpuBatchInFlight = true;
  try {
    for (let sliceBatch = 0; sliceBatch < BATCHES_PER_SLICE; sliceBatch++) {
      if (!running || stopRequested) break;
      const batchStart = performance.now();
      const selectionStart = batchStart;
      for (let i = 0; i < activeBatchSize; i++) {
        const position = sampleBalancedTrainingPosition();
        batchPositions[i] = position;
        gpuTargetBatch[i] = tokenAt(trainData, position);
        const contextStart = trainContextStartByPosition[position];
        for (let slot = 0; slot < CONTEXT; slot++) {
          const sourceIndex = position - CONTEXT + slot;
          const contextToken = sourceIndex >= contextStart
            ? tokenAt(trainData, sourceIndex) : SPACE_ID;
          gpuContextBatch[i * CONTEXT + slot] = contextToken < vocabularySize ? contextToken : UNK_ID;
        }
      }
      // Match the CPU RNG order exactly: sample the whole batch first, then
      // generate each example's hidden dropout mask in sequence.
      for (let i = 0; i < activeBatchSize; i++) {
        for (let k = 0; k < HIDDEN; k++) {
          gpuDropoutBatch[i * HIDDEN + k] = randomUnit() < HIDDEN_DROPOUT_RATE
            ? 0 : HIDDEN_DROPOUT_SCALE;
        }
      }
      const selectionEnd = performance.now();
      const result = await gpuTrainingBackend.trainBatch({
        contexts: gpuContextBatch,
        readLoss: (optimizerStep + 1) % GPU_LOSS_READBACK_INTERVAL === 0,
        targets: gpuTargetBatch,
        dropoutMask: gpuDropoutBatch,
        learningRate: activeLearningRate,
        optimizerStep: optimizerStep + 1,
        optimizer: activeOptimizer
      });
      const computeEnd = performance.now();
      optimizerStep++;
      steps++;
      examplesSeen += activeBatchSize;
      totalExamplesSeen += activeBatchSize;
      const averageLoss = result && result.loss !== null && result.loss !== undefined ? Number(result.loss) : NaN;
      if (Number.isFinite(averageLoss)) {
        movingLoss = lossInitialized ? movingLoss * 0.92 + averageLoss * 0.08 : averageLoss;
        lossInitialized = true;
      }
      profilingSelectionMs += selectionEnd - selectionStart;
      profilingExampleMs += computeEnd - selectionEnd;
      profilingBatchMs += computeEnd - batchStart;
      profilingBatches++;

      if (steps % GPU_CHECKPOINT_INTERVAL === 0) {
        await syncWebGPUState();
        postLatestCheckpoint();
      }
      if (stopRequested) {
        await syncWebGPUState();
        gpuBatchInFlight = false;
        finishStop(stopRequestReason);
        return;
      }
      if (steps % EVAL_EVERY === 0) {
        await syncWebGPUState();
        await evaluateAsync();
        if (stopRequested) {
          gpuBatchInFlight = false;
          finishStop(stopRequestReason);
          return;
        }
        if (running && steps % COMPARABLE_EVAL_INTERVAL === 0) {
          evaluateComparableAsync().catch(error => {
            self.postMessage({
              type: "training-warning", stage: "comparable-evaluation", recoverable: true,
              checkpointSaved: postLatestCheckpoint(), steps,
              message: error && error.message ? error.message : String(error)
            });
          });
        }
        gpuBatchInFlight = false;
        if (running) setTimeout(runGPUTrainingBatch, 0);
        return;
      }
      if (activeMaxSteps > 0 && steps - runStartSteps >= activeMaxSteps) {
        await syncWebGPUState();
        gpuBatchInFlight = false;
        finishStop("limit");
        return;
      }
      const now = performance.now();
      if (running && now - lastProgressMessageAt >= PROGRESS_INTERVAL_MS) {
        self.postMessage({type: "progress", ...progressPayload()});
        lastProgressMessageAt = now;
      }
    }
    gpuBatchInFlight = false;
    if (running) setTimeout(runGPUTrainingBatch, 0);
  } catch (error) {
    let restored = false;
    try { restored = await syncWebGPUState(); } catch (_) {}
    if (!restored) restoreLastWebGPUCheckpointMeta();
    const failure = error && error.message ? error.message : String(error);
    if (gpuTrainingBackend) {
      try { await gpuTrainingBackend.dispose(); } catch (_) {}
    }
    gpuTrainingBackend = null;
    activeTrainingBackend = "cpu";
    gpuBatchInFlight = false;
    const checkpointSaved = postLatestCheckpoint();
    self.postMessage({
      type: "training-backend-status", backend: "cpu", fallback: true,
      reason: "webgpu-training-failed", checkpointSaved, steps, message: failure
    });
    if (stopRequested) finishStop(stopRequestReason);
    else if (running) setTimeout(runBatch, 0);
  } finally {
    gpuBatchInFlight = false;
  }
}
function runBatch() {
  if (activeTrainingBackend === "webgpu") { runGPUTrainingBatch(); return; }
  if (!running) return;
  try {
    // A validation callback can schedule the next task exactly at the limit.
    // Check before entering the batch loop so that boundary updates are exact.
    if (activeMaxSteps > 0 && steps - runStartSteps >= activeMaxSteps) {
      stopTraining("limit");
      return;
    }
    if (!trainTargetPositions.length) throw new Error("No assistant-response training targets were found.");

    // Process a small slice of batches before yielding to the worker event queue.
    // This reduces repeated setTimeout scheduling overhead while keeping Stop
    // responsive: the worker checks Stop between batches and yields after 16.
    for (let sliceBatch = 0; sliceBatch < BATCHES_PER_SLICE; sliceBatch++) {
      if (!running) return;
      const batchProfileStart = performance.now();
      let batchLoss = 0;

      const selectionStart = performance.now();
      for (let i = 0; i < activeBatchSize; i++)
        batchPositions[i] = sampleBalancedTrainingPosition();
      const selectionEnd = performance.now();

      const exampleProfileStart = selectionEnd;
      for (let i = 0; i < activeBatchSize; i++)
        batchLoss += trainExample(batchPositions[i]);
      const exampleProfileEnd = performance.now();

      applyOptimizer(activeBatchSize);
      const optimizerProfileEnd = performance.now();
      profilingSelectionMs += selectionEnd - selectionStart;
      profilingExampleMs += exampleProfileEnd - exampleProfileStart;
      profilingOptimizerMs += optimizerProfileEnd - exampleProfileEnd;
      profilingBatchMs += optimizerProfileEnd - batchProfileStart;
      profilingBatches++;

      steps++;
      examplesSeen += activeBatchSize;
      totalExamplesSeen += activeBatchSize;
      const averageLoss = batchLoss / activeBatchSize;
      movingLoss = lossInitialized ? movingLoss * 0.92 + averageLoss * 0.08 : averageLoss;
      lossInitialized = true;

      if (steps % EVAL_EVERY === 0) {
        evaluateAsync().then(() => {
          if (stopRequested) {
            finishStop(stopRequestReason);
            return;
          }
          if (!running) return;
          if (steps % COMPARABLE_EVAL_INTERVAL === 0) {
            evaluateComparableAsync().catch(error => {
              let checkpointSaved = false;
              try { checkpointSaved = postLatestCheckpoint(); } catch (_) {}
              self.postMessage({
                type: "training-warning",
                stage: "comparable-evaluation",
                recoverable: true,
                checkpointSaved,
                steps,
                message: error && error.message ? error.message : String(error)
              });
            });
          }
          if (running) setTimeout(activeTrainingBackend === "webgpu" ? runGPUTrainingBatch : runBatch, 0);
        }).catch(error => {
          evaluationInProgress = false;
          if (stopRequested) {
            finishStop(stopRequestReason);
            return;
          }
          let checkpointSaved = false;
          try { checkpointSaved = postLatestCheckpoint(); } catch (_) {}
          self.postMessage({
            type: "training-warning",
            stage: "validation",
            recoverable: true,
            checkpointSaved,
            steps,
            message: error && error.message ? error.message : String(error)
          });
          if (running) setTimeout(runBatch, 0);
        });
        return;
      }

      if (activeMaxSteps > 0 && steps - runStartSteps >= activeMaxSteps) {
        stopTraining("limit");
        return;
      }

      const now = performance.now();
      if (running && now - lastProgressMessageAt >= PROGRESS_INTERVAL_MS) {
        self.postMessage({type: "progress", ...progressPayload()});
        lastProgressMessageAt = now;
      }
    }

    // Yield once per slice rather than once per individual batch.
    if (running) setTimeout(runBatch, 0);
  } catch (error) {
    let checkpointSaved = false;
    try { checkpointSaved = postLatestCheckpoint(); } catch (_) {}
    running = false;
    self.postMessage({
      type: "error",
      stage: "training-batch",
      checkpointSaved,
      steps,
      message: error && error.message ? error.message : String(error)
    });
  }
}
function finishStop(reason = "manual") {
  running = false;
  stopRequested = false;

  // Preserve and save the exact latest training state. The best family-balanced
  // checkpoint remains separately stored, but never replaces the latest model.
  lastStopRestoreInfo = null;
  postLatestCheckpoint();
  self.postMessage({
    type: "stopped",
    ...progressPayload(),
    restoredBest: false,
    stopReason: reason,
    bestSteps
  });
  if (gpuTrainingBackend) {
    const backend = gpuTrainingBackend;
    gpuTrainingBackend = null;
    activeTrainingBackend = "cpu";
    backend.dispose().catch(() => {});
  }
}
function stopTraining(reason = "manual") {
  if (!running && !evaluationInProgress) return;
  if (evaluationInProgress) {
    stopRequested = true;
    stopRequestReason = reason;
    return;
  }
  if (activeTrainingBackend === "webgpu") {
    // A GPU batch or its next scheduled slice owns the safe-boundary stop.
    // Do not enqueue a second runner: that could overlap two optimizer batches.
    stopRequested = true;
    stopRequestReason = reason;
    return;
  }
  finishStop(reason);
}
function formatMathResult(value) {
  if (!Number.isFinite(value) || Math.abs(value) > Number.MAX_SAFE_INTEGER) return null;
  if (Object.is(value, -0) || value === 0) return "0";
  if (Number.isSafeInteger(value)) return String(value);
  return String(Number(value.toFixed(10)));
}
function solveMathPrompt(prompt) {
  let question = String(prompt || "").toLowerCase().trim().replace(/,/g, "").replace(/[?]/g, "").replace(/[.!]+$/g, "");
  question = question.replace(/^(?:what is|calculate|work out|solve|find)\s+/, "").trim();
  const number = "(-?\\d+(?:\\.\\d+)?)";
  let match = question.match(new RegExp("^" + number + "\\s*(?:%|percent(?:age)?)\\s+of\\s*" + number + "$"));
  if (match) return formatMathResult(Number(match[1]) * Number(match[2]) / 100);
  match = question.match(new RegExp("^add\\s+" + number + "\\s+and\\s+" + number + "$"));
  if (match) return formatMathResult(Number(match[1]) + Number(match[2]));
  match = question.match(new RegExp("^subtract\\s+" + number + "\\s+from\\s+" + number + "$"));
  if (match) return formatMathResult(Number(match[2]) - Number(match[1]));
  match = question.match(new RegExp("^multiply\\s+" + number + "\\s+by\\s+" + number + "$"));
  if (match) return formatMathResult(Number(match[1]) * Number(match[2]));
  match = question.match(new RegExp("^divide\\s+" + number + "\\s+by\\s+" + number + "$"));
  if (match) return Number(match[2]) === 0 ? null : formatMathResult(Number(match[1]) / Number(match[2]));
  question = question.replace(/\bplus\b/g, "+").replace(/\bminus\b/g, "-")
    .replace(/\bmultiplied\s+by\b|\btimes\b/g, "*").replace(/\bdivided\s+by\b/g, "/");
  match = question.match(new RegExp("^" + number + "\\s*([+*/-])\\s*" + number + "$"));
  if (!match) return null;
  const left = Number(match[1]), right = Number(match[3]);
  if (!Number.isFinite(left) || !Number.isFinite(right) || (match[2] === "/" && right === 0)) return null;
  const result = match[2] === "+" ? left + right : match[2] === "-" ? left - right : match[2] === "*" ? left * right : left / right;
  return formatMathResult(result);
}
// Deterministic exact-letter operation: use an algorithm for a task that requires
// copying and sorting a finite character set exactly. This complements the
// statistical language model rather than pretending next-token prediction is
// reliable at character-level permutation.
function solveLetterOrderingPrompt(prompt) {
  const value = String(prompt || "").trim().toLowerCase();
  const asksForOrdering =
    /\b(?:use the alphabet to order|put|sort|arrange)\b/.test(value) &&
    /\b(?:letters|characters)\b/.test(value);
  if (!asksForOrdering) return null;
  const match = value.match(/\b(?:letters|characters)\s*:\s*([a-z](?:[\s,;]+[a-z]){1,25})\s*[.!?]?$/);
  if (!match) return null;
  const letters = match[1].match(/[a-z]/g) || [];
  if (letters.length < 2 || letters.length > 26) return null;
  letters.sort((a, b) => a.charCodeAt(0) - b.charCodeAt(0));
  return letters.join(", ");
}


function detectQuestionType(prompt) {
  const value = String(prompt || "").trim().toLowerCase();
  if (/^(?:hi|hello|hey|hiya|howdy|good morning|good afternoon|good evening)[!.?\s]*$/.test(value)) return {key:"conversation", label:"Conversation"};
  if (/\b(?:sort|arrange|order|alphabeti[sz]e)\b/.test(value) &&
      /\b(?:letters|characters|alphabet)\b/.test(value)) return {key:"letters", label:"Letter sorting"};
  if (/%|\bpercent(?:age)?\b/.test(value)) return {key:"percentage", label:"Percentage"};
  if (/\b(?:convert|conversion)\b|\b(?:cm|mm|km|metres?|meters?|kg|grams?|litres?|liters?)\b.*\b(?:to|into|in)\b/.test(value))
    return {key:"conversion", label:"Unit conversion"};
  if (/\b(?:sequence|next number|next term|pattern)\b/.test(value) && /\d/.test(value))
    return {key:"sequence", label:"Number sequence"};
  if (/\b(?:altogether|in total|in all|left over|remain(?:ing)?|shared equally|each|per person|how many more)\b/.test(value) &&
      (value.match(/-?\d+(?:\.\d+)?/g) || []).length >= 2)
    return {key:"word_problem", label:"Word problem"};
  const hasArithmeticExpression = /-?\d+(?:\.\d+)?\s*(?:[+*/-]|\bplus\b|\bminus\b|\btimes\b|\bmultiplied\s+by\b|\bdivided\s+by\b)\s*-?\d+(?:\.\d+)?/.test(value);
  if (/\b(?:calculate|work out|solve|add|subtract|multiply|divide)\b/.test(value) ||
      hasArithmeticExpression) return {key:"math", label:"Arithmetic"};
  // Users commonly omit trailing punctuation or phrase requests as commands.
  // Route question starters and direct explanation/definition requests to the
  // factual-question path instead of treating them as generic continuations.
  if (/^(?:who|what|when|where|why|how|which)\b/.test(value) ||
      /^(?:explain|define|describe|tell me about)\b/.test(value) ||
      /\b(?:can you|could you|please explain)\b/.test(value))
    return {key:"factual", label:"General question"};
  return {key:"continuation", label:"Text generation"};
}

function solveSequencePrompt(prompt) {
  const value = String(prompt || "").toLowerCase();
  if (!/\b(?:sequence|next number|next term|what comes next|continue the pattern)\b/.test(value)) return null;
  const matches = value.match(/-?\d+(?:\.\d+)?/g) || [];
  if (matches.length < 3 || matches.length > 12) return null;
  const values = matches.map(Number);
  const differences = values.slice(1).map((v, i) => v - values[i]);
  if (differences.every(d => Math.abs(d - differences[0]) < 1e-9))
    return formatMathResult(values[values.length - 1] + differences[0]);
  const ratios = values.slice(1).map((v, i) => values[i] === 0 ? NaN : v / values[i]);
  if (ratios.every(r => Number.isFinite(r) && Math.abs(r - ratios[0]) < 1e-9))
    return formatMathResult(values[values.length - 1] * ratios[0]);
  return null;
}

function solveUnitConversionPrompt(prompt) {
  const value = String(prompt || "").toLowerCase().replace(/,/g, "").trim();
  const match = value.match(/(?:convert\s+)?(-?\d+(?:\.\d+)?)\s*(mm|cm|m|km|mg|g|kg|ml|l|sec(?:ond)?s?|mins?|minutes?|hours?|hr|days?)\s+(?:to|into|in)\s+(mm|cm|m|km|mg|g|kg|ml|l|sec(?:ond)?s?|mins?|minutes?|hours?|hr|days?)\b/);
  if (!match) return null;
  const factors = {
    mm:["length",0.001], cm:["length",0.01], m:["length",1], km:["length",1000],
    mg:["mass",0.001], g:["mass",1], kg:["mass",1000],
    ml:["volume",0.001], l:["volume",1],
    sec:["time",1], second:["time",1], seconds:["time",1],
    min:["time",60], mins:["time",60], minute:["time",60], minutes:["time",60],
    hour:["time",3600], hours:["time",3600], hr:["time",3600],
    day:["time",86400], days:["time",86400]
  };
  const from = factors[match[2]], to = factors[match[3]];
  if (!from || !to || from[0] !== to[0]) return null;
  return formatMathResult(Number(match[1]) * from[1] / to[1]);
}

function solveWordProblemPrompt(prompt) {
  const value = String(prompt || "").toLowerCase();
  const numbers = (value.match(/-?\d+(?:\.\d+)?/g) || []).map(Number);
  if (numbers.length !== 2 || numbers.some(n => !Number.isFinite(n))) return null;
  let result = null;
  if (/\b(?:altogether|in total|in all|combined|together)\b/.test(value))
    result = numbers[0] + numbers[1];
  else if (/\b(?:shared equally|split equally|divided equally|per person|each receive)\b/.test(value))
    result = numbers[1] === 0 ? null : numbers[0] / numbers[1];
  else if (/\b(?:left|remain(?:ing)?|how many more|difference|fewer)\b/.test(value))
    result = numbers[0] - numbers[1];
  else if (/\b(?:each|every|groups? of|times as many)\b/.test(value))
    result = numbers[0] * numbers[1];
  if (result === null) return null;
  return formatMathResult(result);
}

async function generate(prompt, requestedLength, greedy = false, generationId = 0) {
  const intent = detectQuestionType(prompt);
  const encodedInput = encodeText("user: " + String(prompt || "").trim().slice(0, 180).toLowerCase() + "\nsherlock: ");
  const inputTokens = Array.from(encodedInput.data, id => vocabulary[id] || "<unk>");
  let answer = null;
  if (intent.key === "percentage" || intent.key === "math") answer = solveMathPrompt(prompt);
  else if (intent.key === "letters") answer = solveLetterOrderingPrompt(prompt);
  else if (intent.key === "sequence") answer = solveSequencePrompt(prompt);
  else if (intent.key === "conversion") answer = solveUnitConversionPrompt(prompt);
  else if (intent.key === "word_problem") answer = solveWordProblemPrompt(prompt);
  const method = answer !== null ? "specialist solver" :
    (corpusContextIndexReady ? "neural + corpus-learned context" : "neural language model");
  self.postMessage({
    type: "generation-start", id: generationId, intent: intent.label,
    method, inputTokens, inputTokenCount: encodedInput.totalTokens,
    unknownTokens: encodedInput.data.reduce((count, id) => count + (id === UNK_ID ? 1 : 0), 0),
    unknownRate: encodedInput.unknownRate,
    fallbackWordCount: encodedInput.fallbackWords || 0,
    unknownTokenList: (() => { const missing = []; walkEncodedTokens("user: " + String(prompt || "").trim().slice(0, 180).toLowerCase() + "\nsherlock: ", token => { if (!tokenToId.has(token) && !missing.includes(token)) missing.push(token); }); return missing.slice(0, 12); })()
  });
  let diagnostics = null;
  if (answer !== null) {
    diagnostics = {steps: 0, topCandidates: [], confidence: null};
  } else {
    const generated = await generateLanguageModel(prompt, requestedLength, greedy, generationId);
    answer = generated.text;
    diagnostics = generated.diagnostics;
  }
  return {text: answer, intent: intent.label, method, diagnostics};
}

async function generateLanguageModel(prompt, requestedLength, greedy = false, generationId = 0) {
  if (!initialized || vocabularySize <= 3)
    return {text: "Load or restore the neural model first.", diagnostics: {steps: 0, topCandidates: [], confidence: null}};
  const rawPrompt = String(prompt || "").trim().slice(0, 180);
  const modelPrompt = "user: " + rawPrompt.toLowerCase() + "\nsherlock: ";
  const promptEncoded = encodeText(modelPrompt);
  const history = Array.from(promptEncoded.data);
  const generatedStart = history.length;
  const maxLength = Math.max(1, Math.min(160, Number(requestedLength) || 80));
  const adjustedWeights = new Float64Array(vocabularySize);
  let output = "";
  let latestCandidates = [];
  let latestConfidence = null;
  let generationSteps = 0;
  const promptHasNumber = /\d/.test(rawPrompt);
  const promptRequestsPercent = /%|\bpercent(?:age)?\b/i.test(rawPrompt);
  const countWords = () => (output.match(/[a-z]+(?:'[a-z]+)?/gi) || []).length;
  function previousTokenIsWhitespace() {
    return history.length > generatedStart &&
      (history[history.length - 1] === SPACE_ID || history[history.length - 1] === NEWLINE_ID);
  }
  function previousTokenIsPunctuation() {
    const previous = vocabulary[history[history.length - 1]] || "";
    return /^[^a-z0-9\s]+$/i.test(previous);
  }
  function lastGeneratedWord() {
    const reversed = [];
    for (let j = history.length - 1; j >= generatedStart; j--) {
      const token = vocabulary[history[j]] || "";
      if (/^[a-z]+(?:'[a-z]+)?$/i.test(token)) {
        reversed.push(token.toLowerCase());
        continue;
      }
      if (history[j] === SPACE_ID) break;
      if (/^[,;:!?]+$/.test(token)) break;
      break;
    }
    return reversed.reverse().join("");
  }
  function candidateAllowed(tokenId) {
    if (tokenId === NEWLINE_ID) return false;
    const token = vocabulary[tokenId] || "";
    if (!promptHasNumber && /\d/.test(token)) return false;
    if (/^[.!?,;:]{2,}$/.test(token)) return false;
    if (!promptRequestsPercent && /^(?:%|percent|percentage)$/i.test(token)) return false;
    if (/^[)\\]}]+$/.test(token)) return false;
    const words = countWords();
    if (/^[.!?]+$/.test(token) && words < 3) return false;
    if (/^[,;:]+$/.test(token) && (words < 2 || previousTokenIsWhitespace())) return false;
    if (/^[({\\[]+$/.test(token) && words < 3) return false;
    if (tokenId === SPACE_ID && (!output || previousTokenIsWhitespace() || previousTokenIsPunctuation())) return false;
    if (/^[^a-z0-9\\s]+$/i.test(token) &&
        (!output || previousTokenIsWhitespace() || previousTokenIsPunctuation())) return false;

    // Do not emit the same word twice in a row (for example, "you you").
    const lastWord = lastGeneratedWord();
    if (/^[a-z]+(?:'[a-z]+)?$/i.test(token) && token.toLowerCase() === lastWord &&
        history.length > generatedStart && history[history.length - 1] === SPACE_ID) return false;

    // Articles may be followed by a space before the next lexical token.
    // Blocking SPACE here joined adjacent words (for example, "a" + "and" => "aand").
    if (/^(?:a|an|the)$/i.test(lastWord) &&
        /^[,.;!?]+$/.test(token)) return false;
    return true;
  }

  // Penalise repeated recent words more strongly while blocking repeated trigrams.
  // These are inference-time decoding constraints; trained weights are unchanged.
  function candidatePenalty(tokenId) {
    if (tokenId <= EOS_ID) return 1;
    const candidate = (vocabulary[tokenId] || "").toLowerCase();
    // Character fallback must allow repeated letters inside ordinary words,
    // while still retaining the repeated-trigram guard.
    const isCharacterToken = /^[a-z]$/.test(candidate);
    const recentStart = Math.max(generatedStart, history.length - 14);
    let recentWordCount = 0;
    for (let j = recentStart; j < history.length; j++) {
      if (history[j] === tokenId) recentWordCount++;
    }
    if (recentWordCount && !isCharacterToken) return Math.pow(0.35, recentWordCount);
    if (history.length - generatedStart >= 2) {
      const a = history[history.length - 2];
      const b = history[history.length - 1];
      for (let j = generatedStart; j <= history.length - 3; j++) {
        if (history[j] === a && history[j + 1] === b && history[j + 2] === tokenId)
          return 0;
      }
    }
    // Avoid cycling back to the same content word too soon.
    if (!isCharacterToken && /^[a-z]+(?:'[a-z]+)?$/.test(candidate) && recentWordCount > 0) return 0.35;
    return 1;
  }

  for (let i = 0; i < maxLength; i++) {
    for (let slot = 0; slot < CONTEXT; slot++) {
      const sourceIndex = history.length - CONTEXT + slot;
      contextCodes[slot] = sourceIndex >= 0 ? history[sourceIndex] : SPACE_ID;
    }
    forwardContext();
    const rawTopCandidates = [];
    for (let c = 1; c < vocabularySize; c++) {
      if (!candidateAllowed(c) || (c === EOS_ID && countWords() < 3)) continue;
      rawTopCandidates.push({id: c, score: probabilities[c]});
    }
    rawTopCandidates.sort((a, b) => b.score - a.score);
    const rawTotal = rawTopCandidates.reduce((sum, item) => sum + item.score, 0);
    const rawPredictionSnapshot = rawTopCandidates.slice(0, 5).map(item => ({
      token: vocabulary[item.id] || "<unk>",
      probability: rawTotal > 0 ? item.score / rawTotal : 0
    }));
    applyCorpusContextBias(history);

    let chosen = SPACE_ID;
    let rankedCandidates = [];
    if (greedy) {
      let bestProbability = -1;
      for (let c = 1; c < vocabularySize; c++) {
        if (!candidateAllowed(c)) continue;
        if (c === EOS_ID && countWords() < 3) continue;
        const score = probabilities[c] * candidatePenalty(c);
        rankedCandidates.push({id: c, score});
        if (score > bestProbability) {
          bestProbability = score;
          chosen = c;
        }
      }
      rankedCandidates.sort((a, b) => b.score - a.score);
      const scoreTotal = rankedCandidates.reduce((sum, item) => sum + item.score, 0);
      rankedCandidates = rankedCandidates.slice(0, 5).map(item => ({
        token: vocabulary[item.id] || "<unk>",
        probability: scoreTotal > 0 ? item.score / scoreTotal : 0
      }));
    } else {
      const candidates = [];
      let total = 0;
      const inverseTemperature = 1 / 0.85;
      for (let c = 1; c < vocabularySize; c++) {
        if (!candidateAllowed(c)) continue;
        if (c === EOS_ID && countWords() < 3) continue;
        const penalty = candidatePenalty(c);
        if (penalty === 0) continue;
        const weight = Math.pow(Math.max(probabilities[c], 1e-20), inverseTemperature) * penalty;
        if (!(weight > 0) || !Number.isFinite(weight)) continue;
        adjustedWeights[c] = weight;
        total += weight;
        candidates.push(c);
      }
      candidates.sort((a, b) => adjustedWeights[b] - adjustedWeights[a]);
      rankedCandidates = candidates.slice(0, 5).map(id => ({
        token: vocabulary[id] || "<unk>",
        probability: total > 0 ? adjustedWeights[id] / total : 0
      }));
      let nucleusTotal = 0;
      let nucleusCount = 0;
      const nucleusTarget = total * 0.90;
      for (let j = 0; j < candidates.length; j++) {
        nucleusTotal += adjustedWeights[candidates[j]];
        nucleusCount = j + 1;
        if (nucleusTotal >= nucleusTarget) break;
      }
      let pick = randomUnit() * nucleusTotal;
      chosen = candidates[nucleusCount - 1] ?? SPACE_ID;
      for (let j = 0; j < nucleusCount; j++) {
        const id = candidates[j];
        pick -= adjustedWeights[id];
        if (pick <= 0) { chosen = id; break; }
      }
    }
    const chosenToken = vocabulary[chosen] || "";
    const chosenCandidate = rankedCandidates.find(item => item.token === chosenToken);
    latestCandidates = rankedCandidates;
    latestConfidence = chosenCandidate ? chosenCandidate.probability : null;
    generationSteps = i + 1;
    self.postMessage({
      type: "generation-step", id: generationId, step: generationSteps,
      token: chosen === EOS_ID ? "<eos>" : chosenToken,
      partial: output + (chosen === EOS_ID ? "" : chosenToken),
      topCandidates: rankedCandidates, rawTopCandidates: rawPredictionSnapshot,
      confidence: latestConfidence
    });
    if (i % 2 === 1) await new Promise(resolve => setTimeout(resolve, 0));
    if (chosen === EOS_ID) break;
    history.push(chosen);
    output += chosenToken;
    if (/^[.!?]+$/.test(chosenToken) && countWords() >= 5) break;
  }
  let cleanedOutput = output
    .replace(/\s+([,.;!?])/g, "$1")
    .replace(/([,;:!?])(?=\S)/g, "$1 ")
    .replace(/[)\]}]+$/g, "")
    .replace(/\s+/g, " ")
    .trim();

  // A short fragment is not a useful natural-language answer. Do not present
  // punctuation/number noise as if it were a completed response.
  if (!promptHasNumber) {
    cleanedOutput = cleanedOutput
      .replace(/\b\d+\b/g, "")
      .replace(/\bpercent(?:age)?\b/gi, "")
      .replace(/\s+([,.;!?])/g, "$1")
      .replace(/([,;:!?])(?=\S)/g, "$1 ")
      .replace(/\s+/g, " ")
      .trim();
  }
  cleanedOutput = cleanedOutput
    .replace(/([.!?]){2,}/g, "$1")
    .replace(/^[,;:]+|[,;:]+$/g, "")
    .replace(/\s+/g, " ")
    .trim()
    .replace(/(^|[.!?]\s+)([a-z])/g, (match, prefix, letter) => prefix + letter.toUpperCase());
  // Never replace a weak neural result with a canned response. If the model
  // produced no words, expose an empty result instead of punctuation noise.
  return {
    text: /[a-z]/i.test(cleanedOutput) ? cleanedOutput : "",
    diagnostics: {steps: generationSteps, topCandidates: latestCandidates, confidence: latestConfidence}
  };
}
function buildCorpusContextIndex() {
  corpusBigramCounts = new Map();
  corpusTrigramCounts = new Map();
  corpusFourgramCounts = new Map();
  corpusContextIndexReady = false;
  for (let i = 0; i < trainTargetPositions.length; i++) {
    const position = trainTargetPositions[i];
    const start = trainContextStartByPosition[position];
    const previous = position > start ? trainData[position - 1] : SPACE_ID;
    const twoBack = position - 2 >= start ? trainData[position - 2] : SPACE_ID;

    let bigram = corpusBigramCounts.get(previous);
    if (!bigram) {
      bigram = {counts: new Map(), total: 0};
      corpusBigramCounts.set(previous, bigram);
    }
    bigram.counts.set(trainData[position], (bigram.counts.get(trainData[position]) || 0) + 1);
    bigram.total++;

    const key = twoBack + "," + previous;
    let trigram = corpusTrigramCounts.get(key);
    if (!trigram) {
      trigram = {counts: new Map(), total: 0};
      corpusTrigramCounts.set(key, trigram);
    }
    trigram.counts.set(trainData[position], (trigram.counts.get(trainData[position]) || 0) + 1);
    trigram.total++;

    if (position - 3 >= start) {
      const threeBack = trainData[position - 3];
      const fourgramKey = threeBack + "," + twoBack + "," + previous;
      let fourgram = corpusFourgramCounts.get(fourgramKey);
      if (!fourgram) {
        fourgram = {counts: new Map(), total: 0};
        corpusFourgramCounts.set(fourgramKey, fourgram);
      }
      fourgram.counts.set(trainData[position], (fourgram.counts.get(trainData[position]) || 0) + 1);
      fourgram.total++;
    }
  }
  corpusContextIndexReady = trainTargetPositions.length > 0;
}
function applyCorpusContextBias(history) {
  if (!corpusContextIndexReady || !history.length) return;
  const previous = history[history.length - 1];
  const twoBack = history.length > 1 ? history[history.length - 2] : SPACE_ID;
  const threeBack = history.length > 2 ? history[history.length - 3] : SPACE_ID;
  const fourgram = history.length > 2
    ? corpusFourgramCounts.get(threeBack + "," + twoBack + "," + previous)
    : null;
  if (fourgram && fourgram.total >= 2) {
    for (let token = 0; token < vocabularySize; token++) probabilities[token] *= 0.58;
    for (const [token, count] of fourgram.counts)
      probabilities[token] += (count / fourgram.total) * 0.42;
    return;
  }
  const trigram = corpusTrigramCounts.get(twoBack + "," + previous);
  if (trigram && trigram.total >= 2) {
    for (let token = 0; token < vocabularySize; token++) probabilities[token] *= 0.72;
    for (const [token, count] of trigram.counts)
      probabilities[token] += (count / trigram.total) * 0.28;
    return;
  }
  const bigram = corpusBigramCounts.get(previous);
  if (bigram && bigram.total >= 4) {
    for (let token = 0; token < vocabularySize; token++) probabilities[token] *= 0.88;
    for (const [token, count] of bigram.counts)
      probabilities[token] += (count / bigram.total) * 0.12;
  }
}
function setDatasetBuffers(trainBuffer, validationBuffer) {
  const decoder = new TextDecoder("utf-8");
  const trainingText = markAssistantEndTokens(decoder.decode(new Uint8Array(trainBuffer)).toLowerCase());
  const validationText = markAssistantEndTokens(decoder.decode(new Uint8Array(validationBuffer)).toLowerCase());
  buildTokenizer(trainingText);
  const encodedTraining = encodeText(trainingText);
  const encodedValidation = encodeText(validationText);
  trainData = encodedTraining.data;
  validationData = encodedValidation.data;
  const trainingTargets = collectAssistantTrainingTargets(trainingText, trainData.length);
  const validationTargets = collectAssistantTrainingTargets(validationText, validationData.length);
  trainTargetPositions = trainingTargets.positions;
  trainTargetPositionsByFamily = trainingTargets.positionsByFamily;
  trainExamplesByFamily = trainingTargets.examplesByFamily;
  trainExamplesByFamilyAndSubtask = trainExamplesByFamily.map(examples => {
    const grouped = new Map();
    for (const example of examples) {
      const key = example.subtask || "unclassified";
      if (!grouped.has(key)) grouped.set(key, []);
      grouped.get(key).push(example);
    }
    return Array.from(grouped, ([subtask, groupedExamples]) => ({
      subtask, examples: groupedExamples, samplingWeight: Math.sqrt(groupedExamples.length)
    })).sort((a, b) => a.subtask.localeCompare(b.subtask));
  });
  trainContextStartByPosition = trainingTargets.contextStartByPosition;
  validationTargetPositions = validationTargets.positions;
  validationTargetPositionsByFamily = validationTargets.positionsByFamily;
  validationExamplesByFamily = validationTargets.examplesByFamily;
  latestComparableDiagnostics = null;
  validationContextStartByPosition = validationTargets.contextStartByPosition;
  buildCorpusContextIndex();
  trainingUnknownRate = encodedTraining.unknownRate;
  validationUnknownRate = encodedValidation.unknownRate;
  if (trainData.length <= CONTEXT + 10 || validationData.length <= CONTEXT + 10)
    throw new Error("The tokenized training or validation text is too short.");
  if (!trainTargetPositions.length || !validationTargetPositions.length)
    throw new Error("Assistant-response targets were not found. Expected user: and sherlock: turns.");
  activeTrainingFamilyIndices = trainExamplesByFamily[CONVERSATION_FAMILY_INDEX]?.length &&
    validationExamplesByFamily[CONVERSATION_FAMILY_INDEX]?.length
    ? [CONVERSATION_FAMILY_INDEX] : [];
  if (!activeTrainingFamilyIndices.length)
    throw new Error("Conversation-first training requires assistant-response examples in both train and validation splits.");
  return {
    trainTokens: trainData.length,
    validationTokens: validationData.length,
    trainingTargetTokens: trainTargetPositions.length,
    validationTargetTokens: validationTargetPositions.length,
    validationTargetTokensByFamily: validationTargetPositionsByFamily.map(group => group.length),
    balancedTaskFamilies: activeTrainingFamilyIndices.length,
    balancedTargetTokensByFamily: trainTargetPositionsByFamily.map(group => group.length),
    balancedTrainingSubtasksByFamily: trainExamplesByFamilyAndSubtask.map(groups =>
      groups.map(group => ({subtask: group.subtask, examples: group.examples.length}))),
    trainingSamplingPolicy: "conversation-only-sqrt-subtask-uniform-example",
    excludedTrainingFamilies: TASK_FAMILY_NAMES.filter((_, index) => index !== CONVERSATION_FAMILY_INDEX),
    vocabularySize,
    trainingUnknownRate,
    validationUnknownRate
  };
}


let streamingDatasetState = null;

function createStreamingSplitState() {
  return {
    tokenCount: 0, tokenOffset: 0, tokens: null, contextStarts: null, unknownTokens: 0,
    rawTokenCounts: new Map(),
    targetPositions: [], targetPositionsByFamily: TASK_FAMILY_NAMES.map(() => []),
    examplesByFamily: TASK_FAMILY_NAMES.map(() => [])
  };
}

function beginStreamingDataset() {
  streamingDatasetState = {
    phase: "count",
    train: createStreamingSplitState(),
    validation: createStreamingSplitState()
  };
}

function decodeConversationRecords(buffer) {
  const text = new TextDecoder("utf-8", {fatal: true}).decode(new Uint8Array(buffer)).replace(/\r\n?/g, "\n");
  if (!text) return [];
  const pieces = text.split(/(\n{2,})/);
  const records = [];
  for (let index = 0; index < pieces.length; index += 2) {
    const record = pieces[index].replace(/^\n+|\n+$/g, "");
    const separator = pieces[index + 1] || "";
    if (record) records.push({text: record, separator});
  }
  return records;
}

function markStreamedConversationRecord(record, isFinalRecord, isLastRecordOfShard) {
  let separator = record.separator;
  if (isLastRecordOfShard && !isFinalRecord) separator += "\n\n";
  if (isFinalRecord)
    return markAssistantEndTokens(record.text.toLowerCase() + separator);
  const beforeEndOfSeparator = separator.slice(0, -1);
  const finalSeparatorCharacter = separator.slice(-1);
  return markAssistantEndTokens(record.text.toLowerCase() + beforeEndOfSeparator) + finalSeparatorCharacter;
}

function countStreamingBlock(split, buffer, finalBlock, lastBlockOfShard) {
  if (!streamingDatasetState || streamingDatasetState.phase !== "count")
    throw new Error("Streaming tokenizer is not in its counting phase.");
  if (split !== "train" && split !== "validation") throw new Error("Unknown streamed dataset split.");
  const target = streamingDatasetState[split];
  const records = decodeConversationRecords(buffer);
  for (let index = 0; index < records.length; index++) {
    const marked = markStreamedConversationRecord(
      records[index],
      !!finalBlock && index === records.length - 1,
      !!lastBlockOfShard && index === records.length - 1
    );
    walkTokens(marked, token => {
      target.rawTokenCounts.set(token, (target.rawTokenCounts.get(token) || 0) + 1);
    });
  }
  return records.length;
}

function finishStreamingTokenCount() {
  if (!streamingDatasetState || streamingDatasetState.phase !== "count")
    throw new Error("Streaming tokenizer count phase is not active.");
  // Build vocabulary from training frequencies, then count the exact encoded
  // stream for each split. Unknown words expand to character tokens in
  // walkEncodedTokens(), so raw word-token counts are not safe array sizes.
  buildTokenizerFromCounts(streamingDatasetState.train.rawTokenCounts);
  for (const split of ["train", "validation"]) {
    const target = streamingDatasetState[split];
    let encodedTokenCount = 0;
    for (const [token, count] of target.rawTokenCounts) {
      // Use the exact production tokenizer for sizing. This keeps capacity
      // calculation aligned with future changes to OOV expansion rules.
      const encodedPerOccurrence = walkEncodedTokens(token, () => {}).totalTokens;
      encodedTokenCount += encodedPerOccurrence * count;
    }
    target.rawTokenCounts.clear();
    target.tokenCount = encodedTokenCount;
    target.tokens = new Uint16Array(target.tokenCount);
    target.contextStarts = new Uint32Array(target.tokenCount);
  }
  streamingDatasetState.phase = "encode";
  return {
    vocabularySize,
    trainTokens: streamingDatasetState.train.tokenCount,
    validationTokens: streamingDatasetState.validation.tokenCount
  };
}

function appendStreamingBlock(split, buffer, finalBlock, lastBlockOfShard) {
  if (!streamingDatasetState || streamingDatasetState.phase !== "encode")
    throw new Error("Streaming dataset is not in its encoding phase.");
  if (split !== "train" && split !== "validation") throw new Error("Unknown streamed dataset split.");
  const target = streamingDatasetState[split];
  const records = decodeConversationRecords(buffer);
  for (let index = 0; index < records.length; index++) {
    const isFinalRecord = !!finalBlock && index === records.length - 1;
    const marked = markStreamedConversationRecord(
      records[index],
      isFinalRecord,
      !!lastBlockOfShard && index === records.length - 1
    );
    const encoded = encodeText(marked);
    // The legacy corpus closes each non-final response range immediately before
    // the final newline that introduces the next user turn.
    const targetText = isFinalRecord ? marked : marked.slice(0, -1);
    const targetTokenCount = encoded.data.length - (isFinalRecord ? 0 : 1);
    const targets = collectAssistantTrainingTargets(targetText, targetTokenCount);
    const offset = target.tokenOffset;
    const requiredLength = offset + encoded.data.length;
    // The count pass is an allocation estimate, not a reason to abort a valid
    // corpus. Grow geometrically if a tokenizer edge case makes the estimate
    // smaller than the encoder output; context offsets grow in lockstep.
    if (requiredLength > target.tokens.length) {
      let capacity = Math.max(16, target.tokens.length || 0);
      while (capacity < requiredLength) capacity = Math.max(requiredLength, capacity * 2);
      const expandedTokens = new Uint16Array(capacity);
      expandedTokens.set(target.tokens);
      target.tokens = expandedTokens;
      const expandedContextStarts = new Uint32Array(capacity);
      expandedContextStarts.set(target.contextStarts);
      target.contextStarts = expandedContextStarts;
    }
    target.tokens.set(encoded.data, offset);
    target.tokenOffset = requiredLength;
    target.unknownTokens += encoded.unknownTokens;
    for (const position of targets.positions) {
      target.targetPositions.push(offset + position);
      target.contextStarts[offset + position] = offset + targets.contextStartByPosition[position];
    }
    for (let family = 0; family < TASK_FAMILY_NAMES.length; family++) {
      for (const position of targets.positionsByFamily[family])
        target.targetPositionsByFamily[family].push(offset + position);
      for (const example of targets.examplesByFamily[family]) {
        target.examplesByFamily[family].push({
          ...example,
          contextStart: offset + example.contextStart,
          positions: Uint32Array.from(example.positions, position => offset + position)
        });
      }
    }
  }
  return {records: records.length, tokens: target.tokenOffset};
}

function finishStreamingDataset() {
  if (!streamingDatasetState || streamingDatasetState.phase !== "encode")
    throw new Error("Streaming dataset encoding phase is not active.");
  const state = streamingDatasetState;
  const tokenCountCorrections = {};
  for (const split of ["train", "validation"]) {
    const target = state[split];
    tokenCountCorrections[split] = {
      estimated: target.tokenCount,
      actual: target.tokenOffset,
      delta: target.tokenOffset - target.tokenCount
    };
    // Trim unused estimate capacity, or retain the expanded buffer at its
    // exact written length. The training arrays always expose only real tokens.
    if (target.tokenOffset !== target.tokens.length)
      target.tokens = target.tokens.slice(0, target.tokenOffset);
    if (target.tokenOffset !== target.contextStarts.length)
      target.contextStarts = target.contextStarts.slice(0, target.tokenOffset);
    target.tokenCount = target.tokenOffset;
  }
  trainData = state.train.tokens;
  validationData = state.validation.tokens;
  trainContextStartByPosition = state.train.contextStarts;
  validationContextStartByPosition = state.validation.contextStarts;
  trainTargetPositions = Uint32Array.from(state.train.targetPositions);
  trainTargetPositionsByFamily = state.train.targetPositionsByFamily.map(group => Uint32Array.from(group));
  trainExamplesByFamily = state.train.examplesByFamily;
  validationTargetPositions = Uint32Array.from(state.validation.targetPositions);
  validationTargetPositionsByFamily = state.validation.targetPositionsByFamily.map(group => Uint32Array.from(group));
  validationExamplesByFamily = state.validation.examplesByFamily;
  trainExamplesByFamilyAndSubtask = trainExamplesByFamily.map(examples => {
    const grouped = new Map();
    for (const example of examples) {
      const key = example.subtask || "unclassified";
      if (!grouped.has(key)) grouped.set(key, []);
      grouped.get(key).push(example);
    }
    return Array.from(grouped, ([subtask, groupedExamples]) => ({
      subtask, examples: groupedExamples, samplingWeight: Math.sqrt(groupedExamples.length)
    })).sort((a, b) => a.subtask.localeCompare(b.subtask));
  });
  trainingUnknownRate = state.train.tokenCount ? state.train.unknownTokens * 100 / state.train.tokenCount : 0;
  validationUnknownRate = state.validation.tokenCount ? state.validation.unknownTokens * 100 / state.validation.tokenCount : 0;
  latestComparableDiagnostics = null;
  buildCorpusContextIndex();
  if (trainData.length <= CONTEXT + 10 || validationData.length <= CONTEXT + 10)
    throw new Error("The streamed training or validation text is too short.");
  if (!trainTargetPositions.length || !validationTargetPositions.length)
    throw new Error("Assistant-response targets were not found in the streamed dataset.");
  activeTrainingFamilyIndices = trainExamplesByFamily[CONVERSATION_FAMILY_INDEX]?.length &&
    validationExamplesByFamily[CONVERSATION_FAMILY_INDEX]?.length
    ? [CONVERSATION_FAMILY_INDEX] : [];
  if (!activeTrainingFamilyIndices.length)
    throw new Error("Conversation-first training requires assistant-response examples in both train and validation splits.");
  const dataInfo = {
    trainTokens: trainData.length,
    validationTokens: validationData.length,
    trainingTargetTokens: trainTargetPositions.length,
    validationTargetTokens: validationTargetPositions.length,
    validationTargetTokensByFamily: validationTargetPositionsByFamily.map(group => group.length),
    balancedTaskFamilies: activeTrainingFamilyIndices.length,
    balancedTargetTokensByFamily: trainTargetPositionsByFamily.map(group => group.length),
    balancedTrainingSubtasksByFamily: trainExamplesByFamilyAndSubtask.map(groups =>
      groups.map(group => ({subtask: group.subtask, examples: group.examples.length}))),
    trainingSamplingPolicy: "conversation-only-sqrt-subtask-uniform-example",
    excludedTrainingFamilies: TASK_FAMILY_NAMES.filter((_, index) => index !== CONVERSATION_FAMILY_INDEX),
    tokenCountCorrections,
    vocabularySize,
    trainingUnknownRate,
    validationUnknownRate
  };
  streamingDatasetState = null;
  return dataInfo;
}

self.addEventListener("message", async event => {
  const message = event.data || {};
  try {
    if (message.type === "probe-webgpu") {
      let status = {available: false, compute: false, reason: "probe-module-unavailable"};
      if (self.SherlockWebGPUProbe && typeof self.SherlockWebGPUProbe.probe === "function") {
        status = await self.SherlockWebGPUProbe.probe();
      }
      self.postMessage({type: "webgpu-status", ...status});
    } else if (message.type === "stream-init-start") {
      if (running) throw new Error("Stop training before replacing the dataset.");
      beginStreamingDataset();
      self.postMessage({type: "stream-started", id: message.id});
    } else if (message.type === "stream-count-chunk") {
      const records = countStreamingBlock(message.split, message.buffer, message.finalBlock, message.lastBlockOfShard);
      self.postMessage({type: "stream-block-accepted", id: message.id, phase: "count", records});
    } else if (message.type === "stream-count-finish") {
      const info = finishStreamingTokenCount();
      self.postMessage({type: "stream-tokenizer-ready", id: message.id, ...info});
    } else if (message.type === "stream-encode-chunk") {
      const info = appendStreamingBlock(message.split, message.buffer, message.finalBlock, message.lastBlockOfShard);
      self.postMessage({type: "stream-block-accepted", id: message.id, phase: "encode", ...info});
    } else if (message.type === "stream-encode-finish") {
      const dataInfo = finishStreamingDataset();
      if (message.initializeModel) {
        randomState = 0x5A17C0DE;
        initialiseParameters();
        initialized = true;
        self.postMessage({type: "ready", id: message.id, parameters: PARAMS, ...dataInfo});
      } else if (message.resetModel) {
        activeOptimizer = message.optimizer === "adam" ? "adam" : "adamw";
        randomState = 0x5A17C0DE;
        initialiseParameters();
        initialized = true;
        self.postMessage({type: "reset-ready", id: message.id, optimizer: activeOptimizer, parameters: PARAMS, ...dataInfo});
      } else {
        self.postMessage({type: "data-ready", id: message.id, ...dataInfo});
      }
    } else if (message.type === "init") {
      const dataInfo = setDatasetBuffers(message.trainBuffer, message.validationBuffer);
      randomState = 0x5A17C0DE;
      initialiseParameters();
      initialized = true;
      self.postMessage({type: "ready", parameters: PARAMS, ...dataInfo});
    } else if (message.type === "load-model") {
      if (message.batchSize !== undefined && Number(message.batchSize) !== DEFAULT_BATCH_SIZE)
        throw new Error("Saved checkpoint batch size does not match the worker's 32-token configuration.");
      const restoredOptimizer = message.optimizer === "adamw" ? "adamw" : "adam";
      const expectedWeightDecay = restoredOptimizer === "adamw" ? ADAMW_WEIGHT_DECAY : 0;
      if (message.weightDecay !== undefined && Number(message.weightDecay) !== expectedWeightDecay)
        throw new Error("Saved checkpoint weight decay does not match the selected optimizer configuration.");
      activeOptimizer = restoredOptimizer;
      activeLearningRate = parseLearningRate(message.learningRate, "Saved checkpoint learning rate");
      activeBatchSize = DEFAULT_BATCH_SIZE;
      activeMaxSteps = PERMANENT_MAX_STEPS;
      const restoredState = new Float32Array(message.modelBuffer);
      if (restoredState.length !== PARAMS * 3 || Number(message.parameterCount) !== PARAMS)
        throw new Error("The saved word-token training state does not match this model version.");
      parameters = restoredState.slice(0, PARAMS);
      refreshEmbeddingRowViews();
      firstMoment.set(restoredState.subarray(PARAMS, PARAMS * 2));
      secondMoment.set(restoredState.subarray(PARAMS * 2, PARAMS * 3));
      gradients.fill(0);
      bestParameters = new Float32Array(parameters);
      bestFirstMoment.set(firstMoment);
      bestSecondMoment.set(secondMoment);
      bestOptimizerStep = Math.max(0, Math.floor(Number(message.optimizerStep) || 0));
      bestRandomState = (Number(message.randomState) >>> 0) || 0x5A17C0DE;
      bestSteps = Math.max(0, Number(message.bestCheckpointSteps ?? message.steps) || 0);
      bestCheckpointStepsSent = bestSteps;
      bestMacroValidationLoss = message.bestMacroValidationLoss !== null &&
        message.bestMacroValidationLoss !== undefined &&
        Number.isFinite(Number(message.bestMacroValidationLoss))
        ? Number(message.bestMacroValidationLoss) : Infinity;
      hasPersistedBestCheckpoint = message.hasSavedBestCheckpoint === true;
      validationChecksWithoutImprovement = Math.max(0, Math.floor(Number(message.validationChecksWithoutImprovement) || 0));
      adaptiveLearningRateReductions = Math.max(0, Math.floor(Number(message.adaptiveLearningRateReductions) || 0));
      bestExamples = Math.max(0, Number(message.examples) || 0);
      bestMovingLoss = Math.max(0, Number(message.loss) || 0);
      bestAccuracy = Number.isFinite(Number(message.bestAccuracy)) ? Number(message.bestAccuracy) :
        (Number.isFinite(Number(message.accuracy)) ? Number(message.accuracy) : -1);
      latestAccuracy = Number.isFinite(Number(message.accuracy)) ? Number(message.accuracy) : null;
      latestValidationLoss = message.validationLoss !== null && message.validationLoss !== undefined && Number.isFinite(Number(message.validationLoss))
        ? Number(message.validationLoss) : null;
      bestValidationLoss = message.bestValidationLoss !== null && message.bestValidationLoss !== undefined && Number.isFinite(Number(message.bestValidationLoss))
        ? Number(message.bestValidationLoss) : (latestValidationLoss === null ? Infinity : latestValidationLoss);
      latestPerplexity = message.perplexity !== null && message.perplexity !== undefined && Number.isFinite(Number(message.perplexity))
        ? Number(message.perplexity) : null;
      evaluationCount = Math.max(0, Number(message.evaluations) || 0);
      validationSamples = Math.max(0, Number(message.validationSamples) || 0);
      steps = Math.max(0, Number(message.steps) || 0);
      examplesSeen = Math.max(0, Number(message.examples) || 0);
      totalExamplesSeen = Math.max(examplesSeen, Number(message.totalExamples) || examplesSeen);
      optimizerStep = Math.max(0, Math.floor(Number(message.optimizerStep) || 0));
      randomState = (Number(message.randomState) >>> 0) || 0x5A17C0DE;
      movingLoss = Math.max(0, Number(message.loss) || 0);
      lossInitialized = movingLoss > 0;
      initialized = true;
      self.postMessage({
        type: "model-loaded",
        optimizer: activeOptimizer,
        parameters: PARAMS,
        accuracy: latestAccuracy,
        bestAccuracy,
        validationLoss: latestValidationLoss,
        bestValidationLoss: Number.isFinite(bestValidationLoss) ? bestValidationLoss : null,
        perplexity: latestPerplexity,
        evaluations: evaluationCount,
        validationSamples,
        steps,
        bestMacroValidationLoss: Number.isFinite(bestMacroValidationLoss) ? bestMacroValidationLoss : null,
        bestCheckpointSteps: bestSteps,
        examples: examplesSeen,
        totalExamples: totalExamplesSeen,
        trainingTargetTokens: trainTargetPositions.length,
        loss: lossInitialized ? movingLoss : null,
        learningRate: activeLearningRate,
        batchSize: activeBatchSize,
        maxSteps: activeMaxSteps,
        fullTrainingState: Number(message.checkpointVersion) >= 9
      });
    } else if (message.type === "set-data") {
      const dataInfo = setDatasetBuffers(message.trainBuffer, message.validationBuffer);
      self.postMessage({type: "data-ready", ...dataInfo});
    } else if (message.type === "reset-for-dataset") {
      if (running) throw new Error("Stop training before resetting the model.");
      const dataInfo = setDatasetBuffers(message.trainBuffer, message.validationBuffer);
      activeOptimizer = message.optimizer === "adam" ? "adam" : "adamw";
      randomState = 0x5A17C0DE;
      initialiseParameters();
      initialized = true;
      self.postMessage({
        type: "reset-ready",
        optimizer: activeOptimizer,
        parameters: PARAMS,
        ...dataInfo
      });
    } else if (message.type === "run-individual-example-loss-audit") {
      evaluateIndividualExampleLossAudit();
    } else if (message.type === "diagnose-unknown-tokens") {
      const report = diagnoseUnknownTokens(message.trainBuffer, message.validationBuffer);
      self.postMessage({type: "unknown-token-diagnosis", id: message.id, ...report});
    } else if (message.type === "start") {
      if (!initialized) throw new Error("Load or restore the neural model first.");
      const requestedBackend = message.backend === "cpu" ? "cpu" : "webgpu";
      const requestedOptimizer = message.optimizer === "adamw" || (message.optimizer == null && activeOptimizer === "adamw") ? "adamw" : "adam";
      const requestedLearningRate = parseLearningRate(message.learningRate, "Requested learning rate");
      activeLearningRate = requestedLearningRate;
      detailedProfiling = message.detailedProfiling === true;
      profileForwardMs = profileOutputMs = profileBackpropMs = profileEmbeddingMs = 0;
      detailedProfileExamples = 0;
      activeBatchSize = DEFAULT_BATCH_SIZE;
      const requestedMaxSteps = Math.floor(Number(message.maxSteps));
      activeMaxSteps = Number.isSafeInteger(requestedMaxSteps) && requestedMaxSteps > 0
        ? Math.min(requestedMaxSteps, 10000000) : PERMANENT_MAX_STEPS;
      const optimizerChanged = requestedOptimizer !== activeOptimizer;
      if (optimizerChanged) {
        activeOptimizer = requestedOptimizer;
        randomState = 0x5A17C0DE;
        initialiseParameters();
      }
      if (!trainData || !validationData) throw new Error("Load the training and validation datasets before training.");
      if (!running) {
        if (gpuTrainingBackend) {
          try { await gpuTrainingBackend.dispose(); } catch (_) {}
          gpuTrainingBackend = null;
        }
        activeTrainingBackend = "cpu";
        gpuSyncedMeta = null;
        let backendStatus = {available: false, backend: "cpu", reason: "cpu-selected"};
        if (requestedBackend === "webgpu") {
          const Backend = self.SherlockWebGPUTrainingBackend && self.SherlockWebGPUTrainingBackend.WebGPUTrainingBackend;
          if (typeof Backend === "function") {
            gpuTrainingBackend = new Backend({batchSize: activeBatchSize, vocabularySize});
            backendStatus = await gpuTrainingBackend.initialize({parameters, firstMoment, secondMoment});
            if (backendStatus.available) {
              let parity;
              try {
                parity = typeof gpuTrainingBackend.verifyParity === "function"
                  ? await gpuTrainingBackend.verifyParity({
                      learningRate: activeLearningRate,
                      optimizerStep: optimizerStep + 1,
                      optimizer: activeOptimizer,
                      tolerance: 0.0001
                    })
                  : {passed: false, reason: "parity-test-unavailable"};
              } catch (error) {
                parity = {
                  passed: false,
                  reason: "parity-test-failed",
                  message: error && error.message ? error.message : String(error)
                };
              }
              backendStatus.parity = parity;
              if (parity.passed) {
                activeTrainingBackend = "webgpu";
              } else {
                backendStatus.available = false;
                backendStatus.reason = parity.reason || "numeric-parity-failed";
              }
            }
            if (backendStatus.available) {
              gpuSyncedMeta = {
                steps, examplesSeen, optimizerStep, randomState: randomState >>> 0,
                movingLoss, lossInitialized
              };
            } else {
              try { await gpuTrainingBackend.dispose(); } catch (_) {}
              gpuTrainingBackend = null;
            }
          } else {
            backendStatus = {available: false, backend: "cpu", reason: "webgpu-module-unavailable"};
          }
        }
        self.postMessage({
          type: "training-backend-status",
          backend: activeTrainingBackend,
          fallback: requestedBackend === "webgpu" && activeTrainingBackend !== "webgpu",
          reason: backendStatus.reason || null,
          message: backendStatus.message || (backendStatus.parity && backendStatus.parity.message) || null,
          parityVerified: Boolean(backendStatus.parity && backendStatus.parity.passed)
        });
        runStartSteps = steps;
        running = true;
        lastProgressMessageAt = -Infinity;
        lastNetworkSnapshotAt = -Infinity;
        reportAt = performance.now();
        reportExamples = examplesSeen;
        lastReportedSpeed = 0;
        self.postMessage({
          type: "started",
          optimizer: activeOptimizer,
          learningRate: activeLearningRate,
          batchSize: activeBatchSize,
          maxSteps: activeMaxSteps,
          runSteps: 0,
          backend: activeTrainingBackend,
          reset: optimizerChanged
        });
        stopRequested = false;
        stopRequestReason = "manual";
        lastStopRestoreInfo = null;
        // Complete the lightweight token validation, then begin optimizer updates.
        // The expensive task-family comparison runs at the reduced 2,500-update
        // interval instead of blocking the first training batch.
        evaluateAsync().then(async () => {
          if (stopRequested) {
            if (activeTrainingBackend === "webgpu") {
              try { await syncWebGPUState(); } catch (_) { restoreLastWebGPUCheckpointMeta(); }
            }
            finishStop(stopRequestReason);
            return;
          }
          if (running) setTimeout(activeTrainingBackend === "webgpu" ? runGPUTrainingBatch : runBatch, 0);
        }).catch(error => {
          running = false;
          if (gpuTrainingBackend) {
            gpuTrainingBackend.dispose().catch(() => {});
            gpuTrainingBackend = null;
          }
          activeTrainingBackend = "cpu";
          self.postMessage({type: "error", message: error && error.message ? error.message : String(error)});
        });
      }
    } else if (message.type === "stop") {
      stopTraining();
    } else if (message.type === "evaluate-math") {
      if (!initialized || vocabularySize <= 3) throw new Error("Load the training data before running the GSM8K benchmark.");
      const decoder = new TextDecoder("utf-8");
      const result = evaluateMathText(decoder.decode(message.mathBuffer).toLowerCase());
      self.postMessage({
        type: "math-evaluation",
        id: message.id,
        ...result,
        problems: Math.max(0, Number(message.problems) || 0),
        steps,
        examples: examplesSeen,
        totalExamples: totalExamplesSeen
      });
    } else if (message.type === "generate") {
      const savedRandomState = randomState;
      try {
        const requestedSeed = Number(message.seed);
        if (Number.isFinite(requestedSeed) && requestedSeed >= 0)
          randomState = (requestedSeed >>> 0) || 0x5A17C0DE;
        const result = await generate(message.prompt, message.length, !!message.greedy, message.id);
        self.postMessage({type: "generated", id: message.id, ...result});
      } finally {
        randomState = savedRandomState;
      }
    }
  } catch (error) {
    // A rejected auxiliary request must not change the training lifecycle.
    // The training loop owns its own fatal-error handling and checkpoint path.
    // In particular, a failed probe, audit, or dataset-replacement request must
    // not silently stop an otherwise healthy optimizer run.
    self.postMessage({
      type: message.type === "diagnose-unknown-tokens" ? "unknown-token-diagnosis-error" : "error",
      id: message.id,
      message: error && error.message ? error.message : String(error)
    });
  }
});