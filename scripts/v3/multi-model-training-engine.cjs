"use strict";
const crypto = require("node:crypto");

const SUPPORTED_MODEL_COUNTS = new Set([4, 8]);
const DEFAULT_MODELS_PER_CATEGORY = 4;
const DEFAULT_MAX_PARALLEL_MODELS = 1;

function fail(message) { throw new Error("[Sherlock V3] " + message); }
function stableSeed(categoryId, round, modelIndex, baseSeed) {
  const input = [baseSeed, categoryId, round, modelIndex].join(":");
  return crypto.createHash("sha256").update(input).digest().readUInt32LE(0) || 1;
}
function validateDatasetRef(ref, label) {
  if (!ref || typeof ref !== "object") fail(label + " dataset reference is missing.");
  for (const field of ["datasetId", "revision", "split", "uri"]) {
    if (typeof ref[field] !== "string" || !ref[field].trim()) fail(label + " dataset reference requires " + field + ".");
  }
}
function validateCatalog(catalog) {
  if (!catalog || catalog.schema !== "sherlock-v3-category-catalog" || catalog.schemaVersion !== 1) fail("Unsupported V3 category catalog schema.");
  if (!catalog.categories || typeof catalog.categories !== "object" || !Object.keys(catalog.categories).length) fail("The V3 catalog must define categories.");
  for (const [id, category] of Object.entries(catalog.categories)) {
    if (!/^[a-z][a-z0-9_]*$/.test(id)) fail("Invalid category ID: " + id);
    if (!category || !["ready", "candidate"].includes(category.status)) fail(id + " must be marked ready or candidate.");
    if (category.status !== "ready") continue;
    validateDatasetRef(category.train, id + " train");
    validateDatasetRef(category.validation, id + " validation");
    if (category.train.datasetId !== category.validation.datasetId) fail(id + " train and validation must belong to the same dataset bundle.");
    if (category.train.uri === category.validation.uri || category.train.split === category.validation.split) fail(id + " train and validation references must be distinct.");
    if (!category.datasetRevision || category.train.revision !== category.validation.revision || category.train.revision !== category.datasetRevision) fail(id + " train/validation revisions must match the immutable datasetRevision.");
    if (category.test) {
      validateDatasetRef(category.test, id + " test");
      if (category.test.datasetId !== category.train.datasetId || category.test.revision !== category.datasetRevision || category.test.split === category.train.split || category.test.split === category.validation.split) fail(id + " test split must remain isolated in the same immutable dataset bundle.");
    }
  }
  return catalog;
}
function assertSharedCompatibility(catalog) {
  for (const field of ["modelCompatibilityId", "tokenizerFingerprint", "baseCheckpointRef"]) {
    if (typeof catalog[field] !== "string" || !catalog[field].trim() || catalog[field].startsWith("pending-")) fail("A valid shared " + field + " is required.");
  }
}
function buildModelRoster(catalog, options = {}) {
  validateCatalog(catalog);
  assertSharedCompatibility(catalog);
  const count = options.modelsPerCategory ?? DEFAULT_MODELS_PER_CATEGORY;
  if (!SUPPORTED_MODEL_COUNTS.has(count)) fail("modelsPerCategory must be 4 or 8.");
  const round = options.round ?? 1, baseSeed = options.baseSeed ?? 20261221;
  if (!Number.isInteger(round) || round < 1) fail("round must be a positive integer.");
  if (!Number.isInteger(baseSeed) || baseSeed < 0) fail("baseSeed must be a non-negative integer.");
  const roster = [];
  for (const [categoryId, category] of Object.entries(catalog.categories)) {
    if (category.status !== "ready") continue;
    for (let i = 1; i <= count; i++) {
      const modelId = categoryId + "-r" + round + "-m" + String(i).padStart(2, "0");
      roster.push({
        categoryId, categoryName: category.name, modelId, modelIndex: i, round,
        seed: stableSeed(categoryId, round, i, baseSeed),
        datasetRevision: category.datasetRevision,
        modelCompatibilityId: catalog.modelCompatibilityId,
        tokenizerFingerprint: catalog.tokenizerFingerprint,
        baseCheckpointRef: catalog.baseCheckpointRef
      });
    }
  }
  if (!roster.length) fail("No categories are ready. Build and validate the V3 datasets first.");
  return roster;
}
function validateMetrics(metrics, modelId) {
  if (!metrics || !Number.isFinite(metrics.loss) || metrics.loss < 0) fail(modelId + " returned invalid validation loss.");
  if (metrics.accuracy !== null && metrics.accuracy !== undefined && (!Number.isFinite(metrics.accuracy) || metrics.accuracy < 0 || metrics.accuracy > 1)) fail(modelId + " returned invalid validation accuracy.");
  if (!Number.isInteger(metrics.examples) || metrics.examples < 1) fail(modelId + " must evaluate held-out examples.");
  return {loss: metrics.loss, accuracy: metrics.accuracy ?? null, examples: metrics.examples};
}
function isBetter(a, b) {
  if (!b) return true;
  if (a.validation.loss !== b.validation.loss) return a.validation.loss < b.validation.loss;
  if (a.validation.accuracy == null) return false;
  if (b.validation.accuracy == null) return true;
  return a.validation.accuracy > b.validation.accuracy;
}
function selectBestPerCategory(results) {
  const best = {};
  for (const result of results) if (isBetter(result, best[result.categoryId])) best[result.categoryId] = result;
  return Object.fromEntries(Object.entries(best).map(([id, r]) => [id, {
    modelId: r.modelId, checkpoint: r.checkpoint, validation: r.validation, datasetRevision: r.datasetRevision
  }]));
}
async function runWithConcurrency(items, concurrency, task) {
  const results = new Array(items.length); let next = 0;
  async function worker() {
    while (true) {
      const index = next++;
      if (index >= items.length) return;
      results[index] = await task(items[index]);
    }
  }
  await Promise.all(Array.from({length: Math.min(concurrency, items.length)}, worker));
  return results;
}
async function runTrainingRound(options) {
  const {catalog, createModel, modelsPerCategory = DEFAULT_MODELS_PER_CATEGORY, round = 1,
    baseSeed = 20261221, maxSteps = 500, maxParallelModels = DEFAULT_MAX_PARALLEL_MODELS, signal} = options || {};
  validateCatalog(catalog); assertSharedCompatibility(catalog);
  if (typeof createModel !== "function") fail("createModel adapter factory is required.");
  if (!Number.isInteger(maxSteps) || maxSteps < 1) fail("maxSteps must be positive.");
  if (!Number.isInteger(maxParallelModels) || maxParallelModels < 1 || maxParallelModels > 4) fail("maxParallelModels must be between 1 and 4.");
  if (signal?.aborted) fail("Training round cancelled before start.");
  const roster = buildModelRoster(catalog, {modelsPerCategory, round, baseSeed});
  const results = await runWithConcurrency(roster, maxParallelModels, async spec => {
    if (signal?.aborted) fail("Training round cancelled.");
    const category = catalog.categories[spec.categoryId];
    const model = await createModel(spec);
    for (const method of ["train", "evaluate", "saveCheckpoint"]) if (typeof model?.[method] !== "function") fail(spec.modelId + " adapter must implement " + method + "().");
    const trained = await model.train({categoryId: spec.categoryId, dataset: category.train, maxSteps, seed: spec.seed, signal});
    if (!trained || !Number.isInteger(trained.steps) || trained.steps < 1 || trained.steps > maxSteps) fail(spec.modelId + " returned invalid training steps.");
    if (signal?.aborted) fail("Training round cancelled before validation.");
    const validation = validateMetrics(await model.evaluate({categoryId: spec.categoryId, dataset: category.validation, signal}), spec.modelId);
    const metadata = {
      schema: "sherlock-v3-category-checkpoint", schemaVersion: 1,
      modelId: spec.modelId, categoryId: spec.categoryId, round, modelIndex: spec.modelIndex,
      seed: spec.seed, steps: trained.steps, datasetRevision: spec.datasetRevision,
      modelCompatibilityId: spec.modelCompatibilityId, tokenizerFingerprint: spec.tokenizerFingerprint,
      baseCheckpointRef: spec.baseCheckpointRef, validation
    };
    const checkpoint = await model.saveCheckpoint({metadata});
    if (!checkpoint || typeof checkpoint.uri !== "string" || !checkpoint.uri.trim() || !/^[a-f0-9]{64}$/i.test(checkpoint.sha256 || "")) fail(spec.modelId + " checkpoint must return a URI and SHA-256.");
    if (checkpoint.modelCompatibilityId !== spec.modelCompatibilityId || checkpoint.tokenizerFingerprint !== spec.tokenizerFingerprint) fail(spec.modelId + " checkpoint compatibility does not match the shared V3 contract.");
    return {categoryId: spec.categoryId, modelId: spec.modelId, round, steps: trained.steps,
      datasetRevision: spec.datasetRevision, validation,
      checkpoint: {uri: checkpoint.uri, sha256: checkpoint.sha256,
        modelCompatibilityId: checkpoint.modelCompatibilityId, tokenizerFingerprint: checkpoint.tokenizerFingerprint}};
  });
  return {schema: "sherlock-v3-training-round", schemaVersion: 1, round, modelsPerCategory,
    maxParallelModels, mergeStatus: "disabled-pending-explicit-user-approval",
    totalModels: results.length, results, bestByCategory: selectBestPerCategory(results)};
}
function mergeModels() {
  fail("Merging is disabled until the user explicitly asks to add category models together and a separate merge implementation passes compatibility tests.");
}
module.exports = {DEFAULT_MODELS_PER_CATEGORY, SUPPORTED_MODEL_COUNTS, buildModelRoster,
  mergeModels, runTrainingRound, selectBestPerCategory, validateCatalog, validateMetrics};
