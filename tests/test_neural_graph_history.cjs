const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");

const html = fs.readFileSync("index.html", "utf8");
const match = html.match(/function normalizeNeuralHistoryPairs\(values, indices\) \{[\s\S]*?\n\}/);
assert.ok(match, "index.html must define the paired graph-history normalizer");
const context = {};
vm.runInNewContext(match[0] + "\nthis.normalizeNeuralHistoryPairs = normalizeNeuralHistoryPairs;", context);

test("graph history preserves value/index pairing when invalid values occur", () => {
  const pairs = context.normalizeNeuralHistoryPairs(
    [6.9, 6.1, NaN, 3.8, 3.7],
    [1, 6, 11, 16, 21]
  );
  assert.deepEqual(JSON.parse(JSON.stringify(pairs)), [
    {value: 6.9, index: 1},
    {value: 6.1, index: 6},
    {value: 3.8, index: 16},
    {value: 3.7, index: 21}
  ]);
});

test("graph history rejects duplicate, backwards and invalid x coordinates", () => {
  const pairs = context.normalizeNeuralHistoryPairs(
    [4, 3, 2, 1, 0.5],
    [10, 20, 20, 15, 30]
  );
  assert.deepEqual(JSON.parse(JSON.stringify(pairs)), [
    {value: 4, index: 10},
    {value: 3, index: 20},
    {value: 0.5, index: 30}
  ]);
});

test("graph history never pairs values with a different array position", () => {
  const pairs = context.normalizeNeuralHistoryPairs([5, 4, 3], [100, NaN]);
  assert.deepEqual(JSON.parse(JSON.stringify(pairs)), [{value: 5, index: 100}]);
});

test("training and validation renderers both consume paired graph history", () => {
  assert.match(html, /normalizeNeuralHistoryPairs\(\s*neuralLossHistory, neuralLossStepHistory\s*\)/);
  assert.match(html, /normalizeNeuralHistoryPairs\(\s*neuralValidationLossHistory, neuralValidationLossEvalHistory\s*\)/);
  assert.match(html, /const lossPairs = normalizeNeuralHistoryPairs\(record\.lossHistory, record\.lossStepHistory\)/);
  assert.doesNotMatch(html, /const restoreFiniteHistory = items =>/);
});
