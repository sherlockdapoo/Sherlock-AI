const test = require("node:test");
const assert = require("node:assert/strict");
const crypto = require("node:crypto");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const ROOT = path.join(__dirname, "..");
const DATA = path.join(ROOT, "data", "public-conversation-v2.1");
const INDEX = JSON.parse(fs.readFileSync(path.join(DATA, "range-index.json"), "utf8"));
const WORKER_SOURCE = fs.readFileSync(path.join(ROOT, "neural-worker-v02149.js"), "utf8");

function createWorker() {
  const messages = [];
  let handler = null;
  const self = {
    addEventListener(type, callback) {
      if (type === "message") handler = callback;
    },
    postMessage(message) { messages.push(message); },
    sherlockTaskFamilyIndex() { return 6; }
  };
  const context = vm.createContext({
    self, importScripts() {}, TextDecoder, TextEncoder, console,
    performance: {now: () => 0}, setTimeout, clearTimeout
  });
  vm.runInContext(WORKER_SOURCE, context, {filename: "neural-worker-v02149.js"});
  // The context n-gram index is an inference optimisation, not part of corpus
  // tokenisation parity. Keep this integration test focused and memory-bounded.
  vm.runInContext("buildCorpusContextIndex = function () {};", context);
  assert.equal(typeof handler, "function");
  return {messages, handler, context};
}

function toArrayBuffer(buffer) {
  return buffer.buffer.slice(buffer.byteOffset, buffer.byteOffset + buffer.byteLength);
}

async function send(worker, data) {
  const before = worker.messages.length;
  await worker.handler({data});
  assert.ok(worker.messages.length > before, "worker must acknowledge " + data.type);
  const message = worker.messages[worker.messages.length - 1];
  assert.notEqual(message.type, "error", message.message || "worker error");
  return message;
}

function digestTypedArray(array) {
  return crypto.createHash("sha256")
    .update(Buffer.from(array.buffer, array.byteOffset, array.byteLength))
    .digest("hex");
}

function splitBuffer(split) {
  const parts = [];
  for (let i = 0; i < INDEX[split].shards.length; i++) {
    if (i) parts.push(Buffer.from("\n\n"));
    parts.push(fs.readFileSync(path.join(DATA, INDEX[split].shards[i].path)));
  }
  return Buffer.concat(parts);
}

async function streamSplit(worker, split, phase) {
  const shards = INDEX[split].shards;
  let id = phase === "count" ? (split === "train" ? 100 : 10000) :
    (split === "train" ? 20000 : 30000);
  for (let shardIndex = 0; shardIndex < shards.length; shardIndex++) {
    const shard = shards[shardIndex];
    const raw = fs.readFileSync(path.join(DATA, shard.path));
    for (let blockIndex = 0; blockIndex < shard.ranges.length; blockIndex++) {
      const range = shard.ranges[blockIndex];
      const chunk = Buffer.from(raw.subarray(range.start, range.end));
      const finalBlock = shardIndex === shards.length - 1 && blockIndex === shard.ranges.length - 1;
      const lastBlockOfShard = blockIndex === shard.ranges.length - 1;
      const message = await send(worker, {
        type: phase === "count" ? "stream-count-chunk" : "stream-encode-chunk",
        id: id++, split, buffer: toArrayBuffer(chunk), finalBlock, lastBlockOfShard
      });
      assert.equal(message.records, range.record_count, split + "/" + shard.path + " record count");
    }
  }
}

test("full 51,633-record v2.1 corpus streams into the worker identically to the legacy loader",
  {timeout: 180000}, async () => {
    assert.equal(INDEX.train.examples, 47650);
    assert.equal(INDEX.validation.examples, 3983);

    const train = splitBuffer("train");
    const validation = splitBuffer("validation");
    const legacy = createWorker();
    const legacyReady = await send(legacy, {
      type: "init",
      trainBuffer: toArrayBuffer(train),
      validationBuffer: toArrayBuffer(validation)
    });
    assert.equal(legacyReady.type, "ready");

    const streamed = createWorker();
    assert.equal((await send(streamed, {type: "stream-init-start", id: 1})).type, "stream-started");
    await streamSplit(streamed, "train", "count");
    await streamSplit(streamed, "validation", "count");
    assert.equal((await send(streamed, {type: "stream-count-finish", id: 2})).type, "stream-tokenizer-ready");
    await streamSplit(streamed, "train", "encode");
    await streamSplit(streamed, "validation", "encode");
    const streamedReady = await send(streamed, {
      type: "stream-encode-finish", id: 3, initializeModel: true
    });
    assert.equal(streamedReady.type, "ready");

    const fields = [
      "trainTokens", "validationTokens", "trainingTargetTokens", "validationTargetTokens",
      "balancedTaskFamilies", "vocabularySize", "trainingUnknownRate", "validationUnknownRate",
      "balancedTargetTokensByFamily", "validationTargetTokensByFamily",
      "balancedTrainingSubtasksByFamily"
    ];
    for (const field of fields) {
      assert.deepEqual(JSON.parse(JSON.stringify(streamedReady[field])),
        JSON.parse(JSON.stringify(legacyReady[field])), field);
    }

    const arrays = [
      "trainData", "validationData", "trainContextStartByPosition",
      "validationContextStartByPosition", "trainTargetPositions", "validationTargetPositions"
    ];
    for (const name of arrays) {
      const left = vm.runInContext(name, legacy.context);
      const right = vm.runInContext(name, streamed.context);
      assert.equal(left.length, right.length, name + " length");
      assert.equal(digestTypedArray(right), digestTypedArray(left), name + " contents");
    }

    for (const name of ["trainTargetPositionsByFamily", "validationTargetPositionsByFamily"]) {
      const left = vm.runInContext(name, legacy.context);
      const right = vm.runInContext(name, streamed.context);
      assert.equal(right.length, left.length, name + " family count");
      for (let family = 0; family < left.length; family++) {
        assert.equal(right[family].length, left[family].length, name + " family " + family + " length");
        assert.equal(digestTypedArray(right[family]), digestTypedArray(left[family]),
          name + " family " + family + " contents");
      }
    }
  });
