const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const source = fs.readFileSync(path.join(__dirname, "..", "neural-worker-v02149.js"), "utf8");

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
    self,
    TextDecoder,
    TextEncoder,
    console,
    performance: {now: () => 0},
    setTimeout,
    clearTimeout
  });
  vm.runInContext(source, context, {filename: "neural-worker-v02149.js"});
  assert.equal(typeof handler, "function");
  return {messages, handler, context};
}

function bytes(text) {
  return new TextEncoder().encode(text).buffer;
}

async function send(worker, data) {
  await worker.handler({data});
  return worker.messages[worker.messages.length - 1];
}

const recordA = [
  "user: Could you explain how computer memory works and give me a clear example?",
  "sherlock: Computer memory stores information that a device needs to use. RAM holds information temporarily while programs are running. For example, when you open a browser, the device keeps the active page and its working data in RAM so the processor can access it quickly."
].join("\n");
const recordB = [
  "user: What is the difference between a file and a folder? Please explain it in simple words.",
  "sherlock: A file stores information such as text, an image, or a program. A folder organises files and other folders. Think of a folder as a container that helps you find related files. A folder can contain many files and can contain smaller folders too."
].join("\n");
const fullCorpus = recordA + "\n\n" + recordB + "\n\n";

test("two-pass range streaming preserves the legacy whole-buffer tokenization", async () => {
  const legacy = createWorker();
  const legacyReady = await send(legacy, {
    type: "init",
    trainBuffer: bytes(fullCorpus),
    validationBuffer: bytes(fullCorpus)
  });
  assert.equal(legacyReady.type, "ready");

  const streamed = createWorker();
  assert.equal((await send(streamed, {type: "stream-init-start", id: 1})).type, "stream-started");
  for (const split of ["train", "validation"]) {
    assert.equal((await send(streamed, {
      type: "stream-count-chunk", id: split === "train" ? 2 : 4,
      split, buffer: bytes(recordA + "\\n\\n"), finalBlock: false
    })).records, 1);
    assert.equal((await send(streamed, {
      type: "stream-count-chunk", id: split === "train" ? 3 : 5,
      split, buffer: bytes(recordB + "\\n\\n"), finalBlock: true
    })).records, 1);
  }
  const tokenizer = await send(streamed, {type: "stream-count-finish", id: 4});
  assert.equal(tokenizer.type, "stream-tokenizer-ready");

  for (const split of ["train", "validation"]) {
    assert.equal((await send(streamed, {
      type: "stream-encode-chunk", id: split === "train" ? 6 : 8,
      split, buffer: bytes(recordA + "\\n\\n"), finalBlock: false
    })).records, 1);
    assert.equal((await send(streamed, {
      type: "stream-encode-chunk", id: split === "train" ? 7 : 9,
      split, buffer: bytes(recordB + "\\n\\n"), finalBlock: true
    })).records, 1);
  }
  const streamedReady = await send(streamed, {
    type: "stream-encode-finish", id: 7, initializeModel: true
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

  for (const expression of [
    "Array.from(trainData)",
    "Array.from(validationData)",
    "Array.from(trainContextStartByPosition)",
    "Array.from(validationContextStartByPosition)",
    "Array.from(trainTargetPositions)",
    "Array.from(validationTargetPositions)"
  ]) {
    assert.equal(
      JSON.stringify(vm.runInContext(expression, streamed.context)),
      JSON.stringify(vm.runInContext(expression, legacy.context)),
      expression
    );
  }
});
