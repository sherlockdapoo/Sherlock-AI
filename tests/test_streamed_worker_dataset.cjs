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
    importScripts() {},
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
const recordC = [
  "user: Why is it useful to keep software updated?",
  "sherlock: Software updates can repair defects, improve security, and add features. Installing trusted updates helps devices work reliably and protects information. It is sensible to save important work before an update and follow the instructions provided by the software maker."
].join("\n");
const fullCorpus = recordA + "\n\n" + recordB + "\n\n\n\n" + recordC + "\n\n";
const rareValidationRecord = [
  "user: What does the rare word zzqzxvjk mean?",
  "sherlock: The word zzqzxvjk is a made-up example used to test character fallback."
].join("\n");
const validationCorpus = fullCorpus + "\n\n" + rareValidationRecord + "\n\n";

test("two-pass range streaming preserves the legacy whole-buffer tokenization", async () => {
  const legacy = createWorker();
  const legacyReady = await send(legacy, {
    type: "init",
    trainBuffer: bytes(fullCorpus),
    validationBuffer: bytes(validationCorpus)
  });
  assert.equal(legacyReady.type, "ready");

  const streamed = createWorker();
  assert.equal((await send(streamed, {type: "stream-init-start", id: 1})).type, "stream-started");
  for (const split of ["train", "validation"]) {
    const records = split === "train"
      ? [recordA, recordB, recordC]
      : [recordA, recordB, recordC, rareValidationRecord];
    for (let index = 0; index < records.length; index++) {
      const last = index === records.length - 1;
      const id = (split === "train" ? 2 : 6) + index;
      assert.equal((await send(streamed, {
        type: "stream-count-chunk", id, split,
        buffer: bytes(records[index] + "\n\n"),
        finalBlock: last, lastBlockOfShard: index === 1 || index === 2 || last
      })).records, 1);
    }
  }
  const tokenizer = await send(streamed, {type: "stream-count-finish", id: 20});
  assert.equal(tokenizer.type, "stream-tokenizer-ready");

  for (const split of ["train", "validation"]) {
    const records = split === "train"
      ? [recordA, recordB, recordC]
      : [recordA, recordB, recordC, rareValidationRecord];
    for (let index = 0; index < records.length; index++) {
      const last = index === records.length - 1;
      const id = (split === "train" ? 10 : 14) + index;
      assert.equal((await send(streamed, {
        type: "stream-encode-chunk", id, split,
        buffer: bytes(records[index] + "\n\n"),
        finalBlock: last, lastBlockOfShard: last
      })).records, 1);
    }
  }
  const streamedReady = await send(streamed, {
    type: "stream-encode-finish", id: 30, initializeModel: true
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

  assert.equal(vm.runInContext('tokenToId.has("zzqzxvjk")', streamed.context), false,
    "validation-only rare word must exercise character fallback");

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
