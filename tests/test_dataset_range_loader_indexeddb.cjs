const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");
const {webcrypto} = require("node:crypto");
const {indexedDB} = require("fake-indexeddb");

const source = fs.readFileSync(path.join(__dirname, "..", "dataset-range-loader.js"), "utf8");

function createLoader({dbName, budget, blocks}) {
  const sandbox = {
    crypto: webcrypto, indexedDB, URL, Map, Promise, Uint8Array, ArrayBuffer,
    Date, Error, Number, String, RegExp, Math, fetch: null
  };
  sandbox.globalThis = sandbox;
  vm.runInNewContext(source, sandbox);
  const body = Buffer.concat(blocks.map(block => Buffer.from(block.bytes)));
  const ranges = [];
  let offset = 0;
  for (const block of blocks) {
    ranges.push({
      start: offset,
      end: offset + block.bytes.length,
      record_count: 1,
      sha256: block.sha256
    });
    offset += block.bytes.length;
  }
  const index = {
    schema: "sherlock-conversation-byte-range-index",
    schema_version: 2,
    dataset_revision: "idb-test-v2",
    train: {examples: blocks.length, shards: [{
      path: "train-0001.txt", bytes: body.length, ranges
    }]},
    validation: {examples: 0, shards: []}
  };
  let rangeCalls = 0;
  sandbox.fetch = async (url, init = {}) => {
    if (String(url).endsWith("range-index.json"))
      return new Response(JSON.stringify(index), {status: 200});
    rangeCalls++;
    const match = /bytes=(\d+)-(\d+)/.exec(init.headers.Range);
    const start = Number(match[1]), end = Number(match[2]);
    const bytes = body.slice(start, end + 1);
    return new Response(bytes, {
      status: 206,
      headers: {"Content-Range": "bytes " + start + "-" + end + "/" + body.length}
    });
  };
  const loader = new sandbox.DatasetRangeLoader({
    baseUrl: "https://example.test/data/",
    indexUrl: "https://example.test/range-index.json",
    revision: "idb-test-v2",
    dbName,
    memoryBudgetBytes: 0,
    persistentBudgetBytes: budget
  });
  return {loader, blocks, getRangeCalls: () => rangeCalls};
}

function openVersionOneDatabase(dbName, entry) {
  return new Promise((resolve, reject) => {
    const request = indexedDB.open(dbName, 1);
    request.onupgradeneeded = () => {
      const store = request.result.createObjectStore("blocks", {keyPath: "key"});
      store.put(entry);
    };
    request.onsuccess = () => {
      request.result.close();
      resolve();
    };
    request.onerror = () => reject(request.error);
  });
}

test("upgrades old cache entries and evicts by key-only LRU within the byte budget", async () => {
  const dbName = "sherlock-range-idb-test-" + Date.now() + "-" + Math.random();
  const blocks = [
    {bytes: new TextEncoder().encode("block-one"), sha256: null},
    {bytes: new TextEncoder().encode("block-two"), sha256: null}
  ];
  const {loader, getRangeCalls} = createLoader({
    dbName, budget: blocks[0].bytes.length, blocks
  });
  for (const block of blocks) {
    block.sha256 = Buffer.from(await webcrypto.subtle.digest("SHA-256", block.bytes)).toString("hex");
  }
  const firstKey = "idb-test-v2:train:train-0001.txt:0";
  await openVersionOneDatabase(dbName, {
    key: firstKey,
    revision: "idb-test-v2",
    sha256: blocks[0].sha256,
    bytes: blocks[0].bytes.slice().buffer,
    lastUsed: Date.now() - 10000
  });

  const first = await loader.getBlock("train", "train-0001.txt", 0);
  assert.deepEqual(Array.from(first), Array.from(blocks[0].bytes));
  assert.equal(getRangeCalls(), 0, "migrated block should be read from IndexedDB");

  const second = await loader.getBlock("train", "train-0001.txt", 1);
  assert.deepEqual(Array.from(second), Array.from(blocks[1].bytes));
  assert.equal(getRangeCalls(), 1, "second block should be fetched once");

  await loader.getBlock("train", "train-0001.txt", 1);
  assert.equal(getRangeCalls(), 1, "most recently used block should remain cached");

  await loader.getBlock("train", "train-0001.txt", 0);
  assert.equal(getRangeCalls(), 2, "older block should have been evicted to enforce the byte budget");
});
