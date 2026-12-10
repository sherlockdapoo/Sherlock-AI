const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const {webcrypto} = require("node:crypto");

const source = fs.readFileSync(require("node:path").join(__dirname, "..", "dataset-range-loader.js"), "utf8");
const sandbox = {crypto: webcrypto, URL, Map, Promise, Uint8Array, ArrayBuffer, Date, Error, Number, String, RegExp, Math, fetch: null};
sandbox.globalThis = sandbox;
vm.runInNewContext(source, sandbox);
const DatasetRangeLoader = sandbox.DatasetRangeLoader;

async function digest(bytes) {
  return Buffer.from(await webcrypto.subtle.digest("SHA-256", bytes)).toString("hex");
}

function setup(options = {}) {
  const body = new TextEncoder().encode("user: hi\nsherlock: hello\n\n");
  const block = {start: 0, end: body.length, record_count: 1, sha256: options.sha256 || null};
  const index = {
    schema: "sherlock-conversation-byte-range-index", schema_version: 2,
    dataset_revision: "test-v1", train: {shards: [{path: "train-0001.txt", bytes: body.length, ranges: [block]}]},
    validation: {shards: []}
  };
  let rangeCalls = 0;
  sandbox.fetch = async (url, init = {}) => {
    if (String(url).endsWith("range-index.json")) {
      return new Response(JSON.stringify(index), {status: 200});
    }
    rangeCalls++;
    const headers = new Headers();
    if (options.contentRange !== null)
      headers.set("Content-Range", options.contentRange || ("bytes 0-" + (body.length - 1) + "/" + body.length));
    if (options.status === 200) return new Response(body, {status: 200});
    return new Response(options.corrupt ? new Uint8Array(body.length).fill(65) : body, {status: 206, headers});
  };
  const loader = new DatasetRangeLoader({
    baseUrl: "https://example.test/data/", indexUrl: "range-index.json",
    revision: "test-v1", memoryBudgetBytes: 1024, persistentBudgetBytes: 0
  });
  return {loader, body, block, getRangeCalls: () => rangeCalls};
}

test("persistent LRU eviction uses key-only IndexedDB cursors, not bulk block reads", () => {
  assert.match(source, /indexedDB\.open\(this\.dbName, 2\)/);
  assert.match(source, /createIndex\("lru", \["lastUsed", "size"\]/);
  assert.match(source, /openKeyCursor\(\)/);
  assert.doesNotMatch(source, /\.getAll\(/);
  assert.equal((source.match(/async writePersistent\(key, bytes, digest\)/g) || []).length, 1);
  assert.match(source, /store\.index\("lru"\)\.openKeyCursor\(\)/);
  assert.match(source, /key: "__cache_meta__", totalBytes/);
});

test("fetches one exact range and verifies its digest", async () => {
  const {loader, body, getRangeCalls} = setup();
  const index = await loader.loadIndex();
  index.train.shards[0].ranges[0].sha256 = await digest(body);
  const result = await loader.getBlock("train", "train-0001.txt", 0);
  assert.deepEqual(Buffer.from(result), Buffer.from(body));
  assert.equal(getRangeCalls(), 1);
});

test("reuses the bounded in-memory cache", async () => {
  const {loader, body, getRangeCalls} = setup();
  const index = await loader.loadIndex();
  index.train.shards[0].ranges[0].sha256 = await digest(body);
  await loader.getBlock("train", "train-0001.txt", 0);
  await loader.getBlock("train", "train-0001.txt", 0);
  assert.equal(getRangeCalls(), 1);
});

test("rejects a server that ignores the Range header", async () => {
  const {loader, body} = setup({status: 200});
  const index = await loader.loadIndex();
  index.train.shards[0].ranges[0].sha256 = await digest(body);
  await assert.rejects(loader.getBlock("train", "train-0001.txt", 0), /expected 206/);
});

test("rejects an incorrect Content-Range", async () => {
  const {loader, body} = setup({contentRange: "bytes 0-2/99"});
  const index = await loader.loadIndex();
  index.train.shards[0].ranges[0].sha256 = await digest(body);
  await assert.rejects(loader.getBlock("train", "train-0001.txt", 0), /Content-Range/);
});

test("rejects corrupt range bytes", async () => {
  const {loader, body} = setup({corrupt: true});
  const index = await loader.loadIndex();
  index.train.shards[0].ranges[0].sha256 = await digest(body);
  await assert.rejects(loader.getBlock("train", "train-0001.txt", 0), /SHA-256/);
});

test("a zero-byte memory budget disables in-memory retention", async () => {
  const {loader, body, getRangeCalls} = setup();
  loader.memoryBudget = 0;
  const index = await loader.loadIndex();
  index.train.shards[0].ranges[0].sha256 = await digest(body);
  await loader.getBlock("train", "train-0001.txt", 0);
  await loader.getBlock("train", "train-0001.txt", 0);
  assert.equal(loader.memoryBytes, 0);
  assert.equal(getRangeCalls(), 2);
});

test("streams a split one verified block at a time with back-pressure", async () => {
  const {loader, body} = setup();
  const index = await loader.loadIndex();
  index.train.shards[0].ranges[0].sha256 = await digest(body);
  const seen = [];
  const summary = await loader.streamSplit("train", async block => {
    seen.push({path: block.shardPath, index: block.blockIndex, bytes: block.bytes.byteLength, records: block.recordCount, final: block.isFinalBlock});
    await Promise.resolve();
  });
  assert.deepEqual(seen, [{path: "train-0001.txt", index: 0, bytes: body.length, records: 1, final: true}]);
  assert.deepEqual(JSON.parse(JSON.stringify(summary)),
    {split: "train", blocks: 1, bytesRead: body.length, records: 1});
});

test("accepts verified partial content when Content-Range is hidden by CORS", async () => {
  const {loader, body} = setup({contentRange: null});
  const index = await loader.loadIndex();
  index.train.shards[0].ranges[0].sha256 = await digest(body);
  const result = await loader.getBlock("train", "train-0001.txt", 0);
  assert.deepEqual(Buffer.from(result), Buffer.from(body));
});

test("stream summary preserves byte totals when the consumer transfers and detaches a block", async () => {
  const {loader, body} = setup();
  const index = await loader.loadIndex();
  index.train.shards[0].ranges[0].sha256 = await digest(body);
  const summary = await loader.streamSplit("train", async block => {
    structuredClone(block.bytes.buffer, {transfer: [block.bytes.buffer]});
    assert.equal(block.bytes.byteLength, 0, "transfer should detach the consumer view");
  });
  assert.equal(summary.bytesRead, body.byteLength);
  assert.equal(summary.records, 1);
});


test("prefetches verified blocks concurrently but delivers them in corpus order within the byte budget", async () => {
  const parts = ["first\n\n", "second\n\n", "third\n\n", "fourth\n\n"].map(value => new TextEncoder().encode(value));
  const totalBytes = parts.reduce((sum, part) => sum + part.length, 0);
  const joined = new Uint8Array(totalBytes);
  const ranges = [];
  let offset = 0;
  for (const part of parts) {
    joined.set(part, offset);
    ranges.push({start: offset, end: offset + part.length, record_count: 1, sha256: await digest(part)});
    offset += part.length;
  }
  const index = {
    schema: "sherlock-conversation-byte-range-index", schema_version: 2,
    dataset_revision: "parallel-test-v1",
    train: {shards: [{path: "train-0001.txt", bytes: totalBytes, ranges}]},
    validation: {shards: []}
  };
  let active = 0, maxActive = 0;
  sandbox.fetch = async (url, init = {}) => {
    if (String(url).endsWith("range-index.json"))
      return new Response(JSON.stringify(index), {status: 200});
    active++;
    maxActive = Math.max(maxActive, active);
    await new Promise(resolve => setTimeout(resolve, 8));
    const match = /^bytes=(\d+)-(\d+)$/.exec(init.headers.Range);
    assert.ok(match, "each shard fetch must request an exact byte range");
    const start = Number(match[1]), end = Number(match[2]);
    const body = joined.slice(start, end + 1);
    active--;
    return new Response(body, {
      status: 206,
      headers: {"Content-Range": "bytes " + start + "-" + end + "/" + totalBytes}
    });
  };
  const loader = new DatasetRangeLoader({
    baseUrl: "https://example.test/data/", indexUrl: "range-index.json",
    revision: "parallel-test-v1", memoryBudgetBytes: 0, persistentBudgetBytes: 0,
    maxConcurrentFetches: 4, maxInFlightBytes: Math.max(...parts.map(part => part.length)) * 2
  });
  const seen = [];
  await loader.loadIndex();
  await loader.streamSplit("train", async block => {
    seen.push(block.blockIndex);
    await new Promise(resolve => setTimeout(resolve, 12));
  });
  assert.deepEqual(seen, [0, 1, 2, 3], "callbacks must remain in corpus order");
  assert.ok(maxActive >= 2, "the loader should overlap multiple verified range fetches");
  assert.ok(maxActive <= 2, "in-flight downloads must respect the configured byte budget");
});
