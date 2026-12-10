const test = require("node:test");
const assert = require("node:assert/strict");
const {webcrypto} = require("node:crypto");

const INDEX_URL = "https://raw.githubusercontent.com/sherlockdapoo/Sherlock-AI/f3d602e90e9ec0d428125b860f0af4bbc8ee799c/data/public-conversation-v1/range-index.json";
const BASE_URL = "https://ittbyagkbhwmhrgzdkwr.supabase.co/storage/v1/object/public/sherlock-dataset/";

test("live Supabase Storage serves every indexed byte range for both corpus splits", {timeout: 120000}, async () => {
  const indexResponse = await fetch(INDEX_URL, {cache: "no-store"});
  assert.equal(indexResponse.status, 200, "pinned range index must be publicly readable");
  const index = await indexResponse.json();
  assert.equal(index.train.examples, 19150);
  assert.equal(index.validation.examples, 1783);

  const requests = [];
  for (const split of ["train", "validation"]) {
    for (const shard of index[split].shards) {
      assert.ok(Array.isArray(shard.ranges) && shard.ranges.length > 0, split + "/" + shard.path + " must have ranges");
      let expectedStart = 0;
      for (const block of shard.ranges) {
        assert.equal(block.start, expectedStart, split + "/" + shard.path + " ranges must be contiguous");
        assert.ok(block.end > block.start && block.end <= shard.bytes, split + "/" + shard.path + " range bounds");
        assert.ok(block.end - block.start <= index.range_block_max_bytes, split + "/" + shard.path + " range size");
        requests.push({split, shard, block});
        expectedStart = block.end;
      }
      assert.equal(expectedStart, shard.bytes, split + "/" + shard.path + " ranges must cover the complete shard");
    }
  }
  assert.equal(requests.length, 470, "all indexed range blocks must be checked against live Storage");

  // Bound concurrency so the integration test exercises the real public
  // endpoint without creating a burst of hundreds of simultaneous requests.
  const concurrency = 4;
  for (let offset = 0; offset < requests.length; offset += concurrency) {
    await Promise.all(requests.slice(offset, offset + concurrency).map(async ({split, shard, block}) => {
      const expectedLength = block.end - block.start;
      const response = await fetch(new URL(shard.path, BASE_URL), {
        cache: "no-store",
        headers: {Range: "bytes=" + block.start + "-" + (block.end - 1)}
      });
      const label = split + "/" + shard.path + " bytes " + block.start + "-" + (block.end - 1);
      assert.equal(response.status, 206, label + " must return partial content");
      const allowOrigin = response.headers.get("Access-Control-Allow-Origin");
      assert.ok(allowOrigin === "*" || allowOrigin === "https://sherlockdapoo.github.io",
        label + " must permit browser cross-origin reads from GitHub Pages");
      const bytes = new Uint8Array(await response.arrayBuffer());
      assert.equal(bytes.byteLength, expectedLength, label + " range length");
      const digest = Buffer.from(await webcrypto.subtle.digest("SHA-256", bytes)).toString("hex");
      assert.equal(digest, block.sha256, label + " range SHA-256");
      const contentRange = response.headers.get("Content-Range");
      if (contentRange) {
        assert.equal(contentRange, "bytes " + block.start + "-" + (block.end - 1) + "/" + shard.bytes, label + " Content-Range");
      }
    }));
  }
});
