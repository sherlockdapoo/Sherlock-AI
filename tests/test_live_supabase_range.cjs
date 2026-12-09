const test = require("node:test");
const assert = require("node:assert/strict");
const {webcrypto} = require("node:crypto");

const INDEX_URL = "https://raw.githubusercontent.com/sherlockdapoo/Sherlock-AI/f3d602e90e9ec0d428125b860f0af4bbc8ee799c/data/public-conversation-v1/range-index.json";
const BASE_URL = "https://ittbyagkbhwmhrgzdkwr.supabase.co/storage/v1/object/public/sherlock-dataset/";

test("live Supabase Storage serves verified byte ranges for both corpus splits", {timeout: 60000}, async () => {
  const indexResponse = await fetch(INDEX_URL, {cache: "no-store"});
  assert.equal(indexResponse.status, 200, "pinned range index must be publicly readable");
  const index = await indexResponse.json();
  assert.equal(index.train.examples, 19150);
  assert.equal(index.validation.examples, 1783);

  for (const split of ["train", "validation"]) {
    for (const shard of index[split].shards) {
      const block = shard.ranges[0];
      const expectedLength = block.end - block.start;
      const response = await fetch(new URL(shard.path, BASE_URL), {
        cache: "no-store",
        headers: {Range: "bytes=" + block.start + "-" + (block.end - 1)}
      });
      assert.equal(response.status, 206, split + "/" + shard.path + " must return partial content");
      const allowOrigin = response.headers.get("Access-Control-Allow-Origin");
      assert.ok(allowOrigin === "*" || allowOrigin === "https://sherlockdapoo.github.io",
        split + "/" + shard.path + " must permit browser cross-origin reads from GitHub Pages");
      const bytes = new Uint8Array(await response.arrayBuffer());
      assert.equal(bytes.byteLength, expectedLength, split + "/" + shard.path + " range length");
      const digest = Buffer.from(await webcrypto.subtle.digest("SHA-256", bytes)).toString("hex");
      assert.equal(digest, block.sha256, split + "/" + shard.path + " range SHA-256");
      const contentRange = response.headers.get("Content-Range");
      if (contentRange) {
        assert.equal(contentRange, "bytes " + block.start + "-" + (block.end - 1) + "/" + shard.bytes);
      }
    }
  }
});
