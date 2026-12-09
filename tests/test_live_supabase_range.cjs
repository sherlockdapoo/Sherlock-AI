const test = require("node:test");
const assert = require("node:assert/strict");
const {webcrypto} = require("node:crypto");

const INDEX_URL = "https://raw.githubusercontent.com/sherlockdapoo/Sherlock-AI/7015f9c84ea02579e7a52ed8510a3bb507a68b50/data/public-conversation-v1/range-index.json";
const BASE_URL = "https://ittbyagkbhwmhrgzdkwr.supabase.co/storage/v1/object/public/sherlock-dataset/";

test("live Supabase Storage serves verified byte ranges for both corpus splits", {timeout: 60000}, async () => {
  const indexResponse = await fetch(INDEX_URL, {cache: "no-store"});
  assert.equal(indexResponse.status, 200, "pinned range index must be publicly readable");
  const index = await indexResponse.json();
  assert.equal(index.train.examples, 19150);
  assert.equal(index.validation.examples, 1783);

  for (const split of ["train", "validation"]) {
    const shard = index[split].shards[0];
    const block = shard.ranges[0];
    const expectedLength = block.end - block.start;
    const response = await fetch(new URL(shard.path, BASE_URL), {
      cache: "no-store",
      headers: {Range: "bytes=" + block.start + "-" + (block.end - 1)}
    });
    assert.equal(response.status, 206, split + " must return partial content");
    const bytes = new Uint8Array(await response.arrayBuffer());
    assert.equal(bytes.byteLength, expectedLength, split + " range length");
    const digest = Buffer.from(await webcrypto.subtle.digest("SHA-256", bytes)).toString("hex");
    assert.equal(digest, block.sha256, split + " range SHA-256");
    const contentRange = response.headers.get("Content-Range");
    if (contentRange) {
      assert.equal(contentRange, "bytes " + block.start + "-" + (block.end - 1) + "/" + shard.bytes);
    }
  }
});
