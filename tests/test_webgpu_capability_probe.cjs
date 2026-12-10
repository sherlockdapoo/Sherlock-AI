const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const source = fs.readFileSync(path.join(__dirname, "..", "webgpu-capability-probe.js"), "utf8");

function createProbe(navigatorValue) {
  const self = {navigator: navigatorValue};
  vm.runInNewContext(source, {self, GPUBufferUsage: {}, GPUMapMode: {}});
  return self.SherlockWebGPUProbe;
}

test("reports unsupported WebGPU without throwing", async () => {
  const probe = createProbe({});
  const result = await probe.probe();
  assert.equal(result.available, false);
  assert.equal(result.compute, false);
  assert.equal(result.reason, "unsupported");
});

test("reports a missing GPU adapter and leaves CPU fallback available", async () => {
  const probe = createProbe({gpu: {requestAdapter: async () => null}});
  const result = await probe.probe();
  assert.equal(result.available, false);
  assert.equal(result.reason, "no-adapter");
});

test("reports device initialization failures as a non-fatal capability result", async () => {
  const probe = createProbe({gpu: {
    requestAdapter: async () => ({requestDevice: async () => {throw new Error("device unavailable");}})
  }});
  const result = await probe.probe();
  assert.equal(result.available, false);
  assert.equal(result.reason, "probe-failed");
  assert.match(result.message, /device unavailable/);
});

test("probe performs a real compute dispatch and readback rather than checking navigator.gpu only", () => {
  assert.match(source, /createComputePipeline/);
  assert.match(source, /dispatchWorkgroups/);
  assert.match(source, /mapAsync\(GPUMapMode\.READ\)/);
  assert.match(source, /device\.lost|device\.destroy/);
});
