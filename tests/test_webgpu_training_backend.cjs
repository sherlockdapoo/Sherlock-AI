const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const vm = require("node:vm");

const source = fs.readFileSync(path.join(__dirname, "..", "webgpu-training-backend.js"), "utf8");

function createFakeGpu(options = {}) {
  const submitted = [];
  const shaders = [];
  const buffers = [];
  let mapCalls = 0;
  let resolveLost;
  const lost = new Promise(resolve => { resolveLost = resolve; });
  const limits = {
    maxStorageBufferBindingSize: options.maxStorageBufferBindingSize ?? 128 * 1024 * 1024,
    maxBufferSize: options.maxBufferSize ?? 256 * 1024 * 1024,
    maxComputeWorkgroupStorageSize: 16384,
    maxComputeInvocationsPerWorkgroup: 256,
    maxComputeWorkgroupSizeX: 256
  };
  const device = {
    limits,
    queue: {
      writeBuffer(buffer, offset, data) {
        const bytes = data instanceof ArrayBuffer
          ? new Uint8Array(data)
          : new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
        new Uint8Array(buffer.bytes, offset, bytes.byteLength).set(bytes);
      },
      submit(commandBuffers) {
        submitted.push(...commandBuffers);
        for (const commandBuffer of commandBuffers) {
          for (const command of commandBuffer.commands || []) {
            if (command.type === "copy") {
              new Uint8Array(command.targetBuffer.bytes, command.targetOffset, command.size)
                .set(new Uint8Array(command.sourceBuffer.bytes, command.sourceOffset, command.size));
            }
          }
        }
      }
    },
    lost,
    pushErrorScope() {},
    async popErrorScope() { return null; },
    createShaderModule(descriptor) {
      shaders.push(descriptor.code);
      return {code: descriptor.code, getCompilationInfo: async () => ({messages: []})};
    },
    createComputePipeline(descriptor) {
      return {descriptor, getBindGroupLayout: () => ({})};
    },
    createBuffer(descriptor) {
      const buffer = {
        descriptor,
        bytes: new ArrayBuffer(descriptor.size),
        destroyed: false,
        async mapAsync() { mapCalls++; },
        getMappedRange() { return this.bytes; },
        unmap() {},
        destroy() { this.destroyed = true; }
      };
      buffers.push(buffer);
      return buffer;
    },
    createBindGroup(descriptor) { return {descriptor}; },
    createCommandEncoder() {
      const commands = [];
      return {
        beginComputePass() {
          const pass = {
            setPipeline(pipeline) { commands.push({type: "pipeline", pipeline}); },
            setBindGroup(index, group) { commands.push({type: "bind", index, group}); },
            dispatchWorkgroups(x, y = 1, z = 1) { commands.push({type: "dispatch", x, y, z}); },
            end() { commands.push({type: "end"}); }
          };
          return pass;
        },
        copyBufferToBuffer(sourceBuffer, sourceOffset, targetBuffer, targetOffset, size) {
          commands.push({type: "copy", sourceBuffer, sourceOffset, targetBuffer, targetOffset, size});
        },
        finish() { return {commands}; }
      };
    },
    destroy() {}
  };
  const gpu = {
    async requestAdapter() {
      if (options.noAdapter) return null;
      return {
        limits,
        async requestDevice() {
          if (options.deviceError) throw new Error(options.deviceError);
          return device;
        }
      };
    }
  };
  const self = {navigator: {gpu}};
  const context = {
    self,
    navigator: self.navigator,
    GPUBufferUsage: {STORAGE: 128, COPY_DST: 8, COPY_SRC: 4, MAP_READ: 1},
    GPUMapMode: {READ: 1},
    console,
    Float32Array,
    Uint32Array,
    ArrayBuffer,
    Math,
    Number,
    Promise,
    Error
  };
  vm.runInNewContext(source, context, {filename: "webgpu-training-backend.js"});
  return {
    api: self.SherlockWebGPUTrainingBackend,
    device,
    submitted,
    shaders,
    buffers,
    get mapCalls() { return mapCalls; },
    lose(reason = "unknown") { resolveLost({reason, message: "synthetic device loss"}); }
  };
}

function state(parameterCount = 167008) {
  return {
    parameters: new Float32Array(parameterCount),
    firstMoment: new Float32Array(parameterCount),
    secondMoment: new Float32Array(parameterCount)
  };
}

function batch(batchSize = 2) {
  return {
    contexts: new Uint32Array(batchSize * 48),
    targets: new Uint32Array(batchSize),
    dropoutMask: new Float32Array(batchSize * 96).fill(1)
  };
}

test("reports unsupported WebGPU without breaking the caller", async () => {
  const self = {};
  vm.runInNewContext(source, {self, console, Float32Array, Uint32Array, ArrayBuffer, Math, Number, Promise, Error});
  const backend = new self.SherlockWebGPUTrainingBackend.WebGPUTrainingBackend({gpu: null, batchSize: 2, vocabularySize: 4});
  const result = await backend.initialize(state());
  assert.equal(result.available, false);
  assert.equal(result.reason, "unsupported");
});

test("reports a missing adapter as a CPU-fallback result", async () => {
  const fake = createFakeGpu({noAdapter: true});
  const backend = new fake.api.WebGPUTrainingBackend({gpu: fake.api ? {requestAdapter: async () => null} : null, batchSize: 2, vocabularySize: 4});
  const result = await backend.initialize(state());
  assert.equal(result.available, false);
  assert.equal(result.reason, "no-adapter");
});

test("rejects model buffers that exceed the adapter storage-buffer limit", async () => {
  const fake = createFakeGpu({maxStorageBufferBindingSize: 1024});
  const backend = new fake.api.WebGPUTrainingBackend({gpu: {requestAdapter: async () => ({limits: fake.device.limits, requestDevice: async () => fake.device})}, batchSize: 32, vocabularySize: 1024});
  const result = await backend.initialize(state());
  assert.equal(result.available, false);
  assert.equal(result.reason, "buffer-limit");
});

test("compiles all compute stages and dispatches a complete batch update", async () => {
  const fake = createFakeGpu();
  const backend = new fake.api.WebGPUTrainingBackend({gpu: {requestAdapter: async () => ({limits: fake.device.limits, requestDevice: async () => fake.device})}, batchSize: 2, vocabularySize: 4});
  const initial = state();
  const initialized = await backend.initialize(initial);
  assert.equal(initialized.available, true);
  assert.equal(initialized.backend, "webgpu");
  assert.ok(fake.shaders.length >= 5, "forward, loss, backpropagation, direct-gradient and optimizer shaders must be compiled");
  assert.ok(fake.shaders.every(shader => /@compute/.test(shader) && /@workgroup_size/.test(shader)));
  await backend.trainBatch({...batch(), learningRate: 0.0005, optimizerStep: 1, optimizer: "adamw"});
  assert.ok(fake.device, "device remains available");
  const readState = await backend.readState();
  assert.equal(readState.parameters.length, 167008);
  assert.equal(readState.firstMoment.length, 167008);
  assert.equal(readState.secondMoment.length, 167008);
  await backend.dispose();
  assert.ok(fake.buffers.every(buffer => buffer.destroyed), "all allocated GPU buffers must be released");
});

test("uses a branchless weight-decay mask in the optimizer shader", async () => {
  const fake = createFakeGpu();
  const backend = new fake.api.WebGPUTrainingBackend({
    gpu: {requestAdapter: async () => ({limits: fake.device.limits, requestDevice: async () => fake.device})},
    batchSize: 2,
    vocabularySize: 4
  });
  await backend.initialize(state());
  const optimizerShader = fake.shaders.find(shader => shader.includes("var<storage,read_write> p:array<f32>"));
  assert.ok(optimizerShader, "optimizer shader should be compiled");
  assert.ok(optimizerShader.includes("select(0.0,settings[2],(i<B1)||(i>=W2&&i<B2))"),
    "weight decay should use a branchless select mask for matrix ranges");
  assert.ok(!optimizerShader.includes("if(settings[2]>0.0"),
    "optimizer shader should not branch per parameter on weight decay");
  await backend.dispose();
});

test("rejects malformed batches before submitting GPU work", async () => {
  const fake = createFakeGpu();
  const backend = new fake.api.WebGPUTrainingBackend({gpu: {requestAdapter: async () => ({limits: fake.device.limits, requestDevice: async () => fake.device})}, batchSize: 2, vocabularySize: 4});
  await backend.initialize(state());
  await assert.rejects(
    backend.trainBatch({contexts: new Uint32Array(1), targets: new Uint32Array(2), dropoutMask: new Float32Array(192), learningRate: 0.0005, optimizerStep: 1, optimizer: "adamw"}),
    /batch shape/
  );
});

test("marks the backend unavailable when its device is lost", async () => {
  const fake = createFakeGpu();
  const backend = new fake.api.WebGPUTrainingBackend({gpu: {requestAdapter: async () => ({limits: fake.device.limits, requestDevice: async () => fake.device})}, batchSize: 2, vocabularySize: 4});
  await backend.initialize(state());
  fake.lose();
  await Promise.resolve();
  await Promise.resolve();
  assert.equal(backend.status().available, false);
  assert.equal(backend.status().reason, "device-lost");
});


test("parity gate rejects a device that does not execute the training kernels and restores its original state", async () => {
  const fake = createFakeGpu();
  const initial = state();
  const backend = new fake.api.WebGPUTrainingBackend({
    gpu: {requestAdapter: async () => ({limits: fake.device.limits, requestDevice: async () => fake.device})},
    batchSize: 2,
    vocabularySize: 4
  });
  await backend.initialize(initial);
  assert.equal(typeof backend.verifyParity, "function");
  const result = await backend.verifyParity({learningRate: 0.0005, optimizerStep: 1, optimizer: "adamw"});
  assert.equal(result.passed, false, "a no-op fake GPU must not pass numerical parity");
  const restored = await backend.readState();
  assert.deepEqual(Array.from(restored.parameters), Array.from(initial.parameters));
  assert.deepEqual(Array.from(restored.firstMoment), Array.from(initial.firstMoment));
  assert.deepEqual(Array.from(restored.secondMoment), Array.from(initial.secondMoment));
  await backend.dispose();
});


test("submits ordinary GPU batches without blocking on loss readback", async () => {
  const fake = createFakeGpu();
  const backend = new fake.api.WebGPUTrainingBackend({
    gpu: {requestAdapter: async () => ({limits: fake.device.limits, requestDevice: async () => fake.device})},
    batchSize: 2,
    vocabularySize: 4
  });
  await backend.initialize(state());
  const result = await backend.trainBatch({
    ...batch(), learningRate: 0.0005, optimizerStep: 1, optimizer: "adamw", readLoss: false
  });
  assert.equal(result.committed, true);
  assert.equal(result.loss, null);
  assert.equal(fake.mapCalls, 0, "non-sampled batches must not wait for GPU readback");
  const copies = fake.submitted.flatMap(commandBuffer => commandBuffer.commands || [])
    .filter(command => command.type === "copy");
  assert.equal(copies.length, 0, "non-sampled batches must not enqueue a blocking readback copy");
  await backend.dispose();
});

test("reads training loss only when a batch explicitly requests a sample", async () => {
  const fake = createFakeGpu();
  const backend = new fake.api.WebGPUTrainingBackend({
    gpu: {requestAdapter: async () => ({limits: fake.device.limits, requestDevice: async () => fake.device})},
    batchSize: 2,
    vocabularySize: 4
  });
  await backend.initialize(state());
  const result = await backend.trainBatch({
    ...batch(), learningRate: 0.0005, optimizerStep: 1, optimizer: "adamw", readLoss: true
  });
  assert.equal(result.committed, true);
  assert.equal(fake.mapCalls, 1);
  await backend.dispose();
});

test("does not allocate the batch-times-parameter per-example gradient scratch buffer", async () => {
  const fake = createFakeGpu();
  const backend = new fake.api.WebGPUTrainingBackend({
    gpu: {requestAdapter: async () => ({limits: fake.device.limits, requestDevice: async () => fake.device})},
    batchSize: 32,
    vocabularySize: 1024
  });
  await backend.initialize(state());
  assert.equal(fake.buffers.some(buffer => buffer.descriptor.label === "Sherlock perExampleGrad"), false);
  assert.ok(fake.buffers.some(buffer => buffer.descriptor.label === "Sherlock gradients"));
  await backend.dispose();
});


test("accepts a one-megabyte storage binding limit after removing the large scratch tensor", async () => {
  const fake = createFakeGpu({maxStorageBufferBindingSize: 1024 * 1024});
  const backend = new fake.api.WebGPUTrainingBackend({
    gpu: {requestAdapter: async () => ({limits: fake.device.limits, requestDevice: async () => fake.device})},
    batchSize: 32,
    vocabularySize: 1024
  });
  const result = await backend.initialize(state());
  assert.equal(result.available, true,
    "the largest remaining storage buffer is the model parameter buffer, not batchSize * parameterCount");
  await backend.dispose();
});
