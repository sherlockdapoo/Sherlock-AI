/* WebGPU capability probe. This verifies real compute dispatch but does not alter model weights. */
(function (root) {
  "use strict";

  async function probe() {
    const gpu = root.navigator && root.navigator.gpu;
    if (!gpu) return {available: false, compute: false, reason: "unsupported"};
    let device = null;
    let storage = null;
    let readback = null;
    try {
      const adapter = await gpu.requestAdapter({powerPreference: "high-performance"});
      if (!adapter) return {available: false, compute: false, reason: "no-adapter"};
      device = await adapter.requestDevice();
      device.pushErrorScope("validation");
      const module = device.createShaderModule({code: `
        @group(0) @binding(0) var<storage, read_write> values: array<f32>;
        @compute @workgroup_size(4)
        fn main(@builtin(global_invocation_id) id: vec3<u32>) {
          if (id.x < 4u) { values[id.x] = values[id.x] * 2.0; }
        }
      `});
      const pipeline = device.createComputePipeline({
        layout: "auto",
        compute: {module, entryPoint: "main"}
      });
      storage = device.createBuffer({
        size: 16,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST
      });
      readback = device.createBuffer({
        size: 16,
        usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST
      });
      device.queue.writeBuffer(storage, 0, new Float32Array([1, 2, 3, 4]));
      const encoder = device.createCommandEncoder();
      const pass = encoder.beginComputePass();
      pass.setPipeline(pipeline);
      pass.setBindGroup(0, device.createBindGroup({
        layout: pipeline.getBindGroupLayout(0),
        entries: [{binding: 0, resource: {buffer: storage}}]
      }));
      pass.dispatchWorkgroups(1);
      pass.end();
      encoder.copyBufferToBuffer(storage, 0, readback, 0, 16);
      device.queue.submit([encoder.finish()]);
      await readback.mapAsync(GPUMapMode.READ);
      const values = new Float32Array(readback.getMappedRange().slice(0));
      readback.unmap();
      const validationError = await device.popErrorScope();
      if (validationError) throw new Error(validationError.message || "WebGPU validation failed.");
      if (values.length !== 4 || values[0] !== 2 || values[1] !== 4 || values[2] !== 6 || values[3] !== 8)
        throw new Error("WebGPU compute readback did not match the expected result.");
      return {available: true, compute: true, reason: null};
    } catch (error) {
      return {
        available: false,
        compute: false,
        reason: "probe-failed",
        message: error && error.message ? error.message : String(error)
      };
    } finally {
      if (storage) storage.destroy();
      if (readback) readback.destroy();
      if (device) device.destroy();
    }
  }

  root.SherlockWebGPUProbe = {probe};
})(typeof self !== "undefined" ? self : globalThis);
