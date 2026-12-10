# Sherlock AI resilient WebGPU training implementation plan

> **For agentic workers:** Use the native execution approach in this session. Tasks are ordered and independently testable.

**Goal:** Stabilise long-running Sherlock AI training, accelerate the verified dataset path, add a real optional WebGPU training backend, and improve the training interface without risking existing checkpoints.

**Architecture:** Retain the current CPU worker as the reference and fallback. Introduce a backend boundary for WebGPU compute, a bounded dataset stream pipeline, and explicit worker/checkpoint health signals. Keep cloud execution provider-neutral and unprovisioned.

**Tech Stack:** Vanilla JavaScript, Web Workers, WebGPU/WGSL, IndexedDB, Supabase Storage byte ranges, GitHub Pages, Node-based regression tests and GitHub Actions.

**Spec:** `docs/superpowers/specs/2026-12-10-resilient-webgpu-training-design.md`

## Global Constraints

- Do not change model dimensions, tokenizer, training corpus, validation split or optimizer moments.
- Preserve the latest checkpoint; do not reset or rewrite saved weights.
- Default learning rate is 0.0005; user-selected supported values take precedence over stale checkpoint settings.
- Keep CPU fallback available.
- WebGPU remains experimental until parity and target-device tests pass.
- Keep the dataset memory bounded and preserve SHA-256 validation.
- Increment the website version for UI changes.
- Do not provision cloud services or upload user data.

## Review Focus

- Legacy checkpoint has learningRate=0.001 while the UI default is 0.0005: selected setting must win.
- Evaluation/diagnostic promise rejects while training is active: classify and recover or stop with a persisted checkpoint.
- Browser suspends or terminates a worker: report loss of heartbeat and resume from latest checkpoint.
- WebGPU adapter/device is unavailable or lost: CPU fallback must remain possible without losing state.
- Range fetch is slow, out of order, aborted, or corrupt: bounded queue must preserve index ordering and integrity checks.

---

### Task 1: Learning-rate precedence and worker failure classification

**Files:**
- Modify: `index.html`
- Modify: `neural-worker-v02149.js`
- Test: add regression coverage under `tests/`

**Interfaces:**
- UI sends the currently selected learning rate in the load-model request.
- Worker reports fatal errors separately from recoverable evaluation/diagnostic warnings.

- [ ] Add a regression test proving a saved 0.001 value does not override a selected 0.0005.
- [ ] Add a regression test proving recoverable diagnostic rejection does not silently clear the running state.
- [ ] Run both tests and verify they fail for the expected reason.
- [ ] Change the load-model request to use the current UI selection and do not overwrite the selector from stale checkpoint metadata.
- [ ] Add structured error classification, run ID, update count and checkpoint status to worker messages.
- [ ] On recoverable diagnostic failure, emit a warning and resume the training scheduler; on fatal compute/data errors, persist the latest state and report a clear stop.
- [ ] Run worker and checkpoint regression suites.

### Task 2: Dataset stream throughput

**Files:**
- Modify: `dataset-range-loader.js`
- Modify: `index.html`
- Test: `tests/test_dataset_range_loader.cjs`, `tests/test_dataset_range_loader_indexeddb.cjs`

**Interfaces:**
- `streamSplit(split, onBlock, signal, options)` accepts bounded concurrency and an in-flight byte budget.
- Blocks are delivered to the consumer in corpus order even if fetched concurrently.

- [ ] Add tests for ordered delivery, bounded concurrency, byte-budget enforcement, abort and digest failure.
- [ ] Verify tests fail against the current serial loader.
- [ ] Implement a small bounded prefetch queue (default concurrency 3; configurable down to 1 on constrained devices).
- [ ] Keep each block's SHA-256 and expected-length validation before it reaches the worker.
- [ ] Batch worker handoffs where safe, without unbounded message queues.
- [ ] Run all loader and full-corpus parity tests.

### Task 3: WebGPU training backend

**Files:**
- Create: `webgpu-training-backend.js`
- Modify: `neural-worker-v02149.js`
- Modify: `index.html`
- Test: add WebGPU shader/dispatch and fallback tests under `tests/`

**Interfaces:**
- Backend contract: `initialize(options)`, `trainBatch(batch)`, `readState()`, `writeState(state)`, `dispose()`.
- Initialization returns a structured capability result; unavailable WebGPU is not a fatal app error.
- GPU resources are worker-owned and never exposed to the UI.

- [ ] Write tests for unsupported navigator.gpu, null adapter, device loss and CPU fallback.
- [ ] Write a deterministic single-batch CPU/GPU parity test with explicit numeric tolerance.
- [ ] Implement feature detection, adapter/device acquisition, required-limit checks, error scopes and device.lost handling.
- [ ] Port the existing MLP's forward pass, backpropagation and AdamW update into WGSL compute kernels while preserving parameter layout and optimizer semantics.
- [ ] Add bounded batch sizing based on adapter limits and available memory signals.
- [ ] On device loss, checkpoint latest state, dispose invalid GPU resources and resume through CPU backend.
- [ ] Keep WebGPU experimental until CI parity passes and real iPad testing confirms stability.

### Task 4: Long-running session and checkpoint recovery

**Files:**
- Modify: `index.html`
- Modify: `neural-worker-v02149.js`
- Test: add worker lifecycle and checkpoint recovery tests.

- [ ] Add heartbeat and last-progress timestamps independent of validation progress.
- [ ] Add explicit pause/resume and safe-boundary checkpoint messages.
- [ ] Add worker restart recovery from the latest checkpoint, including AdamW moments, optimizer step and random state.
- [ ] Make browser visibility/suspension limitations visible without claiming the page can keep running while suspended.
- [ ] Verify manual stop, max-step stop, recoverable evaluation error, worker crash and resume scenarios.

### Task 5: UI polish and training health

**Files:**
- Modify: `index.html`

- [ ] Improve responsive hierarchy for the training panel and settings without altering the graph.
- [ ] Add backend/device status, dataset stream progress, heartbeat, last checkpoint and recoverable warning indicators.
- [ ] Keep controls usable on narrow touch screens with clear focus states and readable contrast.
- [ ] Increment the visible website version and update cache-busting worker URLs.
- [ ] Run HTML/JS checks and the complete runtime test suite.

### Task 6: Cloud-training boundary

**Files:**
- Create: `docs/architecture/cloud-training-contract.md`
- Modify: `index.html` only if a non-functional explanatory status is needed.

- [ ] Specify provider-neutral submit/status/cancel/checkpoint interfaces, authentication boundaries, dataset access policy and model artifact handling.
- [ ] Keep local browser training as the default.
- [ ] Do not create cloud resources, credentials, billing or data transfers in this change.

### Task 7: Final verification

- [ ] Run every existing test and every new regression test.
- [ ] Inspect Git diff for accidental model, corpus, validation or graph changes.
- [ ] Confirm saved-checkpoint compatibility and no destructive migration.
- [ ] Inspect GitHub Actions results for the exact branch commit.
- [ ] Only then open a pull request and report the exact verification scope.
