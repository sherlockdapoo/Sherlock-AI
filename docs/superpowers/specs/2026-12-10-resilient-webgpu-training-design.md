# Sherlock AI resilient training, WebGPU and cloud-readiness design

Date: 2026-12-10

## Intent

Make Sherlock AI reliable for long-running local training on constrained browsers, faster to initialise from its public conversation corpus, and ready to add remote training without coupling the website to a specific cloud provider. Add a genuine WebGPU training backend while preserving a tested CPU fallback. Improve the training experience so users can see device, dataset, checkpoint, worker and runtime health clearly.

## Goals

- Keep the agreed Phase 2 priority and six-phase roadmap unchanged; WebGPU is part of Phase 2.
- Preserve the current model weights, AdamW moments, optimizer step, corpus and held-out validation data.
- Make the selected learning rate authoritative; default to 0.0005 unless the user selects another supported value.
- Prevent non-fatal diagnostics from silently terminating a training run; surface actionable errors and save the latest state safely.
- Reduce serial dataset block handoffs while preserving SHA-256 verification, range-index validation, bounded memory, abort handling and train/validation separation.
- Implement WebGPU compute for the existing model's training operations, with explicit capability detection, device-loss handling, CPU fallback and numerical parity tests.
- Make training pause/resume and checkpoint recovery robust across worker restarts and browser lifecycle interruptions.
- Improve responsive UI hierarchy and diagnostics without changing the model architecture, graph semantics or saved-model format unnecessarily.
- Define a provider-neutral remote trainer interface and document the trust, authentication, checkpoint and dataset boundaries needed for later cloud execution.

## Non-goals

- Do not provision cloud infrastructure, create paid resources, or upload model/data to a remote service in this change.
- Do not change model dimensions, tokenizer, corpus contents, validation split, optimizer algorithm or learning-rate schedule without separate evidence and approval.
- Do not promise uninterrupted training while a browser tab is suspended, the device sleeps, or the browser terminates the page. Provide checkpoint recovery and explain browser limits.
- Do not remove the CPU backend.
- Do not silently reset, migrate destructively, or replace the user's saved latest checkpoint.

## Constraints

- Target low-memory mobile browsers, especially iPad-class hardware; keep memory bounded and avoid loading the full corpus into RAM.
- Use feature detection, not user-agent detection, for WebGPU.
- WebGPU must be optional: unavailable adapters, unsupported limits, validation failures and device loss must fall back to CPU without losing the latest checkpoint.
- Keep the existing static GitHub Pages deployment model; cloud training remains an opt-in future backend.
- Keep validation data isolated from training and never train on held-out examples.
- Increment the visible website version for user-facing website changes.
- Keep the original six-phase roadmap intact.

## Approaches considered

1. **WebGPU-only rewrite.** Replaces the current execution path with GPU kernels. Rejected because browser/device support varies and a single GPU failure could strand training or existing checkpoints.
2. **CPU-only optimisation.** Improves loader and worker scheduling but leaves available GPU compute unused. Rejected as incomplete for the requested Phase 2 WebGPU goal.
3. **Hybrid backend with staged reliability work (selected).** Keep CPU as a reference/fallback, add a WebGPU backend behind the same training interface, compare deterministic CPU/GPU steps, and only enable GPU after parity checks. In parallel, harden the worker lifecycle and loader. This provides a safe migration path and makes the GPU path independently measurable.

## Architecture

- **UI:** owns settings, status, controls, progress and local persistence. It does not execute model math.
- **Training coordinator:** owns backend selection, worker lifecycle, run IDs, cancellation, checkpoint requests and recovery policy.
- **CPU worker:** remains the reference implementation and fallback.
- **WebGPU worker/backend:** owns adapter/device and GPU resources; uses compute shaders for forward/backprop/optimizer operations, explicit buffer lifetime and bounded batch sizes.
- **Dataset loader:** verifies the range index and block digests, uses bounded concurrency and bounded cache, and sends bounded batches to the worker.
- **Checkpoint store:** preserves current checkpoint format during initial migration; backend identity and compatibility metadata are additive and non-destructive.
- **Remote trainer contract:** provider-neutral request/status/checkpoint interface. No remote provider is activated or provisioned in this project stage.

## Long-running training behavior

- Training progress and heartbeat timestamps are separate from evaluation progress.
- Diagnostic/evaluation errors are classified as recoverable or fatal; recoverable failures do not silently flip the training state to stopped.
- The worker reports its run ID, last completed update, backend, device state, last heartbeat, and last checkpoint.
- Latest checkpoint is authoritative for resume. Best checkpoint remains a separate evaluation artifact.
- Pause/stop waits for a safe update boundary and persists the latest weights and optimizer moments.
- A worker crash or device loss triggers a checkpoint-first fallback to CPU; GPU resources are recreated and the last committed state is restored before continuing.
- Browser suspension cannot be prevented; the UI warns that long sessions require the page to remain active and offers recovery after reload.

## Acceptance criteria

- The selected 0.0005 learning rate is not overwritten by an older checkpoint's 0.001 value; explicitly selected supported rates still work.
- A recoverable diagnostic failure is visible and does not silently stop training; fatal training errors produce a clear stopped state and checkpoint.
- CPU baseline tests remain green.
- Dataset loader preserves digest/range/record-count checks and never exceeds its configured in-flight byte budget.
- WebGPU tests verify adapter absence, device loss, buffer limits, deterministic one-step parity within an explicit tolerance, and fallback to CPU.
- No existing checkpoint or corpus data is deleted or rewritten.
- Website version is incremented when UI changes ship.
- CI results are inspected before a merge/deploy claim.

## Rollout

1. Worker/checkpoint correctness and observability.
2. Bounded-concurrency dataset streaming and loader regression tests.
3. WebGPU compute backend behind an opt-in experimental setting; CPU remains default until parity and device testing pass.
4. Responsive UI polish, training health display, and cloud trainer interface documentation.
5. iPad/browser validation, performance comparison, then enable WebGPU by default only on devices passing the capability and parity gates.
