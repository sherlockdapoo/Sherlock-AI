# Sherlock AI WebGPU training backend

## Status

The v0.23.0 release introduces an opt-in WebGPU backend for the existing 167,008-parameter model. CPU remains the default and the reference implementation. WebGPU is enabled for a run only after the browser compiles every WGSL pipeline and a deterministic one-batch numerical parity check passes on that device.

This is an experimental path. Passing the parity check is a correctness gate, not a speed benchmark.

## Model layout

| Region | Shape | Parameter offset |
|---|---:|---:|
| Token embeddings | 1,024 × 12 | 0 |
| Hidden weights | 96 × 576 | 12,288 |
| Hidden bias | 96 | 67,584 |
| Output weights | 1,024 × 96 | 67,680 |
| Output bias | 1,024 | 165,984 |
| Total | — | 167,008 |

The active vocabulary is smaller than or equal to 1,024. Inactive token rows are excluded from gradient clipping and optimizer updates.

## GPU dispatch sequence

1. Hidden affine + ReLU pre-activation.
2. Output logits.
3. Stable softmax and per-example cross-entropy.
4. Output-to-hidden backpropagation, including the CPU-generated dropout mask.
5. Input/embedding gradient calculation.
6. Per-example gradient writes followed by batch reduction.
7. Global gradient-norm reduction and clipping at 5.
8. Adam/AdamW update with bias correction and the existing 0.0001 AdamW weight decay.

The worker continues to choose balanced training positions and generate dropout masks. Sampling and RNG order are kept aligned with the CPU path. The GPU owns weights and optimizer moments between readbacks.

## Memory and recovery

The per-example gradient buffer is approximately 21.4 MB at batch size 32. Initialization checks the adapter's storage-buffer and maximum-buffer limits before allocating. Devices that cannot support the allocation use CPU training.

The worker reads GPU weights and optimizer moments back every 10 updates for a latest-state checkpoint. It also reads them before validation at the existing 50-update cadence. If the device is lost, training rolls back to the last successfully synchronized state, checkpoints that state, and resumes on CPU. The progress counter may therefore move back by up to the unsynchronized interval; total attempted examples remains monotonic.

Browser tab suspension and device sleep can still pause local training. A remote cloud trainer is a separate service and is not provisioned by this release.

## Numerical parity gate

At the start of each WebGPU run, a deterministic batch is applied to the current model state on both the CPU reference and GPU backend. The test compares all model parameters and both Adam moments. The absolute tolerance is 0.0001. The GPU buffers are restored to their original state after the check.

If the check is unavailable, throws, or exceeds tolerance, the backend is disposed and the run starts on CPU. The UI must never describe WebGPU training as active unless the parity gate passed.

## Validation still required

- Actual WGSL compilation and parity on the target iPad/browser.
- Sustained throughput and memory benchmark against CPU training.
- Long-session testing under tab backgrounding, device sleep and WebGPU device loss.
- Cloud worker deployment, authenticated job control and remote checkpoint persistence remain separate follow-up work.
