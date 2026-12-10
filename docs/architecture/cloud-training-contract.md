# Cloud training contract

Status: design only. No cloud provider is selected or provisioned.

## Purpose

Define a provider-neutral boundary so the browser UI can submit, monitor, pause/cancel and recover a remote training job without embedding cloud-provider logic in the static GitHub Pages application.

## Interfaces

A future `RemoteTrainer` adapter should expose:

- `capabilities()` → supported model compatibility IDs, dataset revisions, accelerator types, maximum batch sizes, and checkpoint formats.
- `submitJob(request)` → immutable job ID and initial status.
- `getJob(jobId)` → state, progress, heartbeat, device/backend, last completed update, last checkpoint and structured error.
- `pauseJob(jobId)` / `resumeJob(jobId)` → safe-boundary control, not immediate process termination.
- `cancelJob(jobId)` → request graceful stop and checkpoint.
- `getCheckpoint(jobId)` → signed, short-lived download reference plus checksum and compatibility metadata.

## Submit request

The request should include:
- model compatibility ID and checkpoint format version;
- dataset revision and train/validation split identifiers;
- optimizer, learning rate, batch size, scheduler state and random state;
- latest checkpoint checksum and optional checkpoint upload reference;
- idempotency key to prevent duplicate jobs;
- explicit user-selected accelerator profile and maximum resource/time budget.

Do not send raw dataset contents in the job request. The remote worker should read only the approved dataset revision using a scoped, read-only credential or signed object URLs.

## Security and privacy

- Never put service-role keys, provider API keys or long-lived credentials in browser JavaScript, GitHub Pages, repository files or localStorage.
- Authenticate the user through a trusted server-side broker. Issue short-lived, scoped job tokens.
- Keep training and validation objects read-only for workers. The validation split must never be used for gradient updates.
- Checkpoint uploads must be encrypted in transit, checksummed, versioned and access-controlled.
- Do not upload a local model/checkpoint unless the user explicitly enables remote training and confirms that transfer.
- Log job metadata and errors, not prompts or conversation contents.
- Enforce quotas, maximum runtime and cancellation on the server side.

## Recovery semantics

- Latest checkpoint is authoritative for resume and includes weights, AdamW moments, optimizer step, random state, adaptive learning-rate counters and model/dataset compatibility.
- Best checkpoint is a separate evaluation artifact and must not replace the latest checkpoint automatically.
- A job is resumable only when model compatibility, dataset revision, tokenizer and checkpoint format match.
- A lost worker or accelerator resumes from the last committed checkpoint; report the number of updates since that checkpoint that may have been lost.

## Local/remote boundary

- Local browser training remains the default.
- The UI depends only on the provider-neutral contract.
- Provider adapters live behind the trusted service boundary; no provider SDK or secret is bundled into the static site.
- Cloud deployment, billing, storage and account linking are separate explicit decisions and are not performed by this design document.
