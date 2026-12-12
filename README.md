# Sherlock AI website v0.23.6

## Current release — cloud training dashboard and public conversation corpus v1

- Website: **v0.23.6**
- Default home: **Cloud Training command centre**. The former Neural Lab remains available as a local fallback under `Local Lab (legacy)`.
- Cloud trainer: the existing 167,008-parameter JavaScript neural worker runs headlessly on GitHub-hosted CPU runners; the approved v1 dataset and AdamW configuration are unchanged.
- Training sessions: up to **345 minutes each**, with up to **three automatically chained sessions**. The workflow is manual-only and does not start on pushes.
- Cloud telemetry: the runner publishes training/validation loss, accuracy, examples/sec, optimizer step and checkpoint metadata to Supabase. The website polls status every five seconds; report samples are recorded approximately every ten seconds and at evaluation events.
- Persistent model weights: private Supabase Storage bucket `sherlock-model-checkpoints`, with latest and previous checkpoint objects. GitHub Actions artifacts remain a 30-day recovery/transfer fallback.
- Cloud storage setup: add the Supabase project’s **legacy `service_role` key** as the GitHub Actions repository secret `SUPABASE_SERVICE_ROLE_KEY`. Never add it to website JavaScript, the repository, or a chat message. Until this secret is configured, the runner still trains and saves GitHub artifacts, but private cloud weight uploads and live Supabase reports remain disabled.
- Dashboard controls link to the GitHub Actions workflow. To pause, cancel the active run in GitHub Actions so the runner can stop at a checkpoint boundary; resume using that workflow run ID and checkpoint session.
- Active Neural Lab dataset: **Sherlock AI public conversation corpus v1**
- Training: **19,150 conversations** across 34 shards.
- Held-out validation: **1,783 conversations** across 3 separate shards.
- Combined: **20,933 conversations**; the source audit scanned **387,207 rows** across five datasets.
- Scope: English everyday conversation and instruction-following. Maths content is excluded by the corpus filtering pipeline.
- Main Neural Lab loader: a pinned schema-v2 range index describes **470 record-aligned byte ranges** across the 37 shards. Each requested block is fetched with HTTP Range, checked for the expected length and SHA-256 digest, and checked against Content-Range when that header is exposed.
- Main Neural Lab cache budgets: **1 MiB in-memory** and **32 MiB IndexedDB**. The loader streams blocks sequentially through a two-pass worker protocol (token counting, then encoding) with back-pressure.
- Memory note: raw corpus blocks are not assembled into one full page buffer in the Neural Lab. The worker does retain compact typed token arrays for the complete training and validation corpus during training; this is streamed acquisition, not fully out-of-core training.
- Standalone Playground 1.34: read-only generation page using the same corpus revision and current worker. Its separate loader still downloads and assembles the shard buffers, so it has a higher startup-memory footprint than Neural Lab.
- Model: **167,008 parameters**, 48-token context, 12-dimensional embeddings, 96 hidden units, 1,024-token vocabulary.
- Optimizer defaults: **AdamW**, learning rate **0.0005**, weight decay **0.0001**, batch size **32**. Training is unlimited by default.
- The latest checkpoint is restored and saved as the current model; the best family-balanced checkpoint is stored separately and is not substituted when Stop is pressed.
- Loss charts preserve the complete update/evaluation timeline, decimate only for display, catch up when progress messages skip sample boundaries, and ignore missing GPU loss readbacks rather than plotting them as zero.
- Auxiliary worker-message failures no longer terminate an active training run; training-loop failures still report an explicit error and preserve the latest checkpoint.
- WebGPU is the default Neural Lab backend. Each run must pass a deterministic CPU/GPU numerical parity check (absolute tolerance 0.0001) before GPU training starts; unsupported devices, parity failures and device loss fall back to CPU.
- WebGPU now reduces batch gradients directly into the parameter-gradient buffer, removing the ~21.4 MiB per-example gradient scratch allocation. Unsampled batches submit without a blocking CPU loss readback; loss is sampled every five updates. Model and AdamW state still synchronize every 10 updates.
- The Supabase project used for checkpoint storage is on the Free plan. Cloud weight uploads use a private bucket; no paid GPU provider is provisioned.
- The conversation-corpus dataset revision and model compatibility namespace keep older incompatible checkpoints preserved rather than loading them into this model.


## Cloud training

Open the [Sherlock AI Cloud Training workflow](https://github.com/sherlockdapoo/Sherlock-AI/actions/workflows/sherlock-cpu-cloud-training.yml) and select **Run workflow**. Choose one to three sessions. For a fresh run, leave the previous run ID blank; to resume, enter the previous workflow run ID and the session that contains its latest checkpoint.

The dashboard at https://sherlockdapoo.github.io/Sherlock-AI/ opens on Cloud Training. It shows the latest GitHub Actions state and, after the storage secret is configured, live metrics and persistent checkpoint metadata. Use **Pause / stop safely** to open the GitHub Actions run. Cancelling a run requests a safe worker stop and latest checkpoint; resume from the uploaded artifact or private cloud checkpoint.

### Enable private cloud storage and telemetry

In GitHub, open **Settings → Secrets and variables → Actions → New repository secret**. Name it `SUPABASE_SERVICE_ROLE_KEY` and paste the project's legacy `service_role` key from the Supabase Dashboard API settings. Do not put this key in `index.html`, commit it, or share it in chat. The website uses only the public legacy anon key for read-only status; the runner uses the secret to write status and private checkpoint objects.

The Supabase project and private bucket have already been prepared. Until the repository secret is added, GitHub Actions artifacts continue to work as the checkpoint fallback, but persistent private uploads and detailed live reports are unavailable.

## Historical releases and experiments

The remaining sections below document earlier curriculum and model versions. Their old data and worker files are retained only where archived experiment pages or historical notes still reference them.

## Historical model v0.19.0 upgrade
- The expanded model uses a 48-token context, 12-dimensional embeddings and 96 hidden neurons (167,008 trainable parameters).
- Its checkpoint namespace is separate from v0.18.5, so the earlier 70,704-parameter model remains untouched and available in browser storage.
- The v0.19.0 model started untrained and used the v0.18.5 curriculum. It is preserved as an older checkpoint; it is not compatible with the v0.19.1 tokenizer and dataset.

## Model v0.19.1 — conversation learning
- Keeps the 167,008-parameter architecture but adds a seventh training family for ordinary conversation.
- Adds 700 training conversations and 100 held-out validation conversations, including greetings and common question/response patterns.
- Greetings are routed to the neural language model. There is no hardcoded greeting answer.
- Uses a new dataset revision and checkpoint namespace because the tokenizer is rebuilt from the expanded corpus. The previous v0.19.0 checkpoint remains preserved.
- A fresh training run is required before this model can generate useful conversation. The examples provide training material; they do not guarantee fluent responses.

## Training
Open https://sherlockdapoo.github.io/Sherlock-AI/, choose Neural Lab, and press Start neural training. Training runs locally in a background worker until Stop is pressed. Stop requests a final evaluation and checkpoint save. Keep the page open during a long run; mobile browsers may pause background tabs or suspend work when the device sleeps.

## Data revisions
The v0.18.5 curriculum adds 3,000 training examples and 60 held-out validation examples to v0.18.4, including 1,500 focused letter-ordering examples and 30 held-out letter-ordering tests. Older base and supplement files remain unchanged. v0.18.5 uses a separate dataset cache and checkpoint namespace. The previous v0.18.4 checkpoint is preserved in browser storage but is not automatically loaded: the expanded dataset can change tokenizer ID ordering, so reusing its weights without a verified vocabulary mapping could corrupt the model.

## Scope
The v0.18.5 language-focused examples concentrate on exact preservation and alphabetical ordering of five distinct letters, with separate held-out letter combinations. Deterministic letter ordering is an explicit algorithmic capability, not evidence that the neural model has learned general character-level reasoning. Evaluate neural language generation separately with fresh benchmark questions.


### v0.21.35 — Playground curriculum synchronisation
- Updated the separate Playground to restore the current v0.18.5 checkpoint (including the best checkpoint fallback).
- Playground now loads and combines all four training and four validation curriculum files, matching the Neural Lab vocabulary and dataset revision v0.18.8 cache identity.
- This fixes the stale v0.18.2-only Playground model path; it does not alter saved model weights or trigger retraining.


### v0.21.35 — Minimum meaningful Playground continuation
- Text generation now waits for at least five whitespace-separated output tokens before EOS is permitted, preventing an immediate empty continuation.
- Deterministic maths and letter-order handlers remain unchanged. Decoder-only change; no retraining or checkpoint rewrite.


### v0.21.35 — Generation stop-rule correction
- Corrected the whitespace counter used by the five-word minimum EOS guard, ensuring it counts actual word boundaries.
- Updated worker cache keys. No checkpoint or training-data changes.


### v0.21.35 — Unique worker filename cache bypass
- Added `neural-worker-v02135.js` as an identical copy of the verified v0.21.34 worker, which contains no `hasMinimumOutputWords` references.
- Updated the main Neural Lab and Playground to load the uniquely named worker file, bypassing any stale cached `neural-worker.js` response.
- No model weights, training data, or checkpoints were changed; no retraining is required.


### v0.21.39 — Generation v2 constrained decoding
- Filters digit-only tokens and percentage terms in ordinary prose unless the prompt asks for numeric or percentage content.
- Prevents newline-only continuations, stray closing brackets, repeated punctuation, and punctuation before the first words.
- Uses alphabetic word counts for the minimum output threshold and can stop after a completed sentence.
- Normalises spacing around punctuation. These are decoding heuristics, not new learned knowledge; the saved checkpoint and curriculum are unchanged, and no retraining is required.


### v0.21.39 — generation quality guard
- Filters stray standalone numbers and percentage fragments from non-numeric prompts.
- Replaces very short or punctuation-heavy fragments with a clear learning-status message rather than displaying them as completed answers.
- Does not modify model weights, training data, or checkpoints.


## Question routing — v0.21.39
- Sherlock classifies prompts before answering: percentage, arithmetic, letter sorting, number sequence, unit conversion, word problem, general question, or text continuation.
- Supported percentage/arithmetic, letter sorting, simple arithmetic/geometric sequences, common metric/time conversions, and simple two-number word problems use deterministic specialist solvers.
- Unsupported or ambiguous cases fall back to the trained neural language model. The Playground displays the detected question type and whether a specialist solver or neural generation produced the answer.
- This is an inference-time routing update. It keeps the v0.19.0 checkpoint architecture and existing saved model compatible; no retraining is required for the router itself.
- Specialist solvers are intentionally limited: unsupported unit pairs, complex sequences, or ambiguous word problems fall back to neural generation rather than guessing.


### v0.21.40 — Training scheduler optimisation
- The training worker now processes four training batches per worker task before yielding to the browser event queue, instead of scheduling a separate task after every batch.
- Validation still runs at the same 50-step interval and in the same chunked slices. Batch size, optimizer, learning rate, model architecture, training examples, and checkpoint layout are unchanged.
- This reduces scheduler overhead while retaining regular opportunities for Stop and progress messages to be handled. Actual speed gains depend on the device and browser and must be measured during a run.


### v0.21.41 — Greeting intent routing
- Added a narrow greeting classifier for common standalone greetings such as “Hi”, “Hello”, “Hey”, and time-of-day greetings.
- These prompts receive a concise greeting response through a deterministic response handler rather than the still-limited neural language generator.
- This is a routing improvement, not evidence that the neural model has learned general conversational ability. No retraining is required.


## v0.21.44 — Neural conversation learning

- Neural model label: v0.19.1 (same 167,008-parameter architecture as v0.19.0).
- Added the v0.18.6 conversation supplement: 700 training conversations and 100 separate held-out validation conversations.
- Expanded Balanced Learning from six to seven equally sampled task families. The seventh family contains ordinary conversation prompts and responses, including greetings.
- Removed the deterministic greeting response. Greetings now use the neural language model like other conversational prompts.
- Updated the dataset revision to `sherlock-conversation-curriculum-v0189-2026-11`.
- Updated checkpoint namespace and record version so v0.19.0 checkpoints remain preserved and are not loaded with the changed tokenizer.
- **A fresh training run is required.** The new dataset changes vocabulary and training targets. Existing v0.19.0 training results remain in the old checkpoint.
- Conversation quality is not guaranteed by adding examples alone; it must be measured after training on held-out prompts.


## v0.21.44 — finite training targets
- Neural Lab now includes a Training target selector: unlimited, 1, 5, 10, 25, or 50 corpus passes.
- Ten corpus passes is selected by default. The page calculates the update limit from the loaded assistant-response training-target token count and batch size, then sends that finite limit to the worker.
- The worker enforces the limit relative to the current run and performs its normal stop/evaluation/checkpoint path when reached. Stop remains available for early stopping.
- The Playground uses the same versioned worker file; its interface version is 1.10.
- This changes training controls only. It does not alter the neural architecture, dataset, tokenizer, or checkpoint namespace, and it does not require resetting existing model weights.


## v0.21.44 — training throughput
- Increased the training batch from 32 to 64 examples per optimizer update.
- This amortizes the full AdamW parameter-update and gradient-normalisation passes across twice as many examples. The training target calculation automatically uses the new batch size.
- Kept four batches per worker slice to preserve periodic event-loop yields and Stop responsiveness.
- This is an algorithmic throughput trade-off, not a measured speed claim. Larger batches may change convergence behaviour; compare validation loss/accuracy rather than assuming quality improves.
- Model architecture, parameter count, tokenizer, datasets, and checkpoint namespace are unchanged. Existing trained weights remain compatible; no model reset is required.
- Playground 1.11 uses the matching v0.21.44 worker.


## v0.21.45 — Generation Intelligence v2: corpus-learned context

- Builds bigram and trigram continuation statistics from the assistant-response training targets when the dataset is loaded.
- During generation, blends matching corpus continuation probabilities with the neural model's next-token probabilities. Trigram context is preferred when sufficiently observed; otherwise it backs off to a unigram-context continuation.
- The index is built from the existing training corpus on-device. No fixed greeting answers or prompt-to-answer mappings are added.
- The response route reports **neural + corpus-learned context** when the index is available. Specialist maths, conversion, sequence and letter solvers remain separate.
- Neural architecture, parameter count, tokenizer, dataset, and checkpoint namespace are unchanged. Existing v0.19.1 weights remain compatible; no reset or retraining is required.
- This is a hybrid decoding improvement, not a new neural architecture. Its effect on sentence quality must be tested against the same prompts before claiming a measured improvement.
- Main website: **v0.21.45**. Playground: **1.12**. Worker: `neural-worker-v02145.js`.


## v0.21.46 — Longer context for generation

- Extends the corpus-learned continuation index from one- and two-token context to three-token context.
- Generation prefers a three-token continuation when at least two training examples support it, then backs off to shorter contexts.
- The neural next-token probabilities remain part of the blend; no fixed responses or prompt-answer lookup rules are introduced.
- This is a decoding improvement, not a new neural architecture or a guarantee of fluent output. Test prompts against v0.21.45 to measure the effect.
- Existing v0.19.1 model weights and checkpoint namespace remain compatible. The context index is rebuilt from the already loaded training corpus.
- Main website: **v0.21.46**. Playground: **1.13**. Worker: `neural-worker-v02146.js`.


## v0.21.47 — Generation Intelligence v3: repetition and local grammar controls

- Strengthens the recent-word repetition penalty and blocks an immediate duplicate word such as “you you”.
- Adds a small local grammar guard so common articles (a, an, the) are followed by a word rather than punctuation or another space.
- Keeps the neural next-token model and corpus-context blend; these are decoding constraints, not new learned weights or a substitute for training.
- Existing v0.19.1 checkpoints remain compatible. No reset or retraining is required for this decoder update.
- Main website: **v0.21.47**. Playground: **1.14**. Worker: `neural-worker-v02147.js`.
- Output fluency must be evaluated with the same prompts; these constraints do not guarantee grammatical or meaningful responses.


## v0.21.48 — Neural-only conversational fallback and visual refinement

- Ordinary conversation and text-generation prompts continue through the trained neural language model; specialist arithmetic, conversion, sequence, and letter-ordering operations remain explicitly separate.
- Removed the fixed generic sentence that previously replaced short or weak neural outputs. The generator now returns only tokens sampled from the model; it does not substitute a canned fallback reply.
- Reduced the forced minimum length before sentence punctuation/end-of-sequence from five words to three, allowing the model's learned stopping probabilities to have more influence. This may produce shorter outputs and does not guarantee fluency.
- Added responsive visual refinements to the main site and Playground using the existing midnight, blue, and green palette. No palette colours were changed; the browser theme colour now matches the existing dark background.
- Main website: **v0.21.48**. Playground: **1.15**. Worker: `neural-worker-v02148.js`.
- Existing model architecture, training corpus, tokenizer, and checkpoint namespace are unchanged. No retraining is required for these inference and presentation changes.

## v0.21.49 — Live generation inspector and token-level diagnostics

- Adds a live Playground inspector showing the exact tokenized prompt sent to the model, detected task type, generation route, and unknown-token rate.
- Streams each generated token to the interface and displays the decoder's top five next-token candidates with relative scores at each step.
- Improves mixed greeting-plus-question classification, blocks malformed alphanumeric tokens such as a word fused with a digit when the prompt is non-numeric, and rejects multi-character punctuation tokens. It does not insert a replacement answer.
- Shows the partial response while generation is running, rather than only after completion.
- The trace reports observable inputs and model outputs; it does not claim to expose hidden thoughts, intent, or consciousness.
- Specialist arithmetic, percentage, sequence, conversion, and letter-ordering routes are explicitly labelled as specialist solvers; ordinary language prompts remain on the trained neural generator.
- Adds brief worker yields during generation so the browser can render the live trace and remain responsive.
- Main website: **v0.21.49**. Playground: **1.16**. Worker: neural-worker-v02149.js.
- No model architecture, checkpoint namespace, or saved weights are changed by this diagnostics feature.


## v0.21.50 — Playground trace placement fix

- Adds the Live Model Trace directly to the standalone Playground page, immediately below Latest output, where users can actually see it.
- Connects the Playground to the worker's existing generation-start and generation-step events, displaying tokenized input, detected task, generation route, unknown-token coverage, top-five next-token candidates, and the partial generated draft.
- Keeps the established midnight, blue, and green colour palette.
- Main website: **v0.21.50**. Playground: **1.17**. Uses the existing v0.21.49 worker with a refreshed cache key; no model weights or checkpoint data are changed.

## v0.21.51 — Trace diagnostics correction

- Corrects the Playground inspector's unknown-token percentage: the worker already reports a percentage, so the UI now displays it without multiplying by 100 again.
- Makes invisible candidate tokens explicit as `[SPACE]`, `[NEWLINE]`, `[TAB]`, or `[EMPTY]` so the next-token trace can be interpreted.
- Playground: **1.18**. Existing model weights and generation behaviour are unchanged.

## v0.21.52 — Model prediction diagnostics

- The Playground now separates the model's raw neural next-token ranking from the ranking after corpus-context bias and decoding constraints.
- The live trace lists previously unknown input tokens, allowing vocabulary coverage issues to be identified directly.
- Playground: **1.19**. Main website: **v0.21.52**.
- No trained weights were changed. This release improves observability so the next model-quality change can be based on measured evidence rather than guesswork.

## v0.21.53 — Article spacing decoder fix

- Fixed a generation constraint that incorrectly prohibited a space after the articles `a`, `an`, and `the`.
- This rule caused adjacent tokens to be concatenated (for example, `a` + `and` became `aand`, and `the` + `and` became `theand`).
- Spaces after articles are now allowed; punctuation directly after an article remains blocked.
- Main website: **v0.21.53**. Playground: **1.20**.
- No training data or model weights were changed.

## Public conversation dataset — 2026-12-08

Sherlock now has a separate **conversation-only corpus**. We scanned **387,207 source rows** across five public datasets, applied the quality filters, removed duplicates across sources, and combined the accepted examples into one training file and one held-out validation file.

- **19,150 training examples**
- **1,783 validation examples**
- **20,933 examples total**
- **60,500** candidates after initial row checks; **39,363** remained after cross-source deduplication; per-source caps produced the final corpus.
- The combined text files are about **27 MiB**. The original source archives are not bundled into the website.

### Sources and licences

| Source | Licence | How it is used |
|---|---|---|
| OpenAssistant OASST1 | Apache 2.0 | English human-written assistant conversation trees |
| OpenAssistant OASST2 | Apache 2.0 | Additional English human-written multi-turn conversations |
| ProsocialDialog | CC BY 4.0 | Only examples labelled casual |
| NVIDIA HelpSteer2 | CC BY 4.0 | Responses with strong helpfulness, correctness and coherence ratings |
| SOC-2508 | CC BY 4.0 | Small synthetic multi-turn conversation supplement |

This is a **mixed-licence compilation**, not one newly relicensed dataset. Each retained row has its source, original ID and licence in the provenance files. The complete attribution rules are in [ATTRIBUTION.md](data/public-conversation-v1/ATTRIBUTION.md).

The row audit rejected maths-related examples, duplicate and near-duplicate prompts, malformed conversations, low-quality replies, unsupported media markup, and unsuitable or privacy-sensitive rows. It found **6,751 maths-pattern matches** across the scanned sources. Automated filters cannot guarantee that every retained answer is factually correct, so the report records the checks and their limitations.

**The corpus is merged but not activated.** The current website loader still validates the older seven-family curriculum, including maths families and fixed example counts. I have left that loader, the live website, tokenizer and saved checkpoints unchanged rather than silently switching the training setup.

See the [corpus README](data/public-conversation-v1/README.md), [full row audit](data/public-conversation-v1/AUDIT_REPORT.md), and [source attribution register](data/public-conversation-v1/ATTRIBUTION.md).

## Public conversation corpus build status

<!-- PUBLIC_CONVERSATION_CORPUS_STATUS_START -->
**Full scan and merge completed:** 19,150 training rows and 1,783 validation rows (20,933 total), from 5 contributing sources.

The source splits were scanned, filtered, deduplicated and combined in data/public-conversation-v1/. Every retained row has source/licence provenance. Maths content was excluded. The corpus has mixed licences; see the attribution register. The active website loader and saved checkpoints were not changed.

See the corpus README, full audit report, and licence register under data/public-conversation-v1/.
<!-- PUBLIC_CONVERSATION_CORPUS_STATUS_END -->
