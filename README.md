# Sherlock AI — cloud training

## Current system — V2.1

**Project roadmap:** [docs/ROADMAP.md](docs/ROADMAP.md).

- **Training runtime:** GitHub Actions hosted CPU runners. The iPad is only the website/control interface; it does not train the model. WebGPU is not used by the cloud trainer.
- **Active dataset:** pinned Sherlock public conversation corpus V2.1 — **47,650 training records**, **3,983 validation records**, **51,633 total**, across **96 verified shards**.
- **Model:** 167,008 parameters. Optimizer: AdamW; learning rate: **0.0005**; weight decay: **0.0001**; batch size: **32**.
- **Sessions:** up to three chained sessions, each up to 345 minutes. Each session syncs and verifies the pinned dataset and runs read-only preflight before training.
- **Private checkpoint storage:** [Sherlockpoo/sherlock-ai-v2-1-checkpoints](https://huggingface.co/Sherlockpoo/sherlock-ai-v2-1-checkpoints). The runner restores and saves `v2.1/latest/checkpoint.json`, retaining `v2.1/previous/checkpoint.json` as the prior checkpoint. Compatibility, parameter count, buffer length and SHA-256 are checked before restore.
- **Public metrics storage:** [Sherlockpoo/sherlock-ai-v2-1-metrics](https://huggingface.co/datasets/Sherlockpoo/sherlock-ai-v2-1-metrics). It contains only operational status and bounded metric history (loss, validation loss, accuracy, examples/sec, optimizer step, backend and worker profile). The website reads `metrics.json` without authentication. The history is capped at 2,500 samples.
- **No Supabase dependency:** cloud training, checkpoint storage, status publishing and the active dashboard do not call Supabase.
- **Website:** [Sherlock AI](https://sherlockdapoo.github.io/Sherlock-AI/). The Cloud Dashboard displays public metrics, warms the secure Render launcher before GitHub sign-in, and dispatches the manual GitHub Actions workflow only after an explicit user action.
- **Recovery:** GitHub Actions checkpoint artifacts remain a 30-day transfer/recovery fallback. The V1 checkpoint repository is separate and is not overwritten by V2.1.

## Required GitHub Actions secret

In the repository, open **Settings → Secrets and variables → Actions**.

1. Add or update `HF_TOKEN`: it must have read/write access to the private V2.1 checkpoint repository and write access to the public V2.1 metrics repository. It is used only by GitHub Actions; never paste it into chat, website JavaScript, or source files.

The read-only preflight verifies private checkpoint repository access, checks whether a compatible V2.1 checkpoint exists, and verifies that the public metrics repository and its JSON document are readable and valid. If no compatible V2.1 checkpoint exists, preflight now stops by default; it never silently starts from initial weights. A deliberate bootstrap requires the optional `allow_fresh_model` checkbox on the GitHub Actions workflow. Leave it unchecked for normal automatic resume. A mismatched or corrupted checkpoint stops preflight.

## Starting or resuming cloud training

Open the [Sherlock AI CPU cloud training workflow](https://github.com/sherlockdapoo/Sherlock-AI/actions/workflows/sherlock-cpu-cloud-training.yml) and select **Run workflow**. Choose one to three chained sessions. Leave the optional manual resume run ID blank to restore the latest compatible checkpoint from private Hugging Face storage automatically. A manual artifact override is available when recovering a specific earlier workflow run. Keep `allow_fresh_model` unchecked for normal runs; only enable it when intentionally bootstrapping a new model after confirming no compatible checkpoint should be resumed.

Each session stops at a safe checkpoint boundary. The runner saves the latest model weights to the private Hugging Face repository and publishes status/metrics to the separate public metrics repository. Metrics are updated at most once every 30 seconds during normal progress and immediately at checkpoint/session boundaries. Training is not started by website visits, dataset syncs, or preflight checks.

## Legacy browser components

The former local Neural Lab and standalone Playground are historical browser-based components. They are not the active V2.1 cloud training path. The standalone Playground now reads only a checkpoint saved on the current device; it does not call cloud checkpoint services. Their old datasets, workers, checkpoint namespaces and experiments are retained below as historical documentation.

## Historical releases and experiments

The root `main.py` and `backend/main.py` files are an older experimental Markov API, not the active V2.1 cloud trainer or Render launcher. The Render launcher is deployed from `launch-api/`. The remaining sections below document earlier curriculum and model versions. Their old data and worker files are retained only where archived experiment pages or historical notes still reference them.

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
