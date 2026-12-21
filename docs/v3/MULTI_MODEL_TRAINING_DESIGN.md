# Sherlock AI V3 — category-separated multi-model training

Status: isolated experimental foundation. It is not connected to the production V2.1 trainer and cannot start production training.

## Goal

V3 creates an independent group of models for each dataset category. The first phase uses four model copies per category. Every copy in a group trains only on that category's training split. All four copies are evaluated against the same held-out validation split; the best copy is recorded for that category. Category groups remain separate until the user explicitly asks to combine them.

Later, each category can expand from four copies to eight. The expansion does not mix category datasets and does not merge weights automatically.

## Initial category registry

| Category | Dataset | Training / validation / test | Licence |
|---|---|---|---|
| Conversation | Existing Sherlock V2.1 | 47,650 / 3,983 / not supplied | Mixed; retain source-level provenance |
| Mathematics | MetaMathQA; GSM8K test only | 395,000 MetaMathQA rows with deterministic held-out validation; GSM8K test reserved for final evaluation | MIT |
| Science | AI2 ARC Challenge + Easy | Original train / validation / test splits | CC BY-SA 4.0 |
| Commonsense reasoning | CommonsenseQA | 9,741 / 1,221 / 1,140 | MIT |
| Logical reasoning | bAbI NLI | 20 configs × 1,000 / 500 / 500 | BSD |
| Coding | MBPP full | 374 / 90 / 500 | CC BY 4.0 |

Exact upstream commit pins, split counts and notes are recorded in data/v3/category-catalog.json. These are research candidates: they have not yet been downloaded, transformed, deduplicated or approved for production training.

### Existing task families

The existing classifier's arithmetic, percentages, unit conversions, word problems and number sequences map into Mathematics. Letter/instruction tasks remain a planned Instruction Following category. Conversation remains separate. V3 adds Science, Commonsense Reasoning, Logical Reasoning and Coding.

## Model topology

Six initial categories mean 24 independent model copies: four for each category. The orchestration engine defaults to one active model at a time on the current hosted CPU runner. This avoids running 24 workers simultaneously and exhausting CPU or memory. Parallelism can only increase after resource tests.

## Concrete model split design

The split is **by dataset category first, then by independent model copy**. It is not one model per dataset source, and it is not six datasets mixed into one training stream.

```text
                         V3 shared bootstrap
                 one architecture + one tokenizer
                     one immutable base checkpoint
                                  |
          +-----------------------+-----------------------+
          |                       |                       |
     Conversation             Mathematics              Science
     4 independent            4 independent            4 independent
     model copies             model copies             model copies
     same chat corpus         same maths corpus        same science corpus
          |                       |                       |
     compare on chat          compare on maths          compare on science
     validation only          validation only           validation only
          |                       |                       |
     best chat model          best maths model          best science model

          +-----------------------+-----------------------+
          |                       |                       |
   Commonsense reasoning    Logical reasoning             Coding
     4 independent            4 independent            4 independent
     model copies             model copies             model copies
     same CS corpus           same logic corpus        same coding corpus
          |                       |                       |
   compare on CS validation  compare on logic validation compare on coding validation
          |                       |                       |
     best CS model            best logic model          best coding model

             Six category winners remain six separate models.
                 No cross-category weight merge in V3 phase 1.
```

### Exact allocation

| Category group | Model copies | Shared training data within group | Comparison set |
|---|---:|---|---|
| Conversation | 4 | Conversation train split | Conversation validation |
| Mathematics | 4 | Mathematics train split | Mathematics validation |
| Science | 4 | Science train split | Science validation |
| Commonsense reasoning | 4 | Commonsense train split | Commonsense validation |
| Logical reasoning | 4 | Logical train split | Logical validation |
| Coding | 4 | Coding train split (MBPP + approved APPS records) | Coding validation |

Initial target is **24 independent copies** when all six category corpora pass readiness checks. Each category is its own group. The four copies in a group see the same immutable train/validation dataset revisions; only model ID, random seed, shuffle/order and optimiser state differ. A model never receives another category's data.

### What is shared and what is separate

- Shared and immutable: architecture/parameter layout, tokenizer vocabulary and fingerprint, bootstrap checkpoint, checkpoint schema, and the category dataset revision within each group.
- Separate per model: parameter buffers after training begins, optimiser state, random seed, data-order state, step counter, checkpoint URI and validation result.
- Separate per category: corpus manifest, train/validation/test shards, evaluation scorecard and best-copy pointer.
- Bounded scheduling: one model trains at a time on the current hosted CPU runner. Four-way or 24-way parallelism is not enabled until measured CPU and memory tests justify it.
- Round comparison: all four copies receive the same update budget and are scored on the same validation split. Lower validation loss wins; accuracy is the tie-breaker. Test data remains untouched for final evaluation.

### Readiness and start gate

A category is not trainable merely because its corpus counter is non-zero. It must have a built and validated manifest, verified provenance/checksums, non-empty train and validation splits, a completed shared V3 tokenizer fingerprint, and an explicitly approved compatible V3 bootstrap checkpoint. Until those gates pass, it remains `candidate` and no model roster is created for it.

### Expansion to eight copies

The later expansion creates copies 05–08 within each existing category group, with new stable seeds and separate optimiser/checkpoint state. It does not change the category dataset, combine groups, or replace the original four results. Compare all eight within the same category and retain all checkpoints.

## Compatibility contract

All model copies must use one immutable base checkpoint, identical model architecture and parameter layout, one global V3 tokenizer/fingerprint, one checkpoint format and compatibility ID. Each copy receives an independent random seed, data order and optimiser state. Each category has its own dataset revision and category-only training input.

Starting from the same base checkpoint preserves parameter correspondence for a possible future merge experiment. Category-specific tokenizers are prohibited because token IDs must align.

## Training round

1. Validate the category dataset manifests and strict train/validation/test separation.
2. Create four copies per ready category from the same immutable base checkpoint.
3. Train each copy for the same update budget (initial experiment: 500 updates).
4. Evaluate only against that category's validation split.
5. Save each copy's latest checkpoint with category, round, dataset revision, architecture, tokenizer, seed, step and checksum metadata.
6. Rank models within each category by validation loss (lower is better), then accuracy as a tie-breaker.
7. Record the best model for each category without deleting the other three.
8. Keep final test splits untouched until a separate final evaluation.

## Merge policy

Merging is disabled in this phase. The engine has no implicit merge operation. The user must explicitly ask to add category models together. Before implementing merging, test tensor layouts, compare candidate merge methods, and prove the merged result does not regress on every category's held-out evaluation. Preserve each category's best checkpoint independently.

## Dataset quality and licensing gates

- Pin upstream repositories to immutable commits.
- Preserve source attribution and licence terms per source and per record.
- Never train on validation or test splits.
- Do not ingest GSM8K train alongside MetaMathQA: MetaMathQA says it is augmented from GSM8K/MATH training data.
- Deduplicate normalized prompts and prompt/answer pairs.
- Reject malformed, excessively long, PII-bearing or unsuitable records.
- Record source provenance and SHA-256 checksums for every output shard.
- SciQ is excluded because its metadata says CC BY-NC 3.0. OpenBookQA is excluded while its licence is unknown. CodeSearchNet is excluded while its 'other' licence and code provenance remain unresolved.

## Implementation boundary

scripts/v3/multi-model-training-engine.cjs is an adapter-based orchestration core. It validates model rosters, enforces category-only data references, runs copies with bounded concurrency, validates metrics/checkpoint compatibility and selects the best copy per category. The actual V3 dataset builder and an adapter for the existing neural worker are separate integration steps. This engine is not wired into the production workflow and does not modify V2.1 weights, checkpoints, optimiser settings or controls.
