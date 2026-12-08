# Sherlock AI training data notice

## Active Neural Lab dataset: Sherlock public conversation corpus v1

The main Neural Lab now uses **19,150 training conversations** and **1,783 held-out validation conversations** (20,933 total). The corpus is split into 34 training shards and 3 validation shards. Maths problems are excluded from the intended corpus scope.

The corpus was assembled from five pinned public datasets. The per-source row counts and licences are:

| Source | Training | Validation | Licence |
|---|---:|---:|---|
| OpenAssistant OASST1 | 4,667 | 237 | Apache-2.0 |
| OpenAssistant OASST2 | 1,930 | 353 | Apache-2.0 |
| ProsocialDialog | 4,500 | 700 | CC BY 4.0 |
| NVIDIA HelpSteer2 | 7,412 | 393 | CC BY 4.0 |
| SOC-2508 | 641 | 100 | CC BY 4.0 |
| **Total** | **19,150** | **1,783** | Mixed-source compilation |

This compilation does not claim one blanket licence. Each selected row retains its source, licence, split and original row identifier in `data/public-conversation-v1/*.provenance.jsonl`. Read `data/public-conversation-v1/ATTRIBUTION.md` before redistributing the corpus.

## Filtering and split safeguards

The corpus build filters for English everyday conversation and instruction following. The pipeline excludes maths content, unsuitable content, probable personal data or links, malformed or incomplete role sequences, unsupported markup, low-information examples, and duplicates according to its documented checks. Automated filtering is not a guarantee that every retained statement is accurate or appropriate.

Source splits are kept separate, and prompt-level train/validation overlap is audited. The manifest pins source revisions and records each shard's example count, byte size and SHA-256 checksum. The website verifies each shard before accepting it and keeps validation data out of training.

## Runtime loading

The main website fetches one shard at a time (maximum 768 KiB), checks its size and SHA-256 digest, validates conversation turn structure, and assembles training and validation buffers separately. The worker then tokenizes the assembled dataset. This is chunked network acquisition, not yet fully out-of-core training.

Older synthetic curriculum files and archived experiment pages remain in the repository for historical compatibility; they are not the active Neural Lab dataset.
