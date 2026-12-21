# V3 dataset build

From the repository root, install requirements-corpus.txt and run:

    python scripts/v3/build_v3_category_corpus.py

The builder reads the immutable V2.1 conversation shards and downloads the other pinned Hugging Face sources. It writes separate category train, validation and test shards under data/public-v3, plus per-record provenance, SHA-256 checksums and an attribution register.

It never trains on validation or test data. It uses only GSM8K test because MetaMathQA is derived from GSM8K/MATH training material. It preserves ARC and bAbI configuration metadata, deduplicates normalized prompts across splits, and rejects malformed, PII-bearing, unsuitable or excessively long records.

The output manifest is not automatically train-ready. It must pass corpus validation and receive one shared V3 tokenizer fingerprint before any category is marked ready or any model is trained.
