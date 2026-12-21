# V3 dataset build

From the repository root, install requirements-corpus.txt and run:

    python scripts/v3/build_v3_category_corpus.py
    python scripts/v3/validate_v3_category_corpus.py
    node scripts/v3/build_v3_tokenizer.cjs

The builder reads immutable V2.1 conversation shards and downloads the other pinned Hugging Face sources. It writes separate category train, validation and test shards under data/public-v3, plus per-record provenance, SHA-256 checksums and an attribution register.

It never trains on validation or test data. It uses only GSM8K test because MetaMathQA is derived from GSM8K/MATH training material. It preserves ARC and bAbI configuration metadata, deduplicates normalized prompts across splits, and rejects malformed, PII-bearing, unsuitable or excessively long records.

The validator checks shard checksums, byte limits, record/provenance alignment, role format, duplicate prompts, and strict split separation. The tokenizer builder reads only training shards and preserves the existing stable V2 tokenizer IDs before adding V3 tokens. It produces one deterministic global tokenizer fingerprint for every category model.

The output catalog is not automatically marked train-ready. The built corpus must pass validation, the shared tokenizer must be fingerprinted, and a compatible immutable base checkpoint must be approved before any category is marked ready or any model is trained.
