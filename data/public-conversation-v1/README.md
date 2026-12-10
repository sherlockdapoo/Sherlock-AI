# Sherlock AI public conversation corpus v1

- Training: 19,150 examples across 34 independently fetchable shards.
- Validation: 1,783 examples across 3 separate held-out shards.
- Total: 20,933 conversations.
- Maths content is excluded by the corpus filtering pipeline.
- Each shard is at most 768 KiB and preserves complete conversation boundaries.
- `manifest.json` records pinned source revisions, counts, byte sizes and SHA-256 checksums.
- `range-index.json` describes 470 record-aligned byte ranges, each no larger than 65,536 bytes.
- `*.provenance.jsonl` preserves source, licence, split and original row ID for every selected example.
- `AUDIT_REPORT.md` records source scan and rejection statistics.
- `ATTRIBUTION.md` records source licences and attribution.

## Main Neural Lab loading

The main Neural Lab fetches the immutable schema-v2 range index, then requests one indexed byte range at a time from Supabase Storage. Each response must be HTTP 206, have the exact indexed byte length and match its SHA-256 digest. If CORS exposes `Content-Range`, the loader checks that too.

The browser loader uses a 1 MiB in-memory cache and a 32 MiB IndexedDB cache. It streams the corpus to the worker in two sequential passes: first to count tokens and build the vocabulary, then to encode the compact training arrays. The worker retains the complete compact token arrays during training, so this reduces raw-corpus buffering in the page but is not fully out-of-core training.

The standalone Playground is a separate read-only generation page. It still downloads and assembles the complete shard buffers before initializing its worker.

No monolithic `train.txt` or `validation.txt` files are generated.
