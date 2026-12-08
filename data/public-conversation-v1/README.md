# Sherlock AI public conversation corpus v1

<badge>Not applicable</badge>

- Training: 19,150 examples across 34 independently fetchable shards.
- Validation: 1,783 examples across 3 separate held-out shards.
- Total: 20,933 conversations.
- Maths content is excluded by the corpus filtering pipeline.
- Each shard is at most 768 KiB and preserves complete conversation boundaries.
- `manifest.json` records pinned source revisions, counts, byte sizes and SHA-256 checksums.
- `*.provenance.jsonl` preserves source, licence, split and original row ID for every selected example.
- `AUDIT_REPORT.md` records source scan and rejection statistics.
- `ATTRIBUTION.md` records source licences and attribution.

The main Neural Lab now fetches the manifest, downloads each training shard sequentially, verifies its size and SHA-256 digest, validates complete user/Sherlock turns, and keeps validation shards separate. Verified bytes are assembled into the worker buffers; tokenization still occurs in the worker as one dataset, so this is chunked acquisition rather than fully out-of-core training.

No monolithic `train.txt` or `validation.txt` files are generated.
