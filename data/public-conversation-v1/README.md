# Sherlock AI public conversation corpus v1

Training: 19,150 examples. Validation: 1,783. Maths content excluded.

- train-0001.txt, train-0002.txt, …: sequential training shards (maximum 768 KiB each; conversation boundaries are preserved).
- validation-0001.txt, …: separate held-out validation shards.
- *.provenance.jsonl: source, licence, split and original row ID for every example.
- manifest.json: pinned revisions, counts, per-shard sizes and SHA-256 checksums.
- AUDIT_REPORT.md: full row-scan and rejection report.
- ATTRIBUTION.md: source licences and attribution.

No monolithic train.txt or validation.txt files are generated. The active website loader and existing curriculum checkpoints remain unchanged until the streaming worker is integrated.
