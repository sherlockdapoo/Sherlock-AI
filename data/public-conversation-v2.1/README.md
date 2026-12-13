# Sherlock AI public conversation corpus v2.1

V2.1 is the combined, immutable-shard release of the previously audited v1 and v2 corpora.

- Training: **47,650** conversations.
- Validation: **3,983** held-out conversations.
- Total: **51,633** conversations.
- Source rows scanned across the two original builds: **993,074**.
- Sources: **10** public datasets.
- Shards: **88** training + **8** validation = **96**.
- Maximum shard size: **786,432 bytes**.
- Every original shard's bytes and SHA-256 checksum are preserved.
- Four provenance sidecars retain source and licence attribution for both original releases in the companion GitHub corpus directory. Their paths are recorded in manifest.json.

The v2 builder screened exact prompt duplicates against v1 before retaining v2 examples. The two releases' audited split boundaries are preserved. See AUDIT_REPORT.md and ATTRIBUTION.md.
