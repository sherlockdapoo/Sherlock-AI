# Sherlock AI public human conversation corpus v2

Training: **28,500** examples. Validation: **2,200** examples. Total: **30,700**.
Full source rows scanned: **605,867**.

Training and validation are stored as independent UTF-8 shards no larger than 256 KiB.
Each split has a provenance JSONL sidecar. manifest.json contains pinned source revisions, counts and SHA-256 checksums.
AUDIT_REPORT.md records full scan and rejection counts. ATTRIBUTION.md records source licences.
Only actual human-to-human dialogue sources are selected; source test splits are not imported.
