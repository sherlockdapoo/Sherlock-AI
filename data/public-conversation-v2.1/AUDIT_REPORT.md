# Sherlock AI public conversation corpus v2.1 — merge audit

Generated: 2026-12-13T00:00:00Z

## Combined totals

| Measure | V1 | V2 | V2.1 |
|---|---:|---:|---:|
| Training examples | 19,150 | 28,500 | **47,650** |
| Validation examples | 1,783 | 2,200 | **3,983** |
| Total examples | 20,933 | 30,700 | **51,633** |
| Training shards | 34 | 54 | **88** |
| Validation shards | 3 | 5 | **8** |
| Source rows scanned | 387,207 | 605,867 | **993,074** |

## Source register

| Source | Licence | Train | Validation | Rows scanned |
|---|---|---:|---:|---:|
| oasst1 | Apache-2.0 | 4667 | 237 | 88838 |
| oasst2 | Apache-2.0 | 1930 | 353 | 135174 |
| prosocial | CC-BY-4.0 | 4500 | 700 | 140652 |
| helpsteer2 | CC-BY-4.0 | 7412 | 393 | 21362 |
| soc2508 | CC-BY-4.0 | 641 | 100 | 1181 |
| taskmaster1_woz | CC-BY-4.0 | 5000 | 400 | 5507 |
| taskmaster2 | CC-BY-4.0 | 8000 | 600 | 17304 |
| redial | CC-BY-4.0 | 3500 | 300 | 10006 |
| ami_meetings | CC-BY-4.0 | 5000 | 400 | 108502 |
| claire_english | CC-BY-SA-4.0 | 7000 | 500 | 464548 |

## Merge and integrity checks

- V1 source audit: 387,207 rows scanned; 20,933 retained examples.
- V2 source audit: 605,867 rows scanned; 30,700 retained examples.
- V2's original audit explicitly deduplicated prompts against V1 and all V2 sources.
- V1 and V2 each report zero train/validation prompt overlap.
- All original shards are retained byte-for-byte; manifest sizes and SHA-256 values are carried forward.
- V1 and V2 provenance files are preserved independently, so source records are not rewritten or lost.
- Range-index blocks are carried forward and their shard paths are renumbered to make one sequential dataset.
- No original v1 or v2 data, training checkpoint, or source file is deleted.

## Limitations

The merge preserves the original audit decisions; it does not re-run the upstream source scans. Automated filters are imperfect and cannot guarantee factual correctness or the complete removal of personal data. Mixed-source licensing remains per-example; see ATTRIBUTION.md.
