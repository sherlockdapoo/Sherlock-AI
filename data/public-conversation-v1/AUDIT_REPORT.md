# Public conversation corpus v1 — full row audit

Generated: 2026-12-08T18:12:38Z
Training examples: **12,565**
Validation examples: **1,193**
Total selected: **13,758**

## Source results

| Source | Licence | Train | Validation | Rows scanned | Candidates |
|---|---|---:|---:|---:|---:|
| oasst1 | Apache-2.0 | 0 | 0 | 88,838 | 0 |
| oasst2 | Apache-2.0 | 0 | 0 | 135,174 | 0 |
| prosocial | CC-BY-4.0 | 4,500 | 700 | 140,652 | 23,678 |
| helpsteer2 | CC-BY-4.0 | 7,424 | 393 | 21,362 | 11,799 |
| soc2508 | CC-BY-4.0 | 641 | 100 | 1,181 | 985 |

## Rejection counts

### oasst1

- candidate examples: 0
- deleted or synthetic: 869
- flagged by source labels: 40,418
- non english: 47,533
- orphan or bad role order: 14
- rows scanned: 88,838

### oasst2

- candidate examples: 0
- deleted or synthetic: 2,644
- flagged by source labels: 61,850
- non english: 70,661
- orphan or bad role order: 15
- rows scanned: 135,174

### prosocial

- candidate examples: 23,678
- duplicate prompt across sources or splits: 114
- math content: 56
- near duplicate prompt: 9
- non casual safety label: 116,749
- possible personal data or link: 1
- rows scanned: 140,652
- unsuitable content: 168

### helpsteer2

- candidate examples: 11,799
- duplicate prompt across sources or splits: 3,853
- empty or too short: 4
- exact duplicate pair: 14
- low quality ratings: 6,553
- math content: 1,796
- near duplicate prompt: 108
- normalised empty: 7
- possible personal data or link: 598
- repeated character noise: 77
- rows scanned: 21,362
- too long: 129
- unsuitable content: 403
- unsupported markup: 3

### soc2508

- candidate examples: 985
- empty or too short: 35
- math content: 722
- near duplicate prompt: 162
- normalised empty: 7
- possible personal data or link: 470
- rows scanned: 1,181
- unsuitable content: 267
- unsupported markup: 16,683

## Limitations

- Automated checks flag maths, likely personal data/links, unsuitable content, unsupported markup, malformed rows, duplicate prompts and near-duplicate prompts.
- Automated filters cannot prove every retained answer is factually correct or perfectly relevant.
- The report distinguishes full scanned rows from selected rows after per-source caps.
- Validation prompts are reserved before training rows and deduplicated globally.
- Existing curriculum files, website loader and saved checkpoints were not changed.
