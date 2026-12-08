# Public conversation corpus v1 — full row audit

Generated: 2026-12-08T18:53:52Z
Training examples: **19,150**
Validation examples: **1,783**
Total selected: **20,933**

## Source results

| Source | Licence | Train | Validation | Rows scanned | Candidates |
|---|---|---:|---:|---:|---:|
| oasst1 | Apache-2.0 | 4,667 | 237 | 88,838 | 10,325 |
| oasst2 | Apache-2.0 | 1,930 | 353 | 135,174 | 13,713 |
| prosocial | CC-BY-4.0 | 4,500 | 700 | 140,652 | 23,678 |
| helpsteer2 | CC-BY-4.0 | 7,412 | 393 | 21,362 | 11,799 |
| soc2508 | CC-BY-4.0 | 641 | 100 | 1,181 | 985 |

## Rejection counts

### oasst1

- candidate examples: 10,325
- deleted or synthetic: 869
- duplicate prompt across sources or splits: 5,034
- empty or too short: 13
- exact duplicate pair: 267
- flagged by source labels: 10,942
- high toxicity metadata: 43
- math content: 1,770
- near duplicate prompt: 112
- non english: 47,533
- normalised empty: 8
- orphan or bad role order: 4,984
- possible personal data or link: 717
- repeated character noise: 27
- rows scanned: 88,838
- too long: 43
- unsuitable content: 174
- unsupported markup: 3

### oasst2

- candidate examples: 13,713
- deleted or synthetic: 2,644
- duplicate prompt across sources or splits: 6,350
- empty or too short: 15
- exact duplicate pair: 4,928
- flagged by source labels: 21,082
- high toxicity metadata: 49
- low information response: 2
- math content: 2,407
- near duplicate prompt: 138
- non english: 70,661
- normalised empty: 14
- orphan or bad role order: 7,651
- possible personal data or link: 963
- repeated character noise: 45
- rows scanned: 135,174
- too long: 87
- unsuitable content: 237
- unsupported markup: 3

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
- duplicate prompt across sources or splits: 3,848
- empty or too short: 4
- exact duplicate pair: 13
- low quality ratings: 6,553
- math content: 1,796
- near duplicate prompt: 126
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
