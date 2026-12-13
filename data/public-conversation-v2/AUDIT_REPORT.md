# Sherlock AI human conversation corpus v2 — full scan audit

Generated: 2026-12-13T01:27:48Z
Training examples: **28,500**
Validation examples: **2,200**
Total selected: **30,700**
Source rows scanned: **605,867**

| Source | Licence | Train | Validation | Rows scanned | Candidates | Error |
|---|---|---:|---:|---:|---:|---|
| taskmaster1_woz | CC-BY-4.0 | 5,000 | 400 | 5,507 | 92,039 | None |
| taskmaster2 | CC-BY-4.0 | 8,000 | 600 | 17,304 | 266,083 | None |
| redial | CC-BY-4.0 | 3,500 | 300 | 10,006 | 110,927 | None |
| ami_meetings | CC-BY-4.0 | 5,000 | 400 | 108,502 | 69,808 | None |
| claire_english | CC-BY-SA-4.0 | 7,000 | 500 | 464,548 | 5,373,730 | None |

## Rejection audit

### taskmaster1_woz

- candidate examples: 92,039
- conversations too short: 40
- duplicate prompt v1 or v2: 687
- math content: 390
- near duplicate prompt: 776
- normalised empty: 32
- possible personal data or link: 9,114
- reservoir dropped: 75,839
- reservoir kept: 16,200
- rows scanned: 5,507
- unsuitable content: 2,906

### taskmaster2

- candidate examples: 266,083
- conversations too short: 1
- duplicate prompt v1 or v2: 1,108
- math content: 2,053
- near duplicate prompt: 911
- normalised empty: 47
- possible personal data or link: 1,313
- reservoir dropped: 240,283
- reservoir kept: 25,800
- rows scanned: 17,304
- unsuitable content: 6,365

### redial

- candidate examples: 110,927
- conversations too short: 1
- duplicate prompt v1 or v2: 639
- empty or too short: 5
- math content: 76
- near duplicate prompt: 452
- normalised empty: 84
- possible personal data or link: 167
- repeated character noise: 20
- reservoir dropped: 99,527
- reservoir kept: 11,400
- rows scanned: 10,006
- unsuitable content: 2,649

### ami_meetings

- candidate examples: 69,808
- conversations scanned: 137
- duplicate prompt v1 or v2: 3
- empty or too short: 160
- low information response: 3
- math content: 1,764
- near duplicate prompt: 1,540
- reservoir dropped: 53,608
- reservoir kept: 16,200
- rows scanned: 108,502
- too long: 17
- unsuitable content: 359

### claire_english

- candidate examples: 5,373,730
- duplicate prompt v1 or v2: 2,067
- empty or too short: 1,478
- low information response: 14
- malformed transcripts: 5,486
- math content: 19,647
- near duplicate prompt: 619
- normalised empty: 52
- possible personal data or link: 252,809
- repeated character noise: 491
- reservoir dropped: 5,351,230
- reservoir kept: 22,500
- rows scanned: 464,548
- too long: 125
- unsuitable content: 31,584

## Quality and provenance

- Each row comes from a human-to-human dialogue source listed in manifest.json.
- Exact duplicates are checked against v1 and all v2 sources; near-duplicate prompts use 64-bit SimHash.
- Source test splits are not imported. Conversations are assigned wholly to one split.
- Automated filters are conservative but imperfect and cannot guarantee every answer is correct or free of all personal data.
- Mixed licences remain attached to each row. See ATTRIBUTION.md and the provenance sidecars.
- Existing v1 files and model checkpoints remain unchanged.
