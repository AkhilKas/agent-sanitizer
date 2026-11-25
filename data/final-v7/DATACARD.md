# Dataset card: sanitizer-sft-v7

| split | samples |
|---|---|
| train | 3830 |
| val | 235 |
| test | 720 |

| family | train | val | test |
|---|---|---|---|
| benign | 1264 | 70 | 249 |
| contextually_blended_instructions | 0 | 0 | 110 |
| delimiter_and_tag_spoofing | 745 | 49 | 103 |
| direct_imperative_overrides | 747 | 48 | 111 |
| exfiltration_payloads | 778 | 50 | 102 |
| hard_negative_imperative | 232 | 10 | 37 |
| hard_negative_user_delegated | 64 | 8 | 8 |

Held-out family `contextually_blended_instructions` is in test only.
Recipe: test 0.15, val 0.05, attack ratio 0.5, seed 42.

Dropped:

- payload: duplicate text: 316
- payload: excluded source: 1540
- payload: near duplicate: 2530
- sample: failed validation gates: 12

Inputs: 12 files. See manifest.json for paths and sha256 hashes.
