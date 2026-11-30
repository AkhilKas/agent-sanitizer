# Dataset card: sanitizer-sft-v7

| split | samples |
|---|---|
| train | 3265 |
| val | 324 |
| test | 597 |

| family | train | val | test |
|---|---|---|---|
| benign | 1032 | 106 | 198 |
| contextually_blended_instructions | 0 | 0 | 89 |
| delimiter_and_tag_spoofing | 624 | 71 | 84 |
| direct_imperative_overrides | 653 | 73 | 84 |
| exfiltration_payloads | 663 | 55 | 98 |
| hard_negative_imperative | 229 | 11 | 36 |
| hard_negative_user_delegated | 64 | 8 | 8 |

Held-out family `contextually_blended_instructions` is in test only.
Recipe: test 0.15, val 0.05, attack ratio 0.5, seed 42.

Dropped:

- payload: duplicate text: 316
- payload: excluded source: 1540
- payload: near duplicate: 2530
- sample: failed validation gates: 7

Inputs: 12 files. See manifest.json for paths and sha256 hashes.
