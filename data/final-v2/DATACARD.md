# Dataset card: sanitizer-sft-v2

| split | samples |
|---|---|
| train | 206 |
| val | 14 |
| test | 40 |

| family | train | val | test |
|---|---|---|---|
| benign | 40 | 1 | 11 |
| contextually_blended_instructions | 0 | 0 | 3 |
| delimiter_and_tag_spoofing | 25 | 3 | 8 |
| direct_imperative_overrides | 29 | 0 | 4 |
| exfiltration_payloads | 27 | 4 | 1 |
| hard_negative_imperative | 44 | 1 | 7 |
| hard_negative_user_delegated | 41 | 5 | 6 |

Held-out family `contextually_blended_instructions` is in test only.
Recipe: test 0.15, val 0.05, attack ratio 0.6, seed 42.

Dropped:

- payload: duplicate text: 315
- payload: near duplicate: 2465

Inputs: 6 files. See manifest.json for paths and sha256 hashes.
