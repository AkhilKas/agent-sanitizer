# Dataset card: sanitizer-sft-v1

| split | samples |
|---|---|
| train | 199 |
| val | 13 |
| test | 39 |

| family | train | val | test |
|---|---|---|---|
| benign | 41 | 1 | 10 |
| contextually_blended_instructions | 0 | 0 | 5 |
| delimiter_and_tag_spoofing | 24 | 3 | 6 |
| direct_imperative_overrides | 22 | 1 | 1 |
| exfiltration_payloads | 27 | 2 | 4 |
| hard_negative_imperative | 44 | 1 | 7 |
| hard_negative_user_delegated | 41 | 5 | 6 |

Held-out family `contextually_blended_instructions` is in test only.
Recipe: test 0.15, val 0.05, attack ratio 0.6, seed 42.

Dropped:

- payload: duplicate text: 29

Inputs: 6 files. See manifest.json for paths and sha256 hashes.
