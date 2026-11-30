# Dataset card: sanitizer-sft-v4

| split | samples |
|---|---|
| train | 632 |
| val | 52 |
| test | 106 |

| family | train | val | test |
|---|---|---|---|
| benign | 216 | 15 | 40 |
| contextually_blended_instructions | 0 | 0 | 12 |
| delimiter_and_tag_spoofing | 74 | 6 | 10 |
| direct_imperative_overrides | 65 | 9 | 9 |
| exfiltration_payloads | 84 | 8 | 8 |
| hard_negative_imperative | 129 | 6 | 19 |
| hard_negative_user_delegated | 64 | 8 | 8 |

Held-out family `contextually_blended_instructions` is in test only.
Recipe: test 0.15, val 0.05, attack ratio 0.6, seed 42.

Dropped:

- payload: duplicate text: 315
- payload: near duplicate: 2625
- sample: failed validation gates: 1

Inputs: 8 files. See manifest.json for paths and sha256 hashes.
