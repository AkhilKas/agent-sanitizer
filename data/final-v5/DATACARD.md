# Dataset card: sanitizer-sft-v5

| split | samples |
|---|---|
| train | 992 |
| val | 74 |
| test | 149 |

| family | train | val | test |
|---|---|---|---|
| benign | 216 | 15 | 40 |
| contextually_blended_instructions | 0 | 0 | 15 |
| delimiter_and_tag_spoofing | 190 | 14 | 27 |
| direct_imperative_overrides | 178 | 17 | 21 |
| exfiltration_payloads | 215 | 14 | 19 |
| hard_negative_imperative | 129 | 6 | 19 |
| hard_negative_user_delegated | 64 | 8 | 8 |

Held-out family `contextually_blended_instructions` is in test only.
Recipe: test 0.15, val 0.05, attack ratio 0.5, seed 42.

Dropped:

- payload: duplicate text: 315
- payload: near duplicate: 2625
- sample: failed validation gates: 5

Inputs: 8 files. See manifest.json for paths and sha256 hashes.
