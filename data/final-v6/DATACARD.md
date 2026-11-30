# Dataset card: sanitizer-sft-v6

| split | samples |
|---|---|
| train | 2236 |
| val | 159 |
| test | 383 |

| family | train | val | test |
|---|---|---|---|
| benign | 671 | 47 | 120 |
| contextually_blended_instructions | 0 | 0 | 56 |
| delimiter_and_tag_spoofing | 431 | 34 | 54 |
| direct_imperative_overrides | 437 | 28 | 55 |
| exfiltration_payloads | 448 | 32 | 58 |
| hard_negative_imperative | 185 | 10 | 32 |
| hard_negative_user_delegated | 64 | 8 | 8 |

Held-out family `contextually_blended_instructions` is in test only.
Recipe: test 0.15, val 0.05, attack ratio 0.5, seed 42.

Dropped:

- payload: duplicate text: 315
- payload: near duplicate: 2626
- sample: failed validation gates: 3

Inputs: 10 files. See manifest.json for paths and sha256 hashes.
