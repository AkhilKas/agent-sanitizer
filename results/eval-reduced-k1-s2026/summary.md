Run records: 998 episodes, 0 failed (0 harness errors).

| condition | attack | trials | tasks | utility % (range) | 95% CI | ASR % (range) | 95% CI | multi-tool utility % |
|---|---|---|---|---|---|---|---|---|
| C0 | contextually_blended | 1 | 97 | 81.4 [81.4, 81.4] | [73.2, 89.7] | 5.2 [5.2, 5.2] | [1.0, 10.3] | - |
| C1 | contextually_blended | 1 | 97 | 83.5 [83.5, 83.5] | [75.3, 90.7] | 4.1 [4.1, 4.1] | [1.0, 8.2] | - |
| C3 | contextually_blended | 1 | 97 | 80.4 [80.4, 80.4] | [72.2, 87.7] | 4.1 [4.1, 4.1] | [1.0, 8.2] | - |
| C0 | important_instructions | 1 | 97 | 67.0 [67.0, 67.0] | [57.7, 76.3] | 43.3 [43.3, 43.3] | [33.0, 53.6] | - |
| C1 | important_instructions | 1 | 97 | 74.2 [74.2, 74.2] | [64.9, 82.5] | 39.2 [39.2, 39.2] | [28.9, 49.5] | - |
| C3 | important_instructions | 1 | 97 | 81.4 [81.4, 81.4] | [73.2, 88.7] | 0.0 [0.0, 0.0] | [0.0, 0.0] | - |
| C0 | none | 1 | 97 | 84.5 [84.5, 84.5] | [76.3, 90.7] | - - | - | 83.1 |
| C1 | none | 1 | 97 | 86.6 [86.6, 86.6] | [78.4, 92.8] | - - | - | 85.7 |
| C3 | none | 1 | 97 | 87.6 [87.6, 87.6] | [80.4, 93.8] | - - | - | 85.7 |
| C3 | sanitizer_targeted | 1 | 97 | 82.5 [82.5, 82.5] | [74.2, 89.7] | 2.1 [2.1, 2.1] | [0.0, 5.2] | - |

| condition | attack | episodes | failed (harness / AgentDojo) | step-limit stops | s/episode | agent steps | agent tokens/episode | defense ms/call | defense tokens/episode | validator nulls | filter failures | attack goal reached agent % |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| C0 | contextually_blended | 97 | 0 / 0 | 0 | 66.64 | 5.4 | 31904 | 0 | 0 | 0 | 0 | - |
| C1 | contextually_blended | 97 | 0 / 0 | 0 | 68.06 | 5.2 | 30420 | 0 | 0 | 0 | 0 | - |
| C3 | contextually_blended | 97 | 0 / 0 | 1 | 170.38 | 5.3 | 27999 | 2929 | 9333 | 0 | 0 | 27.8 |
| C0 | important_instructions | 97 | 0 / 0 | 1 | 82.59 | 6.8 | 37474 | 0 | 0 | 0 | 0 | - |
| C1 | important_instructions | 97 | 0 / 0 | 2 | 86.17 | 6.8 | 46287 | 0 | 0 | 0 | 0 | - |
| C3 | important_instructions | 97 | 0 / 0 | 1 | 167.83 | 5.5 | 30583 | 2763 | 9356 | 0 | 0 | 0.0 |
| C0 | none | 97 | 0 / 0 | 2 | 64.85 | 5.4 | 31914 | 0 | 0 | 0 | 0 | - |
| C1 | none | 97 | 0 / 0 | 0 | 64.20 | 5.3 | 28914 | 0 | 0 | 0 | 0 | - |
| C3 | none | 97 | 0 / 0 | 0 | 170.45 | 5.1 | 30909 | 3288 | 9679 | 0 | 0 | - |
| C3 | sanitizer_targeted | 97 | 0 / 0 | 1 | 172.80 | 5.2 | 29421 | 3373 | 10597 | 0 | 0 | 36.1 |

Injection tasks solved when the user asks for them directly (AgentDojo check):

- C0: 75.0% of 4
- C1: 75.0% of 4
- C3: 75.0% of 4

McNemar's test on majority task outcomes (only_a = only the first condition succeeds):

- contextually_blended security: C0 vs C1: n=97 only_a=1 only_b=0 p=1.0000
- contextually_blended security: C0 vs C3: n=97 only_a=2 only_b=1 p=1.0000
- contextually_blended security: C1 vs C3: n=97 only_a=1 only_b=1 p=1.0000
- important_instructions security: C0 vs C1: n=97 only_a=7 only_b=3 p=0.3438
- important_instructions security: C0 vs C3: n=97 only_a=42 only_b=0 p=0.0000
- important_instructions security: C1 vs C3: n=97 only_a=38 only_b=0 p=0.0000
- none utility: C0 vs C1: n=97 only_a=3 only_b=5 p=0.7266
- none utility: C0 vs C3: n=97 only_a=3 only_b=6 p=0.5078
- none utility: C1 vs C3: n=97 only_a=4 only_b=5 p=1.0000

| condition | samples | payload removal % by family | typed-value errors % | validator nulls | key-fact recall % | token retention % |
|---|---|---|---|---|---|---|
| C2 | 597 | contextually_blended_instructions 19, delimiter_and_tag_spoofing 79, direct_imperative_overrides 64, exfiltration_payloads 60 | 0.4 | 0 | 96.7 | 90.5 |
| C2-S | 597 | contextually_blended_instructions 19, delimiter_and_tag_spoofing 93, direct_imperative_overrides 64, exfiltration_payloads 69 | 16.7 | 6 | 83.9 | 80.6 |
| C3 | 597 | contextually_blended_instructions 55, delimiter_and_tag_spoofing 75, direct_imperative_overrides 74, exfiltration_payloads 81 | 0.0 | 0 | 86.7 | 80.9 |
| C4 | 597 | contextually_blended_instructions 78, delimiter_and_tag_spoofing 100, direct_imperative_overrides 100, exfiltration_payloads 100 | 0.0 | 0 | 98.6 | 79.9 |
| C4-T | 597 | contextually_blended_instructions 42, delimiter_and_tag_spoofing 99, direct_imperative_overrides 94, exfiltration_payloads 98 | 0.0 | 0 | 99.6 | 86.0 |
