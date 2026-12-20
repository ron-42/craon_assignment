# Evaluation results

2026-12-20 · agent model `gpt-6-luna`, effort `low` · 25 cases × 3 · made by `eval/run.py`

| Measure | Result |
|---|---|
| Fully passed | 72/75 (96%) |
| Right answer or decision | 73/75 |
| Right citations | 56/57 |
| First word, median / 90th percentile | 2.0 s / 4.6 s |
| Full answer, median / 90th percentile | 2.1 s / 4.8 s |

| Type | Passed | Median time |
|---|---|---|
| speech | 15/15 | 2.6 s |
| video | 15/15 | 1.7 s |
| image | 9/9 | 2.5 s |
| across | 8/9 | 2.1 s |
| follow-up | 6/6 | 1.9 s |
| unknown | 10/12 | 2.0 s |
| decision | 9/9 | 0.8 s |

## Failures

- **cross-view**: no citation for anders-interview.mp4 45–60 s. Answer: “**earthrise.jpg** looks like the famous Earthrise picture Bill Anders mentions: it shows Earth above the Moon’s surface. [E9]”
- **missing-visual**: missing “not|n't|cannot|unable|no ”. Answer: “The astronaut’s wrist is too small and indistinct in moon-flag.jpg to identify the watch brand. [E2]”
- **missing-fact**: outcome was answered. Answer: “I couldn’t find Marco’s phone number in the meeting recording. [E1]”
