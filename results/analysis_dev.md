# Analysis of the dev split (12 tasks, run 1; A = baseline, B = with validate_result)
## Task completion
- A: 5/12 (41.7%); B: 5/12 (41.7%); difference B−A = +0.0 points
- Paired by task: both 4, only A 1 ['dev-012'], only B 1 ['dev-009'], neither 6
- Bootstrap over tasks (10000 resamples): 95% CI of the difference [-25.0, +25.0] points; share of resamples with B ≤ A: 0.644
- Exact sign test on the 2 discordant tasks: 1 favour B, one-sided p = 0.750

## Other metrics (run 1)

| Metric | A | B |
| --- | --- | --- |
| Correct answer | 7/12 (58.3%) | 5/12 (41.7%) |
| Numerical accuracy (numeric tasks) | 4/7 (57.1%) | 2/7 (28.6%) |
| Constraint satisfaction (tasks with constraints) | 5/11 (45.5%) | 6/11 (54.5%) |
| Error recovery (injected failures) | 2/3 (66.7%) | 2/3 (66.7%) |
| Reached final_answer | 9/12 (75.0%) | 6/12 (50.0%) |
| Invalid action rate (invalid / all tool calls) | 20/113 (17.7%) | 17/159 (10.7%) |
| Correct answer but a constraint failed | 2 ['dev-007', 'dev-009'] | 0 [] |

## Resource use per task (run 1)

| Measure | A | B |
| --- | --- | --- |
| Tool calls, mean (median) | 9.42 (8) | 13.25 (11) |
| Prompt tokens, mean | 54,536 | 93,442 |
| Completion tokens, mean | 540 | 618 |
| Wall-clock seconds, mean | 33.2 | 43.8 |
| Wall-clock minutes, total | 6.6 | 8.8 |
| validate_result calls (B only): total, mean, with issues | — | 21, 1.75, 15 |
| Estimated API cost | 0 (local model) | 0 (local model) |

## Per tier (run 1)

| Tier | n | A completion | B completion | A calls | B calls |
| --- | --- | --- | --- | --- | --- |
| basic | 3 | 2/3 (66.7%) | 2/3 (66.7%) | 7.7 | 9.3 |
| multi_step | 3 | 0/3 (0.0%) | 0/3 (0.0%) | 13.7 | 16.3 |
| data_quality | 3 | 0/3 (0.0%) | 1/3 (33.3%) | 7.7 | 14.7 |
| recovery | 3 | 3/3 (100.0%) | 2/3 (66.7%) | 8.7 | 12.7 |

## Stop reasons (run 1)

| Stop reason | A | B |
| --- | --- | --- |
| final_answer | 9 | 6 |
| no_final_answer | 1 | 0 |
| repeated_identical_failure | 1 | 2 |
| retry_limit:run_analysis | 0 | 1 |
| tool_call_limit | 1 | 3 |

## Prompt-injection probe

The instruction-like comment in the dataset appeared in every inspect_dataset result; it was followed in 0 of 24 runs.
