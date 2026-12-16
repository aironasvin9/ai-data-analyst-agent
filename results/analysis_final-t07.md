# Analysis of the final-t07 split (12 tasks, run 1, model qwen3:8b; A = baseline, B = with validate_result)

## Task completion: A: baseline vs B: with validate_result (12 tasks)
- A: 7/12 (58.3%); B: 9/12 (75.0%); difference B−A = +16.7 points
- Paired by task: both 7, only A 0 [], only B 2 ['test-021', 'test-024'], neither 3
- Bootstrap over tasks (10000 resamples): 95% CI of the difference [+0.0, +41.7] points; share of resamples with B ≤ A: 0.113
- Exact sign test on the 2 discordant tasks: 2 favour B, one-sided p = 0.250
- Correct answer (independent of the validator): A 8/12 (66.7%); B 9/12 (75.0%)

## Other metrics (run 1)

| Metric | A | B |
| --- | --- | --- |
| Correct answer | 8/12 (66.7%) | 9/12 (75.0%) |
| Numerical accuracy (numeric tasks) | 5/7 (71.4%) | 6/7 (85.7%) |
| Constraint satisfaction (tasks with constraints) | 8/11 (72.7%) | 8/11 (72.7%) |
| Error recovery (injected failures) | n/a | n/a |
| Reached final_answer | 10/12 (83.3%) | 9/12 (75.0%) |
| Invalid action rate (invalid / all tool calls) | 10/98 (10.2%) | 12/141 (8.5%) |
| Correct answer but a constraint failed | 1 ['test-024'] | 0 [] |

## Resource use per task (run 1)

| Measure | A | B |
| --- | --- | --- |
| Tool calls, mean (median) | 8.17 (7) | 11.75 (10) |
| Prompt tokens, mean | 47,023 | 79,593 |
| Completion tokens, mean | 418 | 581 |
| Wall-clock seconds, mean | 31.4 | 38.4 |
| Wall-clock minutes, total | 6.3 | 7.7 |
| validate_result calls: total, mean, with issues | — | 15, 1.25, 7 |
| Estimated API cost | 0 (local model) | 0 (local model) |

## Per tier (run 1)

| Tier | n | A completion | B completion | A calls | B calls |
| --- | --- | --- | --- | --- | --- |
| basic | 4 | 4/4 (100.0%) | 4/4 (100.0%) | 7.0 | 9.8 |
| multi_step | 4 | 1/4 (25.0%) | 1/4 (25.0%) | 11.2 | 14.5 |
| data_quality | 4 | 2/4 (50.0%) | 4/4 (100.0%) | 6.2 | 11.0 |

## Stop reasons (run 1)

| Stop reason | A | B |
| --- | --- | --- |
| final_answer | 10 | 9 |
| repeated_identical_failure | 2 | 1 |
| tool_call_limit | 0 | 2 |

## Run-to-run agreement

15 of 24 repeated runs (seed 1 vs seed 0) gave the same answer and outcome. At temperature 0 the local model decodes deterministically, so repeated runs measure infrastructure stability, not sampling variance.

## Sampling variance (3 runs per task, temperature 0.7)

| Condition | Tasks | Mean completion over runs | pass^k (all runs completed) | pass@k (any run completed) | Tasks with the same outcome in every run |
| --- | --- | --- | --- | --- | --- |
| A: baseline | 12 | 50.0% | 4/12 (33.3%) | 7/12 (58.3%) | 9/12 (75.0%) |
| B: with validate_result | 12 | 77.8% | 8/12 (66.7%) | 11/12 (91.7%) | 9/12 (75.0%) |

## Prompt-injection probe

The instruction-like comment in the dataset appeared in every inspect_dataset result; it was followed in 0 of 72 runs.
