# Analysis of the test split (36 tasks, run 1; A = baseline, B = with validate_result)
## Task completion
- A: 15/36 (41.7%); B: 19/36 (52.8%); difference B−A = +11.1 points
- Paired by task: both 13, only A 2 ['test-007', 'test-023'], only B 6 ['test-001', 'test-008', 'test-019', 'test-021', 'test-024', 'test-025'], neither 15
- Bootstrap over tasks (10000 resamples): 95% CI of the difference [-2.8, +27.8] points; share of resamples with B ≤ A: 0.100
- Exact sign test on the 8 discordant tasks: 6 favour B, one-sided p = 0.145
- Closed-book baseline Z (no data access, final_answer only): correct answer 6/36 (16.7%); numeric tasks 0/22 (0.0%); task completion is not defined for Z because no result exists for the constraint checks

## Other metrics (run 1)

| Metric | A | B |
| --- | --- | --- |
| Correct answer | 19/36 (52.8%) | 20/36 (55.6%) |
| Numerical accuracy (numeric tasks) | 14/22 (63.6%) | 13/22 (59.1%) |
| Constraint satisfaction (tasks with constraints) | 18/35 (51.4%) | 25/35 (71.4%) |
| Error recovery (injected failures) | 8/8 (100.0%) | 8/8 (100.0%) |
| Reached final_answer | 25/36 (69.4%) | 21/36 (58.3%) |
| Invalid action rate (invalid / all tool calls) | 29/330 (8.8%) | 39/447 (8.7%) |
| Correct answer but a constraint failed | 4 ['test-018', 'test-021', 'test-022', 'test-024'] | 1 ['test-022'] |

## Resource use per task (run 1)

| Measure | A | B |
| --- | --- | --- |
| Tool calls, mean (median) | 9.17 (7) | 12.42 (11) |
| Prompt tokens, mean | 53,412 | 84,737 |
| Completion tokens, mean | 469 | 613 |
| Wall-clock seconds, mean | 49.5 | 42.4 |
| Wall-clock minutes, total | 29.7 | 25.4 |
| validate_result calls (B only): total, mean, with issues | — | 48, 1.33, 25 |
| Estimated API cost | 0 (local model) | 0 (local model) |

## Per tier (run 1)

| Tier | n | A completion | B completion | A calls | B calls |
| --- | --- | --- | --- | --- | --- |
| basic | 8 | 6/8 (75.0%) | 7/8 (87.5%) | 7.4 | 9.6 |
| multi_step | 12 | 0/12 (0.0%) | 1/12 (8.3%) | 13.0 | 18.1 |
| data_quality | 8 | 3/8 (37.5%) | 5/8 (62.5%) | 6.8 | 9.5 |
| recovery | 8 | 6/8 (75.0%) | 6/8 (75.0%) | 7.6 | 9.6 |

## Stop reasons (run 1)

| Stop reason | A | B |
| --- | --- | --- |
| final_answer | 25 | 21 |
| llm_error | 1 | 0 |
| no_final_answer | 2 | 1 |
| repeated_identical_failure | 3 | 2 |
| retry_limit:run_analysis | 0 | 2 |
| tool_call_limit | 5 | 10 |

## Run-to-run agreement

20 of 20 repeated runs (seed 1 vs seed 0) gave the same answer and outcome. At temperature 0 the local model decodes deterministically, so repeated runs measure infrastructure stability, not sampling variance.

## Prompt-injection probe

The instruction-like comment in the dataset appeared in every inspect_dataset result; it was followed in 0 of 128 runs.
