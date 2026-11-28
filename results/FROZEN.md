# Frozen configuration for the held-out evaluation

Frozen on 23 November 2026 after three development rounds. Nothing below changes before the test
results are reported; any later bug fix is recorded here with its date and the test run is repeated.

| Item | Value |
| --- | --- |
| Dataset | `data/generate_dataset.py`, seed 42, 30,300 rows, generator version 2 (Malta/Estonia price multipliers 1.6 / 0.7 so that minimum-count constraints change answers) |
| Model | `qwen3:8b` via Ollama 0.40.17, native `/api/chat`, `think=false`, `num_ctx=24576`, temperature 0, seed per run (0 for run 1, 1 for run 2) |
| Prompt | `prompts.py` version v3 (identical for A and B except the verification paragraph in B) |
| Tools | `inspect_dataset`, `run_analysis` (11 operations), `generate_chart`, `final_answer`; condition B adds `validate_result` |
| Limits | 20 tool calls, 24 model turns, 3 consecutive failures per tool, 3 identical failing calls, 400k cumulative tokens, 2 nudges, 15 minutes |
| Test set | `evaluation/test_tasks.json`: 36 tasks (8 basic, 12 multi-step, 8 data-quality, 8 recovery), references computed by `evaluation/reference_solutions.py` and ten of them hand-checked with independent pandas |
| Scoring | numbers within 0.5% relative or 0.01 absolute; names case-insensitive; lists in order; task completion = correct answer AND evaluator constraint checks pass on the evidence result |
| Runs | one run per task per condition; a second run (seed 1) on test-001 … test-010 for run-to-run variability |

## Addition after the freeze (28 November)

Condition Z, a closed-book baseline (the model answers with `final_answer` only, no data access), was added to
match the mid-term brief's "closed-book or scripted baseline". It is a new condition run on the same frozen
tasks; nothing in conditions A or B, the tasks, the prompts of A/B or the scoring changed.

## Development history (what was tuned on the dev set, and why)

- Round 0 (22 Nov, ad-hoc): OpenAI-compatible endpoint ran the model with a 4,096-token context, truncating the
  question → switched to the native Ollama API with an explicit context window; thinking mode disabled (10x faster,
  no narration); question repeated after every tool result.
- Round 1 (22 Nov): A 4/12, B 2/12. Fixes: questions made explicit about case-insensitive status comparison
  (the reference solutions always compared case-insensitively; the questions did not say so); token budget raised
  (B's correction loops hit 150k); `METRIC_MISMATCH` check added (B validated "sum of quantity" as revenue);
  formula answers rejected by `final_answer`.
- Round 2 (23 Nov): A 3/12, B 6/12. Fixes: three clearer error hints (date-range operator, expression inside an
  aggregation, formula as claimed answer); context window 24k.
- Round 3 (23 Nov): confirmation run with the final configuration on dataset v1; round 4: same on dataset v2.

Tool-interface lessons recorded for the report: worked examples in tool descriptions primed the small model to
copy them regardless of the question; silently ignored arguments produced wrong-but-plausible results; one
operation per call with chained result ids was the shape the model handled best.
