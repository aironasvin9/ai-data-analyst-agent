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

## Final-project extension (frozen 16 December 2026)

The mid-term experiment above is reused unchanged (traces in `results/traces/test/`, summaries snapshotted in
`results/midterm/`). The final project adds a second experiment on a new split, `evaluation/final_tasks.json`,
run from scratch so that every condition sees the same prompt and tools:

| Item | Value |
| --- | --- |
| Test set v2 (`final_tasks.json`, 58 tasks) | the 36 mid-term tasks, verbatim; 12 unanswerable tasks (test-037 … 046, 057, 058: 7 missing column, 4 period outside the data, 1 undefined metric; expected outcome = refusal; 12/58 = 20.7% meets the family brief's 20% minimum); 10 tasks of new question shapes that share no template with the development set (test-047 … 056, tier `novel`: lowest month, orders with several products, maximum line value, customers with ≥3 categories, categories above a threshold, pending lines by country, share of lines with quantity 5, lines per order, highest cancellation share, customers in several countries). Gold answers computed by new reference functions and four of them hand-checked with independent pandas |
| Prompt | v4 = v3 plus one rule in every condition: a question about a missing column, a period outside the data or an undefined quantity is answered with "cannot be answered", never with a guess or a 0. The closed-book prompt gets the same rule (it knows the schema and the date range) |
| Tool change (all conditions) | `inspect_dataset` now reports the parsed min/max of date columns, so an agent can see that the data cover 2024-10-01 to 2025-12-31 |
| New condition V | the ablation of B: identical tools and prompt structure, but `validate_result` returns only `{"valid": true/false}`; no codes, messages or suggestions. Tests whether the structured feedback content matters or whether a bare rejection is enough |
| Second model | `qwen3:14b`, conditions A and B, same tasks, prompt and limits; results folder `results/traces/final-14b/` |
| Scoring additions | answer type `refusal`: correct iff the final value declines to answer (regex over the value, no number or name); reported separately: correct refusals and fabricated answers on unanswerable tasks, wrong refusals on answerable tasks |
| Harness v2 (two fixes for failures found in the mid-term, applied to all conditions) | (a) a reply that writes `final_answer(...)` as text instead of a tool call is parsed as that call and counted in `totals.text_final_answers` (mid-term B test-023 lost a correct answer this way); (b) for a question that asks for a count of lines, reading the row count of a filtered result counts as the count (mid-term test-022 penalised both conditions). Under v2 the mid-term figures would be A 16/36, B 21/36 instead of 15/36 and 19/36 (test-022 for both, test-023 for B); the mid-term report keeps v1 |
| Sampling variance | A and B at temperature 0.7, three seeds, on 12 tasks (4 basic, 4 multi-step, 4 data-quality); results folder `final-t07`; reported as mean completion, pass^3 and pass@3 |
| Not re-tuned | no development runs were made with v4 before the final runs; the refusal rule and the date range were written once and frozen. The dev split was not re-run |

Conditions run on the final split: Z, A, B, V with qwen3:8b; A, B with qwen3:14b; one run per task per condition at
temperature 0, plus the three-seed sampling runs above. The 25 tests pass without a model.

## Final runs completed (17 December 2026)

All runs listed above were made on 16-17 December with the frozen configuration; no setting was changed between or
after them. Results: `results/analysis_final.md` (8B: Z, A, B, V), `results/analysis_final-14b.md` (14B: A, B),
`results/analysis_final-t07.md` (8B, A and B, three seeds at temperature 0.7). Three 8B runs ended in the Ollama
repeat-limit abort (test-025 in A, B and V), reported as model failures. Seven 8B runs and eleven sampling runs used
the textual final_answer parser of harness v2; none with the 14B. The final report is `report/final/final_report.pdf`.
