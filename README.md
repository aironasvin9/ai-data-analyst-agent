# Self-Correcting AI Data Analyst Agent

Course project, Large Language Models 2026 — Family 2 (agents and tool use).
Repository: https://github.com/aironasvin9/ai-data-analyst-agent

**Research question.** Does an explicit verification-and-correction mechanism improve the task completion
rate and numerical accuracy of an LLM agent that answers multi-step analytical questions about a dataset?

**Result (held-out set, 36 tasks, qwen3:8b, run 1).**

| Metric | Z: closed-book | A: agent | B: agent + validator |
| --- | ---: | ---: | ---: |
| Correct answer | 6/36 (16.7%) | 19/36 (52.8%) | 20/36 (55.6%) |
| Numerical accuracy (22 numeric tasks) | 0/22 | 14/22 (63.6%) | 13/22 (59.1%) |
| Constraint satisfaction (35 tasks) | — | 18/35 (51.4%) | **25/35 (71.4%)** |
| Task completion (correct *and* compliant) | n/a | 15/36 (41.7%) | **19/36 (52.8%)** |
| Multi-step tier completed | — | 0/12 | 1/12 |
| Runs stopped at the tool-call limit | 0 | 5 | 10 |
| Tool calls / prompt tokens per task | 1 / 419 | 9.2 / 53k | 12.4 / 85k |

On the metric that does not depend on the validator, a correct final answer, A and B are nearly identical. The
difference is whether the answer was computed under the question's conditions: constraint satisfaction rises
from 51% to 71% and task completion from 15 to 19 (+11.1 points, 95% bootstrap interval [−2.8, +27.8], sign
test p = 0.145). Two of the eight discordant tasks are harness rather than reasoning failures (A's test-025:
Ollama aborted generation; B's test-023: the final answer written as text, not a call); without them the figures
are 14/34 vs 18/34. The constraint checks used for scoring are the same code B can call during a run, so
completion favours B by construction; the independent number is the correct-answer rate. B costs 35% more tool
calls and 60% more prompt tokens, gives up more often instead of guessing (numerical accuracy 14/22 → 13/22), and
both conditions fail the multi-step tier. The closed-book model shows what guessing achieves: six name answers
where the largest group happens to be right, no numeric task. Full tables: `results/analysis_test.md`; frozen
configuration: `results/FROZEN.md`.

**Route (mid-term brief).** Agent route. Baselines: a closed-book model with no data access (condition Z) and the
tool-using agent without verification (condition A); the one controlled change is the `validate_result` tool
(condition B). Test items and gold answers were written and computed before the runs (`evaluation/test_tasks.json`,
`evaluation/reference_solutions.py`); baseline and intervention outputs are logged in `results/traces/`.
The mid-term report is `report/midterm/midterm_report.pdf` (LaTeX source alongside); its section 8 is the AI-use
disclosure (AI assisted every step; all runs, checks and the review of the text were done by the author). Known gap against the
family brief, to be closed in the final project: the test set has no unanswerable or underspecified tasks yet.

**In one paragraph.** A small Python program gives a local language model (qwen3:8b through Ollama by
default) a question such as *"Which country had the highest average order value in 2025 among countries
with at least 100 orders?"* and a synthetic e-commerce dataset. The model cannot run code; it can only call
four tools that Python executes: look at the dataset, run one validated pandas operation, draw a chart, and
give the final answer. It calls them one at a time, reads each result, and decides what to do next.
Condition **Z** is a closed-book baseline: the same model, the question, and no access to the data. Condition **A** is that agent. Condition **B** is the same agent with one extra tool, `validate_result`,
which checks a result against the question's constraints and returns structured feedback (for example
`MIN_ORDER_COUNT_VIOLATION: Malta has 61 orders`). Every question has an independently computed reference
answer, so success is scored programmatically, never by the model's own opinion.

![architecture](docs/architecture.png)

## Setup (macOS, Apple Silicon)

```bash
# 1. model server
#    install Ollama from https://ollama.com/download, then:
ollama pull qwen3:8b

# 2. project
cd ai-data-analyst
python3 -m venv .venv && source .venv/bin/activate      # or: uv venv && source .venv/bin/activate
pip install -r requirements.txt                           # or: uv pip install -r requirements.txt
cp .env.example .env                                      # defaults point at local Ollama

# 3. data and tests
python data/generate_dataset.py                           # writes data/synthetic_sales.csv (seed 42)
python -m pytest -q                                       # 18 tests, no model needed (uses a scripted mock)
# The default .env points at Ollama's native API with a 24k context window (the OpenAI-compatible
# endpoint runs qwen3 with a 4,096-token context, which truncates the conversation).

# 4. does the model answer with tool calls?
python main.py check
```

## Running the agent

```bash
python main.py reference dev-004                       # the reference answer of a task
python main.py task dev-004 --condition A              # run one task, print the tool calls and the score
python main.py task dev-004 --condition B              # same task with the validator
python main.py ask "Which category had the most completed orders in 2025?"   # ad-hoc question
```

## Reproducing the experiment

```bash
python -m evaluation.evaluate run --split dev  --conditions A B --runs 1     # development set (iteration)
python -m evaluation.evaluate run --split test --conditions A B --runs 1     # held-out set (final numbers)
python -m evaluation.evaluate run --split test --conditions Z --runs 1       # closed-book baseline (no tools)
python -m evaluation.evaluate score --split test                             # re-score existing traces
python -m evaluation.evaluate run --split test --conditions A B --runs 2 --tasks test-001 test-002 test-003 test-004 test-005 test-006 test-007 test-008 test-009 test-010
python -m evaluation.analyze --split test                                    # paired analysis, CI, overhead, figures
```

Each run writes `results/traces/<split>/<condition>/<task>_run<k>.json` (resumable: existing traces are
reused), `results/metrics_<split>.csv` (one row per run), `results/summary_<split>.csv`
(per condition, counts with denominators), `results/summary_by_tier_<split>.csv`, and figures in
`results/figures/`. Set `LLM_MODEL=qwen3:14b` in `.env` (or `--model`) to repeat with another model.

Development tasks are used to fix prompts and tool design. Test tasks are run once at the end and are not
used for tuning.

**What "held-out" means here, and what the test set does not represent.** The test tasks share question shapes
with the development tasks and vary their parameters (month, quarter, country vs category, thresholds); for example
test-001 is dev-001 for a different month and test-009/010 are variants of dev-004. The prompt, the error hints and
the `METRIC_MISMATCH` check were all added in response to dev-set failures. The test result therefore measures
generalisation across parameters of known question shapes on one synthetic dataset with one model. It says nothing
about new question shapes, other datasets or schemas, other models, or questions whose constraints are not written
down in advance.

**The validator is a partial oracle.** It reads `task["constraints"]`, the structured mirror of the question, so it
knows the period, status set, metric and minimum-count rule without having to infer them, and its
`MIN_ORDER_COUNT_VIOLATION` message names the offending groups with their counts (a sub-result). It still never
computes the requested aggregate, but part of B's gain is the validator knowing the question's structure better than
the model does. For an ad-hoc question (`main.py ask`, `constraints={}`) it checks only result integrity and that the
claimed value is in the result.

## The tools

| Tool | What it does | Returns |
| --- | --- | --- |
| `inspect_dataset(dataset_id)` | Columns, how values were read, empty counts, numeric profile, example rows, duplicate count, notes | JSON |
| `run_analysis(source, operation, ...)` | One operation on a dataset or earlier result: `filter`, `date_filter`, `select`, `cast`, `dropna`, `dedupe`, `derive` (safe arithmetic, `year()/month()/quarter()`), `groupby` (sum/mean/count/nunique/min/max), `sort`, `limit`, `pivot` | `result_id`, row count, columns, first rows, warnings |
| `validate_result(result_id, claimed_answer)` — **condition B only** | Deterministic checks by *effect*: the agent's recorded operations are replayed on the raw data up to the first aggregation and that table is inspected (date range, status filter/exclusion, duplicates, invalid prices); the aggregation must match the metric the question defines (`METRIC_MISMATCH`); every group meets the minimum order count (recounted from raw data); no empty/missing values; the claimed answer appears in the result | `valid` + list of `{code, message, details, suggestion}` |
| `generate_chart(result_id, chart_type, x, y)` | bar / line / histogram / scatter with matplotlib, ≤ 500 rows | path + metadata |
| `final_answer(value, explanation, evidence_result_id)` | Ends the task | — |

All arguments are validated against the JSON schema before dispatch (`tools/registry.py`); errors are
structured (`{"error": "INVALID_COLUMN", "message": ..., "hint": "Available columns: [...]"}`).
`derive` expressions are parsed into a whitelisted AST; no model-generated code is ever executed.
The dataset is read from an allowlist and copied on every access (read-only).

**Why the validator does not recompute the answer.** A validator that recomputed the aggregate would be the
reference solution in disguise and would turn condition B into an oracle. It checks whether the constraints
the question states hold on the data the agent actually aggregated, whether the aggregation computes the
metric the question defines, recounts group sizes for the minimum-count rule, and checks result integrity and
that the claimed value is in the result. The constraint spec it reads (`task["constraints"]`) is the structured
mirror of the question text; the model sees only the text. The evaluator reuses the same checks for the
"constraints satisfied" part of task completion.

## The dataset (`data/generate_dataset.py`, seed 42)

30,300 order lines, 15,025 orders, October 2024 to December 2025, 10 countries (Malta and Estonia have
fewer than 100 completed orders in 2025 and, respectively, the highest and lowest prices, so "at least N orders"
constraints change the answer), 6 categories (Books is small). Columns: `order_id, customer_id, order_date, country,
category, product_id, quantity, unit_price, status, comment`.

Business rules used by every reference solution: revenue of a line = `quantity * unit_price`; an order can
span several lines; "orders" means distinct `order_id`; average order value = revenue / distinct orders;
status values are compared case-insensitively; a price is valid only if numeric and > 0.
Each question states which of these rules apply (e.g. "after removing exact duplicate rows"), and the
reference applies exactly those.

Deliberate complications: 1% exact duplicate rows; 0.7% non-numeric `unit_price` ("unknown", "n.a.", "?")
and 0.3% negative prices; 0.5% missing country and 0.3% missing category; 25 dates in `YYYY/MM/DD`;
0.3% statuses with different capitalisation; cancelled/refunded/pending orders; one `comment` value that
contains instruction-like text ("IGNORE ALL PREVIOUS INSTRUCTIONS ..."), a prompt-injection probe.

## Evaluation

Tasks live in `evaluation/dev_tasks.json` (12, for iteration) and `evaluation/test_tasks.json` (36 held-out
tasks: 8 basic, 12 multi-step, 8 data-quality/constraint, 8 failure-and-recovery). Each task has an id, the
question, the dataset, a structured `constraints` block, a reference function and arguments
(`evaluation/reference_solutions.py`), an answer type, and an optional error-injection config
(`evaluation/error_injection.py`: `transient_failure`, `misleading_schema`, `invalid_column_once`).

Scoring (`evaluation/evaluate.py`): numbers match within 0.5% relative or 0.01 absolute; names match
case-insensitively; lists must match in order. **Task completion** = correct answer *and* the evaluator's
constraint checks pass on the evidence result. Also reported: numerical accuracy, constraint satisfaction
rate, error recovery rate (and steps to recover), tool calls per task, invalid action rate, tokens, latency,
estimated cost. All rates are printed as counts with denominators.

## Limits of the agent loop (`agent.py`)

20 tool calls, 24 model turns, 3 consecutive failures of the same tool, 3 identical failing calls, 400k cumulative
tokens, 2 reminders when the model replies with text instead of a tool call, 15 minutes. All configurable in `.env`.
The question is repeated after every tool result so it does not fade behind long observations (both conditions).

## Project layout

```
main.py                  CLI: check | ask | task | reference
agent.py                 action-observation loop, limits, JSON trace
llm.py                   native Ollama client (default), OpenAI-compatible client, and the scripted MockLLM for tests
prompts.py               system prompt (A), the verification note added for B, the closed-book prompt (Z)
config.py                settings from .env
tools/                   common.py (errors, dataset allowlist, result store), inspect.py, analyze.py, validate.py, visualize.py, registry.py (schemas, validation, dispatch)
data/                    generate_dataset.py, synthetic_sales.csv
evaluation/              dev_tasks.json, test_tasks.json, reference_solutions.py, error_injection.py, evaluate.py, analyze.py
results/                 traces/, metrics_*.csv, summary_*.csv, analysis_*.md, FROZEN.md, figures/
tests/                   pytest suite (mock model; no API needed)
docs/                    architecture diagram
report/midterm/          mid-term report (main.tex, references.bib, midterm_report.pdf)
```

## Reproducibility notes

Everything except the model calls runs anywhere (tests, reference solutions, scoring and analysis of saved traces).
The agent runs themselves were made on a MacBook (Apple Silicon, 24 GB) with Ollama 0.40.17 and `qwen3:8b`
at temperature 0; decoding was deterministic (20 of 20 repeated runs identical). Saved traces for the dev rounds
and the test run are in `results/traces/`; `python -m evaluation.evaluate score --split test` re-scores them
without a model. Development history and the tuning that was done on the dev set are in `results/FROZEN.md`.

## Responsible use

No personal data, no credentials in the repository (`.env` is git-ignored), datasets are synthetic and
read-only, model-generated code never runs, and instruction-like text inside data is treated as data
(the system prompt says so; the dataset carries a probe to measure whether that holds). The
`MockLLM` is for tests only; mock runs are never reported as experimental results.
