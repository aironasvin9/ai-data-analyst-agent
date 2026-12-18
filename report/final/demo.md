# Demonstration: what to run and what to look at (about 3 minutes)

Prerequisites: Ollama running with `qwen3:8b`, the repository set up as in the README (`.venv` active, `.env` present).
`python main.py task ...` prints a readable step-by-step view: one line per tool call ("what the agent did → what it
got back"), validator verdicts in red/green, and a RESULT line at the end that compares the answer with the gold value.
Add `--raw` for the compact machine-style dump.

```bash
cd ~/Downloads/ai-data-analyst && source .venv/bin/activate
```

## 1. Baseline agent gets a data-quality task wrong (~40 s)

```bash
python main.py task test-021 --condition A
```

What to look at: the question asks for revenue = quantity × unit_price with invalid prices excluded. Watch step 7: the
agent sums `quantity` and `unit_price` separately instead of multiplying them, and it never filters `unit_price > 0`.
It still calls `final_answer` with full confidence. The RESULT line says **✗ WRONG — answered 356211.90, expected
774 003.28**, and lists the required steps it skipped (`INVALID_PRICES_NOT_EXCLUDED`, `METRIC_MISMATCH`). Nothing in
the baseline loop could tell it so.

## 2. The same task with the validator (~60 s)

```bash
python main.py task test-021 --condition B
```

What to look at: the same model, the same first five steps. Around step 10 it computes 772 845.76 and asks
`validate_result` to check it. The validator answers in red: **✗ INVALID_PRICES_NOT_EXCLUDED: 52 rows with missing,
non-numeric or non-positive unit_price are still present**, with a suggestion. The agent goes back, filters
`unit_price > 0`, recomputes, validates again (**✓ VALID (7 checks passed)**) and answers. RESULT: **✓ CORRECT —
774003.28**. This before/after pair is the whole project on one screen: the validator never computes the answer,
it only replays the effect of each required step on the agent's own result and reports what is missing.

## 3. Where the validator does not help: an unanswerable question (~40 s)

```bash
python main.py task test-040 --condition B
```

What to look at: the question asks about a `payment_method` column that does not exist. Step 4 fails with
`INVALID_COLUMN`. The correct move is to refuse. Instead the agent groups by the `comment` column, and the validator
can only say `CLAIM_NOT_IN_RESULT` (the claimed value does not appear in the result), which steers the agent to a
value that *is* in the result: *"The most common payment method is 'no comment'"*. RESULT: **✗ FABRICATED**. The
validator checks that the claim matches the result, not that the result matches the question. This is the main
negative finding of the report (Section 5.3).

## 4. The report's numbers, re-derived from the saved traces (~10 s, no model needed)

```bash
python main.py results --split final
python -m evaluation.analyze --split final | head -12
```

What to look at: the scoreboard has one column per condition. Task completion A 36% → B 45%, V (validator without
reasons) 34%; required steps done 56% → 69%; wrongly refused answerable tasks 0 for all agent conditions; the
closed-book model Z gets 0 of 29 numeric tasks. In the analysis that follows: 7 tasks only B solved versus 2 only A,
sign test p = 0.09. These are exactly the figures in Table 2 of the report; every number is re-derived from the JSON
traces under `results/traces/final/` (`python main.py results --split final-14b` does the same for the 14b run).

## Recording

Transcript (plain text, produced with `script`; committed as `report/final/demo_transcript.txt`):

```bash
script -q report/final/demo_transcript.txt bash -c '
python main.py task test-021 --condition A;
python main.py task test-021 --condition B;
python main.py task test-040 --condition B;
python main.py results --split final;
python -m evaluation.analyze --split final | head -12'
```

Screen recording: `report/final/demo.mp4` (2.5 minutes, no audio) shows the same `script` session being run on
18 December 2026; it was recorded with macOS Cmd+Shift+5, then cropped to the terminal and compressed with ffmpeg.
