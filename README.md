# Analytics question agent

**Outcome:** given a business question about the TPC-DS retail dataset, return
the answer and the SQL query that produced it, matching a gold result, or say
the question is not answerable.

## Run it

Needs Python 3.9+ and an OpenAI key in `OPENAI_API_KEY`.

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python agent.py "What was the total extended sales price of store sales in 2001?"
.venv/bin/python eval.py
```

The first run generates the dataset (about 15 seconds, 330 MB, no download).
Set `OPENAI_MODEL` to change the model (default `gpt-4.1-mini`).

## How it works

1. **Retrieve:** the program loads the whole schema (24 tables, 425 columns) in
   one query. No model call.
2. **Plan:** one model call with no tools except `submit_plan`. It sees every
   table and column, says whether the question is answerable, and picks the
   tables it needs. A question the data cannot answer ends here.
3. **Query:** the model sees only the picked tables' columns and calls tools
   until it calls `finish`, for at most 12 turns.
   - `run_sql`: read-only query, 30 second timeout, at most 20 rows shown to the model
   - `finish`: the final query, or "not answerable"
4. **Answer:** the program runs the final query itself, so the answer always
   matches the query it reports.

Phase 1 (git tag `phase1`) had no retrieve step: the model looked the schema up
one table at a time with `list_tables` and `describe_table`. On questions the
data cannot answer it kept looking until the step limit, because it never had a
complete view. The logs for that are in `logs/`; `logstats.py` summarises them.

## Logs

Each run writes `logs/<run_id>.jsonl`, one JSON object per line:

| event | what it holds |
|---|---|
| `input` | question, model, system prompt, git commit of the code |
| `tool_call` | tool, input, output, milliseconds (the schema load is the first one) |
| `plan` | answerable or not, the reason, the tables picked, the plan steps |
| `llm_call` | step, milliseconds, input, cached and output tokens, tools requested |
| `final` | answerable, SQL, result rows, error |
| `summary` | total seconds, steps, tokens |

## Scoring

`questions.jsonl` holds 30 questions in four tiers (simple, join, derived, trap)
with a gold query each; trap questions have none and expect "not answerable".
`eval.py` runs them four at a time, compares result rows to gold (row order and
column names ignored, numbers rounded to 2 decimals), and writes
`logs/eval-<timestamp>.json`.

```bash
.venv/bin/python eval.py q02 q13        # only these questions
.venv/bin/python eval.py all q23 q23    # every question, plus q23 twice more
.venv/bin/python logstats.py            # per-variant summary of every eval report
.venv/bin/python eval.py --check-gold   # run the gold queries, no model calls
.venv/bin/python test_agent.py          # offline checks, no API key needed
```
