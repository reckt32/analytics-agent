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

1. **Plan:** one model call writes a short plan.
2. **Loop:** the model calls tools until it calls `finish`, for at most 12 turns.
   - `list_tables`, `describe_table`: schema retrieval
   - `run_sql`: read-only query, 30 second timeout, at most 20 rows shown to the model
   - `finish`: the final query, or "not answerable"
3. **Answer:** the program runs the final query itself, so the answer always
   matches the query it reports.

## Logs

Each run writes `logs/<run_id>.jsonl`, one JSON object per line:

| event | what it holds |
|---|---|
| `input` | question, model, system prompt |
| `plan` | the plan text |
| `llm_call` | step, milliseconds, input and output tokens, tools requested |
| `tool_call` | tool, input, output, milliseconds |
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
.venv/bin/python logstats.py            # summarise the eval reports from the run logs
.venv/bin/python eval.py --check-gold   # run the gold queries, no model calls
.venv/bin/python test_agent.py          # offline checks, no API key needed
```
