# Analytics question agent

**Outcome:** given a business question about the TPC-DS retail dataset, return
the answer and the SQL query that produced it, matching a gold result, or say
the question is not answerable.

## Run it

Needs Python 3.9+ and an OpenAI key in `OPENAI_API_KEY` (or in a `.env` file).

```bash
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python agent.py "What was the total extended sales price of store sales in 2001?"
.venv/bin/python eval.py
```

The first run generates the dataset (about 15 seconds, 330 MB, no download).
Run `agent.py` with no question for an interactive prompt.
Set `OPENAI_MODEL` to change the model (default `gpt-4.1-mini`).

## How it works

1. **Retrieve:** the program loads the whole schema (24 tables, 425 columns) in
   one query. No model call.
2. **Plan:** one model call with no tool except `submit_plan`. It sees every
   table and column, says whether the question is answerable, and picks the
   tables it needs. A question the data cannot answer ends here.
3. **Query:** the model sees only the picked tables' columns and calls tools
   for at most 12 turns.
   - `run_sql`: read-only query, 30 second timeout, at most 20 rows shown to
     the model. Each successful query gets a `query_id`.
   - `finish`: names the `query_id` whose result is the answer, or says "not
     answerable".
4. **Answer:** `finish` is refused unless that query ran in this run and
   returned data. The program then runs it once more for the full result.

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

`questions.jsonl` holds 30 questions: 22 answerable ones in three tiers (simple,
join, derived) with a gold query each, and 8 "trap" questions the data cannot
answer, which expect "not answerable". `eval.py` runs four at a time, compares
result rows to gold (row order and column names ignored, numbers rounded to 2
decimals), and writes `logs/eval-final-<timestamp>.json`.

```bash
.venv/bin/python eval.py q02 q13        # only these questions
.venv/bin/python eval.py all q23 q23    # every question, plus q23 twice more
.venv/bin/python logstats.py            # summary of every eval report in logs/
.venv/bin/python eval.py --check-gold   # run the gold queries, no model calls
.venv/bin/python test_agent.py          # offline checks, no API key needed
```

## What changed after reading the logs

Every number below comes from `logs/` and can be reprinted with `logstats.py`.
Each design ran the same 46 runs: the 22 answerable questions once and the 8
trap questions three times. Each run's log records the commit that produced it.

| | Phase 1 (`baseline`) | Bug fix (`fixed`) | Feature (`validated`) | Shipped code (`final`) |
|---|---|---|---|---|
| Trap runs correct (8 questions x 3 runs) | 6 of 24 | 18 of 24 | 20 of 24 | 21 of 24 |
| Runs that ended with no answer | 15 | 0 | 1 | 2 |
| Repeated identical calls | 84 | 0 | 0 | 2 |
| Answerable questions correct (22 questions x 1 run) | 21 of 22 | 21 of 22 | 21 of 22 | 20 of 22 |
| Answers from a query never run | 5 of 25 | 7 of 28 | 0 of 25 | 0 of 23 |
| Empty results given as answers | 0 | 2 | 0 | 0 |
| Runs that crashed | 1 | 0 | 0 | 0 |
| Tokens per trap run | 18,344 | 2,974 | 4,085 | 6,098 |
| Tokens per answerable run | 3,456 | 4,436 | 4,343 | 4,224 |

`validated` and `final` are the same design; `final` is the run after the
experiment switch was removed. Two earlier `final` reports made no model call
(no credits, then a wrong API key) and are left out by `logstats.py`.

**Bug.** Phase 1 (git tag `phase1`) let the model look the schema up one table
at a time. On questions the data cannot answer it kept looking until the step
limit: in those runs it had seen 6 of the 24 tables on average, so it could not
tell "not found yet" from "does not exist". Three fixes were tried and rejected
because they changed nothing (reports `no_plan`, `prompt_rule`, `guard`). The
fix is steps 1 and 2 above: one complete retrieval, then a decision with no
lookup tool to wander with.

**Feature.** With the bug fixed, 7 of 28 answers still came from a final query
the agent had never run, and 2 were empty results. One such untested query had
earlier timed out and crashed a run. Step 4 above closes that: the answer must
be a query that ran and returned data.

### Known limits

- **Substitution.** Two trap questions still fail often: "mobile app" sales are
  answered with web sales, and "sales employee" with a ticket number (10 of
  those two questions' 24 runs were correct under the new design). When the plan step wrongly says
  "answerable", the query step can still search until the step limit.
- **Similar columns.** One answerable run summed the list price where the
  question asked for the sales price (q02).
- **Blank keys.** One question (q16) was off by one in 4 of 11 runs: the query
  uses `INTERSECT`, which treats two NULL customer ids as equal.
- **Answer split over two queries.** The feature cost one run: the agent ran two
  queries and named the first, so the answer lacked a column (q21).
- **Empty is never an answer.** A question whose true answer is "no rows" is
  reported as not answerable.
- **Results vary between runs.** The same prompts scored 21 and then 18 of the
  24 trap runs, so small differences here are noise.
