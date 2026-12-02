"""Run the agent over questions.jsonl and score each answer against its gold query.

  python eval.py                 run every question
  python eval.py q02 q13         run only these ids
  python eval.py all q23 q23     every question, plus q23 twice more ("all" = every id)
  python eval.py --check-gold    run only the gold queries (no model calls)
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from decimal import Decimal

import duckdb

import agent

WORKERS = 4  # questions answered in parallel; each run has its own DB connection
LABEL = "final"  # earlier reports in logs/ carry the name of the experiment variant they ran


def norm(v):
    return round(float(v), 2) if isinstance(v, (int, float, Decimal)) else v


def same_rows(a, b):
    """True if two result sets hold the same rows, ignoring row order and column names."""
    # ponytail: an extra or reordered column counts as a mismatch; questions name the columns
    key = lambda rows: sorted(repr([norm(v) for v in r]) for r in rows)
    return key(a) == key(b)


def score(q, r, gold_rows):
    if r["error"]:
        return False, "error: " + r["error"]
    if q["gold_sql"] is None:
        return (not r["answerable"]), "expected not answerable"
    if not r["answerable"]:
        return False, "agent said not answerable"
    return same_rows(r["rows"], gold_rows), "rows differ from gold"


def main():
    args = " ".join(sys.argv[1:]).split()  # also accepts "q23 q24" passed as one argument
    questions = [json.loads(line) for line in open(agent.ROOT / "questions.jsonl")]
    agent.ensure_db()
    con = duckdb.connect(str(agent.DB), read_only=True)
    gold = {q["id"]: con.execute(q["gold_sql"]).fetchall() if q["gold_sql"] else None
            for q in questions}
    con.close()

    if args == ["--check-gold"]:
        for q in questions:
            rows = gold[q["id"]]
            print(q["id"], "not answerable" if rows is None else "%d rows %s" % (len(rows), rows[:2]))
        return

    if args:  # ids may repeat, so a question can be run several times
        by_id = {q["id"]: q for q in questions}
        ids = [i for a in args for i in (list(by_id) if a == "all" else [a])]
        questions = [by_id[i] for i in ids]
    print("code %s, %d runs" % (agent.version(), len(questions)))
    with ThreadPoolExecutor(WORKERS) as pool:
        results = list(pool.map(lambda q: agent.run(q["question"]), questions))

    report, passed = [], 0
    for q, r in zip(questions, results):
        ok, why = score(q, r, gold[q["id"]])
        passed += ok
        report.append({"id": q["id"], "tier": q["tier"], "pass": ok, "why": "" if ok else why,
                       "variant": LABEL,
                       "run_id": r["run_id"], "steps": r["steps"], "seconds": r["seconds"],
                       "input_tokens": r["tokens"]["input"], "output_tokens": r["tokens"]["output"],
                       "cached_tokens": r["tokens"].get("cached", 0)})
        print("%s %-4s %-8s %2d steps %6.1fs %7d tok  %s  %s" % (
            "PASS" if ok else "FAIL", q["id"], q["tier"], r["steps"], r["seconds"],
            r["tokens"]["input"] + r["tokens"]["output"], r["run_id"], "" if ok else why))

    print("\n%d/%d passed, %d input + %d output tokens" % (
        passed, len(report), sum(x["input_tokens"] for x in report),
        sum(x["output_tokens"] for x in report)))
    out = agent.LOGS / ("eval-" + LABEL + "-" + datetime.now().strftime("%Y%m%d-%H%M%S") + ".json")
    out.write_text(json.dumps(report, indent=1))
    print("report:", out)


if __name__ == "__main__":
    main()
