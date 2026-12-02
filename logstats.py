"""Summarise eval reports from the run logs.

  python logstats.py                      every report in logs/
  python logstats.py logs/eval-*.json     only these reports
  python logstats.py -v ...               also print one line per run
"""
import json
import sys
from collections import Counter, defaultdict

import agent

LETTER = {"list_tables": "L", "describe_table": "D", "run_sql": "S", "finish": "F"}


def squash(sql):
    return " ".join((sql or "").replace(";", " ").split()).lower()


def run_stats(run_id):
    """What one run log shows: tool sequence, repeated identical calls, whether the final
    query was one the agent never ran, and whether the answer it gave held no data."""
    events = [json.loads(line) for line in open(agent.LOGS / (run_id + ".jsonl"))]
    calls = [e for e in events if e["event"] == "tool_call"]
    counts = Counter((e["tool"], json.dumps(e["input"], sort_keys=True)) for e in calls)
    final = [e for e in events if e["event"] == "final"][0]
    answered = bool(final["answerable"] and final["sql"])
    ran = {squash(e["input"].get("sql")) for e in calls
           if e["tool"] == "run_sql" and "error" not in e["output"]}
    return {"seq": " ".join(LETTER.get(e["tool"], "?") for e in calls),
            "repeats": sum(n - 1 for n in counts.values()),
            "untested": answered and squash(final["sql"]) not in ran,
            "empty": answered and not final["error"] and not agent.has_data(final["rows"])}


def outcome(row):
    """pass, 'no answer' (hit the step limit), 'crash' (other error) or 'wrong'."""
    if row["pass"]:
        return "pass"
    if "no answer after" in row["why"]:
        return "no answer"
    return "crash" if row["why"].startswith("error:") else "wrong"


def main():
    args = [a for a in sys.argv[1:] if a != "-v"]
    verbose = "-v" in sys.argv
    files = args or sorted(str(p) for p in agent.LOGS.glob("eval-*.json"))
    groups = defaultdict(list)  # (variant, kind of question) -> rows
    refused = {}                # report file -> [runs that never reached the model, reason]
    for f in files:
        for row in json.load(open(f)):
            if not row["input_tokens"]:  # no model call at all: says nothing about the agent
                refused.setdefault(f, [0, row["why"]])[0] += 1
                continue
            row.update(run_stats(row["run_id"]))
            kind = "trap" if row["tier"] == "trap" else "answerable"
            groups[(row.get("variant", "phase1"), kind)].append(row)
            if verbose:
                print("%s %-11s %-4s %2d steps %6d tok %d repeats  %s  %s" % (
                    "PASS" if row["pass"] else "FAIL", row.get("variant", "phase1"), row["id"],
                    row["steps"], row["input_tokens"] + row["output_tokens"], row["repeats"],
                    row["run_id"], row["seq"]))

    print("%-11s %-10s %4s %6s %9s %5s %5s %9s %10s %7s %7s %8s %5s" % (
        "variant", "questions", "runs", "passed", "no answer", "wrong", "crash",
        "avg steps", "avg tokens", "avg sec", "repeats", "untested", "empty"))
    for (variant, kind), rows in groups.items():
        n = len(rows)
        got = Counter(outcome(r) for r in rows)
        print("%-11s %-10s %4d %6d %9d %5d %5d %9.1f %10.0f %7.1f %7d %8d %5d" % (
            variant, kind, n, got["pass"], got["no answer"], got["wrong"], got["crash"],
            sum(r["steps"] for r in rows) / n,
            sum(r["input_tokens"] + r["output_tokens"] for r in rows) / n,
            sum(r["seconds"] for r in rows) / n, sum(r["repeats"] for r in rows),
            sum(r["untested"] for r in rows), sum(r["empty"] for r in rows)))
    print("\nrepeats: identical tool calls made again in the same run.  untested: answers whose"
          "\nfinal query the agent never ran.  empty: answers with no rows or only NULLs.")
    for f, (n, why) in refused.items():
        print("\nnot counted: %d runs in %s made no model call\n  (%s)" % (n, f, why[:150]))


if __name__ == "__main__":
    main()
