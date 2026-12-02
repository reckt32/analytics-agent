"""Analytics question agent over the TPC-DS retail dataset in DuckDB.

Outcome: given a business question about the TPC-DS dataset, return the answer
and the SQL query that produced it, or say the question is not answerable.

Phase 1 design: one plan call, then a single tool loop. Every run writes
logs/<run_id>.jsonl with the input, plan, each LLM and tool call, the final
output, and the time and tokens spent.
"""
import json
import os
import subprocess
import sys
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

import duckdb

ROOT = Path(__file__).parent
if (ROOT / ".env").exists():  # KEY=value lines; real environment variables win
    for _line in (ROOT / ".env").read_text().splitlines():
        _k, _eq, _v = _line.partition("=")
        if _eq and not _k.startswith("#"):
            os.environ.setdefault(_k.strip(), _v.strip())
DB = ROOT / "tpcds.duckdb"
LOGS = ROOT / "logs"
MODEL = os.environ.get("OPENAI_MODEL", "gpt-4.1-mini")
MAX_STEPS = 12          # LLM turns in the loop before we give up
# EXPERIMENT (temporary): which candidate fix for the repeated-retrieval loop is on.
# baseline | no_plan | prompt_rule | guard
VARIANT = os.environ.get("AGENT_VARIANT", "baseline")
MAX_ROWS_TO_MODEL = 20  # rows of any query result the model gets to see
MAX_ROWS_FINAL = 1000   # rows kept for the final answer
SQL_TIMEOUT_S = 30

SYSTEM = """You answer business questions about a retail database (the TPC-DS \
dataset) stored in DuckDB. Use the tools to inspect the schema and run SQL. \
Return exactly the columns the question asks for, in the order asked. \
When you have the answer, call finish with the one SQL query that produces it. \
If the database does not contain the data needed, call finish with \
answerable=false and say why."""
if VARIANT == "prompt_rule":
    SYSTEM += (" Never repeat a tool call you have already made in this run; its result is"
               " still in the conversation. If the schema has no table or column for what"
               " the question asks, call finish with answerable=false straight away.")


def version():
    """Git commit of the code that produced a log, so every run can be traced to it."""
    try:
        out = subprocess.run(["git", "describe", "--always", "--dirty"], cwd=str(ROOT),
                             capture_output=True, text=True).stdout.strip()
    except OSError:
        out = ""
    return out or "unknown"

TOOLS = [
    {"type": "function", "function": {
        "name": "list_tables",
        "description": "List every table with its row count.",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "describe_table",
        "description": "List the columns and types of one table.",
        "parameters": {"type": "object", "properties": {"table": {"type": "string"}},
                       "required": ["table"]}}},
    {"type": "function", "function": {
        "name": "run_sql",
        "description": "Run one read-only SQL query. Returns at most "
                       f"{MAX_ROWS_TO_MODEL} rows.",
        "parameters": {"type": "object", "properties": {"sql": {"type": "string"}},
                       "required": ["sql"]}}},
    {"type": "function", "function": {
        "name": "finish",
        "description": "Give the final answer and end the run.",
        "parameters": {"type": "object", "properties": {
            "answerable": {"type": "boolean"},
            "sql": {"type": "string", "description": "Final query; omit if not answerable."},
            "summary": {"type": "string", "description": "One or two sentences for the user."}},
            "required": ["answerable", "summary"]}}},
]


def ensure_db():
    """Generate the TPC-DS data on first use (about 15 seconds, 330 MB)."""
    if DB.exists():
        return
    print("Generating TPC-DS data (first run only)...", file=sys.stderr)
    tmp = DB.with_suffix(".tmp")
    tmp.unlink(missing_ok=True)
    con = duckdb.connect(str(tmp))
    con.execute("INSTALL tpcds; LOAD tpcds; CALL dsdgen(sf=1)")
    con.close()
    tmp.rename(DB)


def query(con, sql, limit):
    """Run sql with a timeout. Returns (columns, rows, truncated)."""
    timer = threading.Timer(SQL_TIMEOUT_S, con.interrupt)
    timer.start()
    try:
        cur = con.execute(sql)
        cols = [d[0] for d in cur.description] if cur.description else []
        rows = cur.fetchmany(limit + 1)
    finally:
        timer.cancel()
    return cols, [list(r) for r in rows[:limit]], len(rows) > limit


def run_tool(con, name, args):
    if name == "list_tables":
        _, rows, _ = query(con, "SELECT table_name, estimated_size FROM duckdb_tables() ORDER BY 1", 100)
        return {"tables": rows}
    if name == "describe_table":
        known = {r[0] for r in query(con, "SELECT table_name FROM duckdb_tables()", 100)[1]}
        if args.get("table") not in known:  # the name goes into SQL, so check it first
            return {"error": "unknown table: %r" % args.get("table")}
        _, rows, _ = query(con, "DESCRIBE " + args["table"], 200)
        return {"columns": [[r[0], r[1]] for r in rows]}
    if name == "run_sql":
        cols, rows, truncated = query(con, args["sql"], MAX_ROWS_TO_MODEL)
        return {"columns": cols, "rows": rows, "truncated": truncated}
    return {"error": "unknown tool: " + name}


class Log:
    """One JSON object per line, one file per run."""

    def __init__(self, run_id, echo=False):
        LOGS.mkdir(exist_ok=True)
        self.run_id = run_id
        self.echo = echo
        self.path = LOGS / (run_id + ".jsonl")
        self.file = open(self.path, "w")

    def write(self, event, **fields):
        rec = {"ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
               "run_id": self.run_id, "event": event}
        rec.update(fields)
        self.file.write(json.dumps(rec, default=str) + "\n")
        self.file.flush()
        if self.echo:  # live view of the same events, for the terminal
            if event == "plan":
                print("\nPlan:\n" + (fields["text"] or "") + "\n")
            elif event == "tool_call":
                out = fields["output"]
                shown = fields["input"].get("sql") or fields["input"].get("table") or ""
                note = ("ERROR " + out["error"] if "error" in out else
                        "%d rows" % len(out["rows"]) if "rows" in out else "ok")
                print("  step %s  %s  %s\n          -> %s (%d ms)" % (
                    fields["step"], fields["tool"], " ".join(str(shown).split())[:200],
                    " ".join(note.split())[:200], fields["ms"]))


def run(question, client=None, echo=False):
    """Answer one question. Returns a result dict; never raises."""
    if client is None:
        from openai import OpenAI
        client = OpenAI()
    ensure_db()
    run_id = datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:6]
    log = Log(run_id, echo)
    started = time.time()
    tokens = {"input": 0, "output": 0}
    result = {"run_id": run_id, "question": question, "answerable": None, "sql": None,
              "columns": [], "rows": [], "summary": "", "error": None, "steps": 0}
    con = duckdb.connect(str(DB), read_only=True)  # the agent can never change data

    def llm(step, messages, tools=None):
        t0 = time.time()
        kwargs = {"tools": tools} if tools else {}
        resp = client.chat.completions.create(model=MODEL, messages=messages, **kwargs)
        msg = resp.choices[0].message
        tokens["input"] += resp.usage.prompt_tokens
        tokens["output"] += resp.usage.completion_tokens
        calls = msg.tool_calls or []
        log.write("llm_call", step=step, ms=int((time.time() - t0) * 1000),
                  input_tokens=resp.usage.prompt_tokens,
                  output_tokens=resp.usage.completion_tokens,
                  messages_sent=len(messages), text=msg.content,
                  tool_calls=[c.function.name for c in calls])
        return msg, calls

    try:
        log.write("input", question=question, model=MODEL, system=SYSTEM,
                  version=version(), variant=VARIANT)
        messages = [{"role": "system", "content": SYSTEM},
                    {"role": "user", "content": question}]

        if VARIANT != "no_plan":
            plan, _ = llm("plan", messages + [{"role": "user", "content":
                          "Before using any tool, write a short numbered plan (2 to 4 steps)."}])
            log.write("plan", text=plan.content)
            messages.append({"role": "assistant", "content": plan.content or ""})
            messages.append({"role": "user", "content": "Carry out the plan."})

        done = False
        seen = {}  # (tool, arguments) -> step where that exact call first ran
        while not done and result["steps"] < MAX_STEPS:
            result["steps"] += 1
            msg, calls = llm(result["steps"], messages, TOOLS)
            assistant = {"role": "assistant", "content": msg.content or ""}
            if calls:
                assistant["tool_calls"] = [
                    {"id": c.id, "type": "function",
                     "function": {"name": c.function.name, "arguments": c.function.arguments}}
                    for c in calls]
            messages.append(assistant)
            if not calls:
                messages.append({"role": "user", "content": "Call finish to end the run."})
                continue
            for c in calls:
                t0 = time.time()
                args = {"raw": c.function.arguments}  # kept only if the JSON is bad
                try:
                    args = json.loads(c.function.arguments or "{}")
                    if c.function.name == "finish":
                        result.update(answerable=bool(args.get("answerable")),
                                      sql=args.get("sql"), summary=args.get("summary", ""))
                        out, done = {"ok": True}, True
                    else:
                        key = (c.function.name, json.dumps(args, sort_keys=True))
                        if VARIANT == "guard" and key in seen:
                            out = {"repeat_of_step": seen[key], "note":
                                   "You already made this exact call at step %d and its "
                                   "result is above. It has not changed. Do not repeat it."
                                   % seen[key]}
                        else:
                            out = run_tool(con, c.function.name, args)
                            seen[key] = result["steps"]
                except Exception as e:  # tool errors go back to the model, not up
                    out = {"error": "%s: %s" % (type(e).__name__, e)}
                log.write("tool_call", step=result["steps"], tool=c.function.name,
                          input=args, output=out, ms=int((time.time() - t0) * 1000))
                messages.append({"role": "tool", "tool_call_id": c.id,
                                 "content": json.dumps(out, default=str)})

        if not done:
            result["error"] = "no answer after %d steps" % MAX_STEPS
        elif result["answerable"] and result["sql"]:
            # Run the final query ourselves so the answer always matches the query.
            result["columns"], result["rows"], _ = query(con, result["sql"], MAX_ROWS_FINAL)
        elif result["answerable"]:
            result["error"] = "finish said answerable but gave no sql"
    except Exception as e:
        result["error"] = ("%s: %s" % (type(e).__name__, e))[:300]
    finally:
        con.close()
        result["seconds"] = round(time.time() - started, 2)
        result["tokens"] = tokens
        result["log"] = str(log.path)
        log.write("final", answerable=result["answerable"], sql=result["sql"],
                  columns=result["columns"], rows=result["rows"],
                  summary=result["summary"], error=result["error"])
        log.write("summary", seconds=result["seconds"], steps=result["steps"],
                  input_tokens=tokens["input"], output_tokens=tokens["output"])
        log.file.close()
    return result


def answer(question):
    r = run(question, echo=True)
    print()
    if r["error"]:
        print("ERROR:", r["error"])
    elif not r["answerable"]:
        print("Not answerable:", r["summary"])
    else:
        print(r["summary"], "\n\nSQL:\n" + r["sql"], "\n")
        print(" | ".join(r["columns"]))
        for row in r["rows"][:20]:
            print(" | ".join(str(v) for v in row))
    print("\n%ss, %d steps, %d input + %d output tokens\nlog: %s" % (
        r["seconds"], r["steps"], r["tokens"]["input"], r["tokens"]["output"], r["log"]))


def main():
    if len(sys.argv) > 1:
        return answer(" ".join(sys.argv[1:]))
    print("Ask a question about the TPC-DS retail data. Empty line or Ctrl-D to quit.")
    while True:
        try:
            question = input("\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not question:
            break
        answer(question)


if __name__ == "__main__":
    main()
