"""Analytics question agent over the TPC-DS retail dataset in DuckDB.

Outcome: given a business question about the TPC-DS dataset, return the answer
and the SQL query that produced it, or say the question is not answerable.

How a run goes:
  1. Retrieve  the program loads the whole schema in one query (no model call).
  2. Plan      one model call with no tools to wander with. It sees every table
               and column, says whether the question is answerable, and picks tables.
  3. Query     a tool loop (run_sql, finish) that sees only the picked tables.

Every run writes logs/<run_id>.jsonl with the input, plan, each LLM and tool
call, the final output, and the time and tokens spent.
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
MAX_STEPS = 12          # LLM turns in the query loop before we give up
MAX_ROWS_TO_MODEL = 20  # rows of any query result the model gets to see
MAX_ROWS_FINAL = 1000   # rows kept for the final answer
SQL_TIMEOUT_S = 30

# EXPERIMENT (temporary): how the run may end.
#   fixed      finish carries the final SQL text; the program runs it once at the end
#   validated  finish names a query the agent already ran (query_id), and a result
#              with no data is not accepted as an answer
VARIANT = os.environ.get("AGENT_VARIANT", "fixed")
if VARIANT not in ("fixed", "validated"):
    sys.exit("unknown AGENT_VARIANT %r; use fixed or validated" % VARIANT)

ROLE = "You answer business questions about a retail database (the TPC-DS dataset) stored in DuckDB. "
SYSTEM_PLAN = (
    ROLE + "This is the complete schema: every table and every column. Decide whether the "
    "question can be answered from it, and if so which tables are needed. Call submit_plan. "
    "A similar-sounding column is not enough: if the question asks about something (a measure, "
    "a sales channel, a kind of person) that no table or column records, it is not answerable.")
SYSTEM_QUERY = (
    ROLE + "Use run_sql to run queries. Return exactly the columns the question asks for, in "
    "the order asked. When you have the answer, call finish with "
    + ("the query_id of the query that produces it. "
       if VARIANT == "validated" else "the one SQL query that produces it. ")
    + "If the database does not contain the data needed, call finish with answerable=false "
    "and say why.")

PLAN_TOOL = {"type": "function", "function": {
    "name": "submit_plan",
    "description": "Say whether the schema can answer the question, and how.",
    "parameters": {"type": "object", "properties": {
        "answerable": {"type": "boolean",
                       "description": "Whether the schema holds the data the question needs."},
        "reason": {"type": "string",
                   "description": "One sentence. If not answerable, name what is missing."},
        "tables": {"type": "array", "items": {"type": "string"},
                   "description": "Tables the query needs. Empty if not answerable."},
        "steps": {"type": "array", "items": {"type": "string"},
                  "description": "2 to 4 short steps. Empty if not answerable."}},
        "required": ["answerable", "reason", "tables", "steps"]}}}
FINAL_QUERY = ({"query_id": {"type": "integer", "description":
                             "query_id of the run_sql call whose result is the answer; "
                             "omit if not answerable."}}
               if VARIANT == "validated" else
               {"sql": {"type": "string", "description": "Final query; omit if not answerable."}})
TOOLS = [
    {"type": "function", "function": {
        "name": "run_sql",
        "description": "Run one read-only SQL query. Returns at most "
                       f"{MAX_ROWS_TO_MODEL} rows.",
        "parameters": {"type": "object", "properties": {"sql": {"type": "string"}},
                       "required": ["sql"]}}},
    {"type": "function", "function": {
        "name": "finish",
        "description": "Give the final answer and end the run.",
        "parameters": {"type": "object", "properties": dict(
            {"answerable": {"type": "boolean"}}, **FINAL_QUERY,
            summary={"type": "string", "description": "One or two sentences for the user."}),
            "required": ["answerable", "summary"]}}},
]


def version():
    """Git commit of the code that produced a log, so every run can be traced to it."""
    try:
        out = subprocess.run(["git", "describe", "--always", "--dirty"], cwd=str(ROOT),
                             capture_output=True, text=True).stdout.strip()
    except OSError:
        out = ""
    return out or "unknown"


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


def load_schema(con):
    """Every table and its columns in one retrieval: {table: [(column, type), ...]}."""
    _, rows, _ = query(con, "SELECT table_name, column_name, data_type FROM duckdb_columns() "
                            "WHERE NOT internal ORDER BY table_name, column_index", 5000)
    schema = {}
    for table, column, dtype in rows:
        schema.setdefault(table, []).append((column, dtype))
    return schema


def schema_text(schema, tables=None, types=False):
    """One line per table: 'table: column, column, ...'."""
    return "\n".join("%s: %s" % (t, ", ".join(c + " " + d if types else c for c, d in schema[t]))
                     for t in (schema if tables is None else tables))


def has_data(rows):
    """False for no rows or only NULLs, e.g. SUM over a year with no sales."""
    return any(value is not None for row in rows for value in row)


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
                print("\nPlan: %s\n%s\n" % (
                    "answerable, using " + ", ".join(fields["tables"] or [])
                    if fields["answerable"] else "not answerable: " + (fields["reason"] or ""),
                    fields["text"]))
            elif event == "tool_call":
                out = fields["output"]
                shown = fields["input"].get("sql") or ""
                note = ("ERROR " + out["error"] if "error" in out else
                        "%d rows" % len(out["rows"]) if "rows" in out else
                        "%d tables, %d columns" % (out["tables"], out["columns"])
                        if "tables" in out else "ok")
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
    tokens = {"input": 0, "output": 0, "cached": 0}
    result = {"run_id": run_id, "question": question, "answerable": None, "sql": None,
              "columns": [], "rows": [], "summary": "", "error": None, "steps": 0}
    con = duckdb.connect(str(DB), read_only=True)  # the agent can never change data

    def llm(step, messages, tools, tool_choice=None):
        t0 = time.time()
        kwargs = {"tool_choice": tool_choice} if tool_choice else {}
        resp = client.chat.completions.create(model=MODEL, messages=messages, tools=tools, **kwargs)
        msg = resp.choices[0].message
        # input tokens the provider served from its prompt cache (a subset of input)
        cached = getattr(getattr(resp.usage, "prompt_tokens_details", None), "cached_tokens", 0) or 0
        tokens["input"] += resp.usage.prompt_tokens
        tokens["output"] += resp.usage.completion_tokens
        tokens["cached"] += cached
        calls = msg.tool_calls or []
        log.write("llm_call", step=step, ms=int((time.time() - t0) * 1000),
                  input_tokens=resp.usage.prompt_tokens, cached_tokens=cached,
                  output_tokens=resp.usage.completion_tokens,
                  messages_sent=len(messages), text=msg.content,
                  tool_calls=[c.function.name for c in calls])
        return msg, calls

    try:
        log.write("input", question=question, model=MODEL, system=SYSTEM_PLAN,
                  version=version(), variant=VARIANT)

        # 1. Retrieve: the whole schema in one go, by the program. The model never has to
        #    hunt table by table, so "not found yet" cannot be confused with "not there".
        t0 = time.time()
        schema = load_schema(con)
        log.write("tool_call", step="schema", tool="load_schema", input={},
                  output={"tables": len(schema), "columns": sum(map(len, schema.values()))},
                  ms=int((time.time() - t0) * 1000))

        # 2. Plan: one forced decision with every column in view and no other tool.
        _, calls = llm("plan", [{"role": "system", "content": SYSTEM_PLAN + "\n\nSchema:\n" + schema_text(schema)},
                                {"role": "user", "content": question}],
                       [PLAN_TOOL], {"type": "function", "function": {"name": "submit_plan"}})
        if not calls:
            raise RuntimeError("plan step returned no plan")
        plan = json.loads(calls[0].function.arguments)
        text = "\n".join("%d. %s" % (i + 1, s) for i, s in enumerate(plan.get("steps") or []))
        log.write("plan", text=text, answerable=plan.get("answerable"),
                  reason=plan.get("reason"), tables=plan.get("tables"))

        done = not plan.get("answerable")
        if done:
            result.update(answerable=False, summary=plan.get("reason") or "")
        else:
            # 3. Query: only the chosen tables' columns travel on from here.
            chosen = [t for t in plan.get("tables") or [] if t in schema]
            messages = [{"role": "system", "content": SYSTEM_QUERY},
                        {"role": "user", "content":
                         "%s\n\nPlan:\n%s\n\nColumns of the tables the plan uses:\n%s\n\n"
                         "Other tables (columns not shown): %s" % (
                             question, text, schema_text(schema, chosen, types=True),
                             ", ".join(t for t in schema if t not in chosen))}]
        ran = {}  # query_id -> (sql, result had data), for queries that ran without error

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
                    if c.function.name == "run_sql":
                        cols, rows, truncated = query(con, args["sql"], MAX_ROWS_TO_MODEL)
                        out = {"columns": cols, "rows": rows, "truncated": truncated}
                        if VARIANT == "validated":
                            # ponytail: judged on the rows shown to the model (first 20);
                            # check the full result if answers may start with NULL rows
                            ran[len(ran) + 1] = (args["sql"], has_data(rows))
                            out = dict(query_id=len(ran), **out)
                    elif c.function.name != "finish":
                        out = {"error": "unknown tool: " + c.function.name}
                    elif VARIANT == "validated" and args.get("answerable"):
                        qid = args.get("query_id")
                        qid = int(qid) if str(qid).isdigit() else None  # tolerate "2"
                        sql, with_data = ran.get(qid, (None, False))
                        if sql is None:
                            out = {"error": "finish needs the query_id of a query you ran with "
                                            "run_sql in this run. Run the final query first."}
                        elif not with_data:
                            out = {"error": "That query returned no data (no rows, or only NULL), "
                                            "which is not an answer. Fix the query and run it "
                                            "again, or call finish with answerable=false if the "
                                            "data is not there."}
                        else:
                            result.update(answerable=True, sql=sql, summary=args.get("summary", ""))
                            out, done = {"ok": True}, True
                    else:
                        result.update(answerable=bool(args.get("answerable")),
                                      sql=args.get("sql"), summary=args.get("summary", ""))
                        out, done = {"ok": True}, True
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
                  input_tokens=tokens["input"], cached_tokens=tokens["cached"],
                  output_tokens=tokens["output"])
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
