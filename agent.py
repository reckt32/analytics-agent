"""Analytics question agent over the TPC-DS retail dataset in DuckDB.

Outcome: given a business question about the TPC-DS dataset, return the answer
and the SQL query that produced it, or say the question is not answerable.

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
MAX_STEPS = 12          # LLM turns in the loop before we give up
MAX_ROWS_TO_MODEL = 20  # rows of any query result the model gets to see
MAX_ROWS_FINAL = 1000   # rows kept for the final answer
SQL_TIMEOUT_S = 30

# EXPERIMENT (temporary): which schema-retrieval design is on.
#   baseline     Phase 1: the model looks the schema up one table at a time
#   upfront      the complete schema is in the prompt; no schema tools
#   gate         a tool-free plan step sees the complete schema, decides whether the
#                question is answerable and picks tables; the query step sees only those
#   gate_strict  gate, plus a rule against answering from a merely similar column
VARIANT = os.environ.get("AGENT_VARIANT", "baseline")

ROLE = "You answer business questions about a retail database (the TPC-DS dataset) stored in DuckDB. "
ANSWER_RULES = ("Return exactly the columns the question asks for, in the order asked. "
                "When you have the answer, call finish with the one SQL query that produces it. "
                "If the database does not contain the data needed, call finish with "
                "answerable=false and say why.")
COMPLETE = "This is the complete schema: every table and every column."
SYSTEM = ROLE + "Use the tools to inspect the schema and run SQL. " + ANSWER_RULES
SYSTEM_UPFRONT = ROLE + COMPLETE + " Use run_sql to run queries. " + ANSWER_RULES
SYSTEM_PLAN = (ROLE + COMPLETE + " Decide whether the question can be answered from it, "
               "and if so which tables are needed. Call submit_plan.")
SYSTEM_QUERY = ROLE + "Use run_sql to run queries. " + ANSWER_RULES
STRICT = (" A similar-sounding column is not enough: if the question asks about something"
          " (a measure, a sales channel, a kind of person) that no table or column records,"
          " it is not answerable.")
INSTRUCTIONS = {"baseline": SYSTEM, "upfront": SYSTEM_UPFRONT,
                "gate": SYSTEM_PLAN, "gate_strict": SYSTEM_PLAN + STRICT}
if VARIANT not in INSTRUCTIONS:
    sys.exit("unknown AGENT_VARIANT %r; use one of %s" % (VARIANT, ", ".join(INSTRUCTIONS)))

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
QUERY_TOOLS = TOOLS[2:]  # run_sql and finish: no schema lookups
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
    tokens = {"input": 0, "output": 0, "cached": 0}
    result = {"run_id": run_id, "question": question, "answerable": None, "sql": None,
              "columns": [], "rows": [], "summary": "", "error": None, "steps": 0}
    con = duckdb.connect(str(DB), read_only=True)  # the agent can never change data

    def llm(step, messages, tools=None, tool_choice=None):
        t0 = time.time()
        kwargs = {}
        if tools:
            kwargs["tools"] = tools
        if tool_choice:
            kwargs["tool_choice"] = tool_choice
        resp = client.chat.completions.create(model=MODEL, messages=messages, **kwargs)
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
        system = INSTRUCTIONS[VARIANT]
        log.write("input", question=question, model=MODEL, system=system,
                  version=version(), variant=VARIANT)
        tools = TOOLS
        messages = None  # stays None if the plan step already settles the answer

        if VARIANT != "baseline":  # one retrieval of the whole schema, done by the program
            t0 = time.time()
            schema = load_schema(con)
            log.write("tool_call", step="schema", tool="load_schema", input={},
                      output={"tables": len(schema), "columns": sum(map(len, schema.values()))},
                      ms=int((time.time() - t0) * 1000))
            tools = QUERY_TOOLS

        if VARIANT in ("gate", "gate_strict"):
            _, calls = llm("plan", [{"role": "system", "content": system + "\n\nSchema:\n" + schema_text(schema)},
                                    {"role": "user", "content": question}],
                           [PLAN_TOOL], {"type": "function", "function": {"name": "submit_plan"}})
            if not calls:
                raise RuntimeError("plan step returned no plan")
            plan = json.loads(calls[0].function.arguments)
            text = "\n".join("%d. %s" % (i + 1, s) for i, s in enumerate(plan.get("steps") or []))
            log.write("plan", text=text, answerable=plan.get("answerable"),
                      reason=plan.get("reason"), tables=plan.get("tables"))
            if not plan.get("answerable"):
                result.update(answerable=False, summary=plan.get("reason") or "")
            else:
                chosen = [t for t in plan.get("tables") or [] if t in schema]
                messages = [{"role": "system", "content": SYSTEM_QUERY},
                            {"role": "user", "content":
                             "%s\n\nPlan:\n%s\n\nColumns of the tables the plan uses:\n%s\n\n"
                             "Other tables (columns not shown): %s" % (
                                 question, text, schema_text(schema, chosen, types=True),
                                 ", ".join(t for t in schema if t not in chosen))}]
        else:
            if VARIANT == "upfront":
                system += "\n\nSchema:\n" + schema_text(schema, types=True)
            messages = [{"role": "system", "content": system},
                        {"role": "user", "content": question}]
            plan, _ = llm("plan", messages + [{"role": "user", "content":
                          "Before using any tool, write a short numbered plan (2 to 4 steps)."}])
            log.write("plan", text=plan.content)
            messages.append({"role": "assistant", "content": plan.content or ""})
            messages.append({"role": "user", "content": "Carry out the plan."})

        done = messages is None
        while not done and result["steps"] < MAX_STEPS:
            result["steps"] += 1
            msg, calls = llm(result["steps"], messages, tools)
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
                        out = run_tool(con, c.function.name, args)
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
