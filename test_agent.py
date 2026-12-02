"""Checks that need no API key: python test_agent.py"""
import json
import tempfile
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace as NS

import agent
from eval import same_rows

agent.LOGS = Path(tempfile.mkdtemp())  # keep test runs out of the real logs folder
SQL = "SELECT count(*) FROM customer"
EMPTY = "SELECT sum(ss_quantity) FROM store_sales WHERE ss_quantity < 0"  # one NULL


def reply(content=None, calls=()):
    tool_calls = [NS(id="c%d" % i, function=NS(name=n, arguments=json.dumps(a)))
                  for i, (n, a) in enumerate(calls)]
    return NS(choices=[NS(message=NS(content=content, tool_calls=tool_calls or None))],
              usage=NS(prompt_tokens=10, completion_tokens=5))


def plan(answerable=True, tables=("customer",), reason="ok"):
    return reply(calls=[("submit_plan", {"answerable": answerable, "reason": reason,
                                         "tables": list(tables), "steps": ["count rows"]})])


def sql(text):
    return reply(calls=[("run_sql", {"sql": text})])


def finish(query_id):
    return reply(calls=[("finish", {"answerable": True, "query_id": query_id, "summary": "x"})])


class FakeClient:
    """Replays a fixed script of model replies and records what it was sent."""

    def __init__(self, script):
        self.script = list(script)
        self.sent = []
        self.chat = NS(completions=NS(create=self.create))

    def create(self, **kw):
        self.sent.append(kw)
        return self.script.pop(0)


def run(script):
    client = FakeClient(script)
    return agent.run("?", client), client


def events(r):
    return [json.loads(line) for line in open(r["log"])]


def tool_names(sent):
    return [t["function"]["name"] for t in sent["tools"]]


def test_same_rows():
    assert same_rows([[1, "a"], [2, "b"]], [(2, "b"), (1, "a")])
    assert same_rows([[Decimal("1.004")]], [(1.0,)])
    assert not same_rows([[1]], [[2]])
    assert not same_rows([[1]], [[1], [1]])


def test_plan_ends_unanswerable_question_in_one_model_call():
    r, client = run([plan(False, (), "no satisfaction data")])
    assert r["answerable"] is False and r["summary"] == "no satisfaction data"
    assert r["error"] is None and r["steps"] == 0 and len(client.sent) == 1
    assert tool_names(client.sent[0]) == ["submit_plan"]          # nothing to wander with
    assert "ss_ticket_number" in client.sent[0]["messages"][0]["content"]  # whole schema
    assert [e["event"] for e in events(r)] == [
        "input", "tool_call", "llm_call", "plan", "final", "summary"]


def test_query_step_sees_only_the_chosen_tables():
    r, client = run([plan(tables=("customer", "not_a_table")), sql(SQL), finish(1)])
    prompt = client.sent[1]["messages"][1]["content"]
    assert "c_customer_sk BIGINT" in prompt and "1. count rows" in prompt
    assert "ss_ticket_number" not in prompt and "store_sales" in prompt  # name only
    assert tool_names(client.sent[1]) == ["run_sql", "finish"]    # no schema lookups
    assert r["rows"] == [[100000]] and events(r)[3]["tables"] == ["customer", "not_a_table"]


def test_loop_logs_every_call_and_cannot_change_data():
    r, _ = run([plan(),
                reply(calls=[("run_sql", {"sql": "DROP TABLE customer"}),  # must be refused
                             ("run_sql", {"sql": SQL})]),
                finish(1)])
    assert r["error"] is None and r["sql"] == SQL and r["rows"] == [[100000]], r
    assert (r["tokens"]["input"], r["tokens"]["output"], r["steps"]) == (30, 15, 2)
    ev = events(r)
    assert [e["event"] for e in ev] == [
        "input", "tool_call", "llm_call", "plan", "llm_call", "tool_call", "tool_call",
        "llm_call", "tool_call", "final", "summary"]
    assert "read-only" in ev[5]["output"]["error"] and ev[6]["output"]["query_id"] == 1


def test_query_step_can_still_give_up_and_stops_at_the_step_limit():
    r, _ = run([plan(), reply(calls=[("finish", {"answerable": False, "summary": "no 2010"})])])
    assert r["answerable"] is False and r["error"] is None and r["sql"] is None
    r, _ = run([plan()] + [reply("thinking")] * agent.MAX_STEPS)
    assert r["error"] and r["steps"] == agent.MAX_STEPS


def test_finish_needs_a_query_that_ran_and_returned_data():
    r, _ = run([plan(),
                finish(1),      # nothing has run yet
                sql(EMPTY),     # query 1: a single NULL
                finish(1),      # no data is not an answer
                sql(SQL),       # query 2
                finish("2")])   # a text id is tolerated
    out = [e["output"] for e in events(r) if e["event"] == "tool_call" and e["tool"] != "load_schema"]
    assert "Run the final query first" in out[0]["error"]
    assert out[1]["query_id"] == 1 and out[1]["rows"] == [[None]]
    assert "no data" in out[2]["error"]
    assert out[3]["query_id"] == 2 and out[4] == {"ok": True}
    assert r["sql"] == SQL and r["rows"] == [[100000]] and r["error"] is None and r["steps"] == 5


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
