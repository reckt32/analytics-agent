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


def reply(content=None, calls=()):
    tool_calls = [NS(id="c%d" % i, function=NS(name=n, arguments=json.dumps(a)))
                  for i, (n, a) in enumerate(calls)]
    return NS(choices=[NS(message=NS(content=content, tool_calls=tool_calls or None))],
              usage=NS(prompt_tokens=10, completion_tokens=5))


class FakeClient:
    """Replays a fixed script of model replies and records what it was sent."""

    def __init__(self, script):
        self.script = list(script)
        self.sent = []
        self.chat = NS(completions=NS(create=self.create))

    def create(self, **kw):
        self.sent.append(kw)
        return self.script.pop(0)


def run_as(variant, script, question="?"):
    client = FakeClient(script)
    agent.VARIANT = variant
    try:
        return agent.run(question, client), client
    finally:
        agent.VARIANT = "baseline"


def events(r):
    return [json.loads(line) for line in open(r["log"])]


def tool_names(sent):
    return [t["function"]["name"] for t in sent.get("tools", [])]


def test_same_rows():
    assert same_rows([[1, "a"], [2, "b"]], [(2, "b"), (1, "a")])
    assert same_rows([[Decimal("1.004")]], [(1.0,)])
    assert not same_rows([[1]], [[2]])
    assert not same_rows([[1]], [[1], [1]])


def test_loop_logs_and_answers():
    r, _ = run_as("baseline", [
        reply("1. count rows"),
        reply(calls=[("run_sql", {"sql": "DROP TABLE customer"}),  # must be refused
                     ("describe_table", {"table": "x; DROP TABLE item"})]),
        reply(calls=[("finish", {"answerable": True, "sql": SQL, "summary": "100000"})]),
    ], "How many customers?")
    assert r["error"] is None and r["rows"] == [[100000]], r
    assert (r["tokens"]["input"], r["tokens"]["output"], r["steps"]) == (30, 15, 2)
    ev = events(r)
    assert [e["event"] for e in ev] == [
        "input", "llm_call", "plan", "llm_call", "tool_call", "tool_call",
        "llm_call", "tool_call", "final", "summary"]
    assert "error" in ev[4]["output"] and "error" in ev[5]["output"]


def test_not_answerable_and_step_limit():
    r, _ = run_as("baseline", [reply("plan"), reply(calls=[
        ("finish", {"answerable": False, "summary": "no such data"})])])
    assert r["answerable"] is False and r["error"] is None
    r, _ = run_as("baseline", [reply("plan")] + [reply("thinking")] * agent.MAX_STEPS)
    assert r["error"] and r["steps"] == agent.MAX_STEPS


def test_upfront_puts_whole_schema_in_prompt_and_offers_no_schema_tools():
    r, client = run_as("upfront", [reply("plan"), reply(calls=[
        ("finish", {"answerable": True, "sql": SQL, "summary": "ok"})])])
    system = client.sent[0]["messages"][0]["content"]
    assert "ss_ticket_number BIGINT" in system and "w_warehouse_name" in system
    assert tool_names(client.sent[1]) == ["run_sql", "finish"]
    assert r["rows"] == [[100000]] and events(r)[1]["tool"] == "load_schema"


def test_gate_ends_unanswerable_question_in_one_model_call():
    r, client = run_as("gate", [reply(calls=[("submit_plan", {
        "answerable": False, "reason": "no satisfaction data", "tables": [], "steps": []})])])
    assert r["answerable"] is False and r["summary"] == "no satisfaction data"
    assert r["error"] is None and r["steps"] == 0 and len(client.sent) == 1
    assert tool_names(client.sent[0]) == ["submit_plan"]
    assert "ss_ticket_number" in client.sent[0]["messages"][0]["content"]
    assert [e["event"] for e in events(r)] == [
        "input", "tool_call", "llm_call", "plan", "final", "summary"]


def test_gate_query_step_sees_only_the_chosen_tables():
    r, client = run_as("gate_strict", [
        reply(calls=[("submit_plan", {"answerable": True, "reason": "customer table",
                                      "tables": ["customer", "not_a_table"],
                                      "steps": ["count rows"]})]),
        reply(calls=[("finish", {"answerable": True, "sql": SQL, "summary": "ok"})])])
    assert "similar-sounding" in client.sent[0]["messages"][0]["content"]
    prompt = client.sent[1]["messages"][1]["content"]
    assert "c_customer_sk BIGINT" in prompt and "1. count rows" in prompt
    assert "ss_ticket_number" not in prompt and "store_sales" in prompt  # name only
    assert tool_names(client.sent[1]) == ["run_sql", "finish"]
    assert r["rows"] == [[100000]] and events(r)[3]["tables"] == ["customer", "not_a_table"]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
