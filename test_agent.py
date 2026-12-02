"""Checks that need no API key: python test_agent.py"""
import json
import tempfile
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace as NS

import agent
from eval import same_rows

agent.LOGS = Path(tempfile.mkdtemp())  # keep test runs out of the real logs folder


def reply(content=None, calls=()):
    tool_calls = [NS(id="c%d" % i, function=NS(name=n, arguments=json.dumps(a)))
                  for i, (n, a) in enumerate(calls)]
    return NS(choices=[NS(message=NS(content=content, tool_calls=tool_calls or None))],
              usage=NS(prompt_tokens=10, completion_tokens=5))


class FakeClient:
    """Replays a fixed script of model replies."""

    def __init__(self, script):
        self.script = list(script)
        self.chat = NS(completions=NS(create=lambda **kw: self.script.pop(0)))


def test_same_rows():
    assert same_rows([[1, "a"], [2, "b"]], [(2, "b"), (1, "a")])
    assert same_rows([[Decimal("1.004")]], [(1.0,)])
    assert not same_rows([[1]], [[2]])
    assert not same_rows([[1]], [[1], [1]])


def test_loop_logs_and_answers():
    sql = "SELECT count(*) FROM customer"
    r = agent.run("How many customers?", FakeClient([
        reply("1. count rows"),
        reply(calls=[("run_sql", {"sql": "DROP TABLE customer"}),  # must be refused
                     ("describe_table", {"table": "x; DROP TABLE item"})]),
        reply(calls=[("finish", {"answerable": True, "sql": sql, "summary": "100000"})]),
    ]))
    assert r["error"] is None and r["rows"] == [[100000]], r
    assert r["tokens"] == {"input": 30, "output": 15} and r["steps"] == 2
    events = [json.loads(line) for line in open(r["log"])]
    assert [e["event"] for e in events] == [
        "input", "llm_call", "plan", "llm_call", "tool_call", "tool_call",
        "llm_call", "tool_call", "final", "summary"]
    assert "error" in events[4]["output"] and "error" in events[5]["output"]


def test_not_answerable_and_step_limit():
    r = agent.run("?", FakeClient([reply("plan"), reply(calls=[
        ("finish", {"answerable": False, "summary": "no such data"})])]))
    assert r["answerable"] is False and r["error"] is None
    r = agent.run("?", FakeClient([reply("plan")] + [reply("thinking")] * agent.MAX_STEPS))
    assert r["error"] and r["steps"] == agent.MAX_STEPS


def test_guard_blocks_repeated_call():
    sql = "SELECT count(*) FROM customer"
    agent.VARIANT = "guard"
    try:
        r = agent.run("?", FakeClient([
            reply("plan"),
            reply(calls=[("describe_table", {"table": "store"})]),
            reply(calls=[("describe_table", {"table": "store"}), ("run_sql", {"sql": sql})]),
            reply(calls=[("finish", {"answerable": True, "sql": sql, "summary": "ok"})])]))
    finally:
        agent.VARIANT = "baseline"
    calls = [json.loads(line) for line in open(r["log"])]
    calls = [e for e in calls if e["event"] == "tool_call"]
    assert "columns" in calls[0]["output"]            # first call runs
    assert calls[1]["output"]["repeat_of_step"] == 1  # the repeat does not
    assert calls[2]["output"]["rows"] == [[100000]] and r["rows"] == [[100000]]


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
