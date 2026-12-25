"""The agent loop and its spans, with a scripted model and the real MCP server. No Ollama, nothing sent to Sentry."""

import asyncio
import json
import sys
from pathlib import Path

import httpx
import pytest
import sentry_sdk
from mcp import Client, StdioServerParameters
from sentry_sdk.transport import Transport

ROOT = Path(__file__).resolve().parent.parent
SERVER = ROOT.parent / "orders-mcp-server"
sys.path[:0] = [str(ROOT), str(SERVER)]

import seed  # from orders-mcp-server
import tracing
from calculator import calculate
from agent import Agent, Setup


@pytest.fixture(scope="module")
def shop(tmp_path_factory):
    path = tmp_path_factory.mktemp("shop") / "shop.db"
    seed.create(path)
    return path


@pytest.fixture
def spans(monkeypatch):
    """Call it after a run: the attributes of every agent span, in the order they were opened."""
    opened, real = [], sentry_sdk.start_span

    def start_span(**kwargs):
        opened.append((kwargs["name"], span := real(**kwargs)))
        return span

    sentry_sdk.init(dsn="https://key@localhost/1", traces_sample_rate=1.0, transport=lambda envelope: None)
    monkeypatch.setattr(sentry_sdk, "start_span", start_span)
    yield lambda: [{"name": name, **span.get_attributes()} for name, span in opened if "gen_ai.agent.name" in span.get_attributes()]
    sentry_sdk.init()


def say(text="", *calls):
    message = {"role": "assistant", "content": text}
    if calls:
        message["tool_calls"] = [{"function": {"name": n, "arguments": a}} for n, a in calls]
    return {"model": "scripted", "message": message, "done_reason": "stop",
            "prompt_eval_count": 100, "eval_count": 10, "eval_duration": 500_000_000}


def run(shop, replies, setup=Setup("test", "Answer.")):
    requests = []

    def model(request):
        requests.append(json.loads(request.content))
        reply = replies[min(len(requests), len(replies)) - 1]
        return httpx.Response(200, json=reply) if reply else httpx.Response(500)

    async def go():
        server = StdioServerParameters(command=sys.executable, args=[str(SERVER / "server.py")], env={"SHOP_DB": str(shop)})
        async with Client(server) as mcp:
            agent = Agent(mcp, setup)
            agent.http = httpx.AsyncClient(transport=httpx.MockTransport(model))
            await agent.load_tools()
            return await agent.ask("How much in October?", conversation="c1")

    return asyncio.run(go()), requests


OCTOBER = {"first_day": "2026-10-01", "last_day": "2026-10-31", "group_by": "month"}


def test_tool_result_reaches_the_model(shop):
    result, requests = run(shop, [say("", ("sales", OCTOBER)), say("Done.")])
    assert result.answer == "Done." and result.tools == ["sales"] and result.steps == 2
    assert result.input_tokens == 200 and result.output_tokens == 20
    assert "revenue_eur" in requests[1]["messages"][-1]["content"]


def test_spans_describe_every_step(shop, spans):
    run(shop, [say("", ("sales", OCTOBER)), say("Done.")])
    seen = spans()
    assert [s["name"] for s in seen] == ["invoke_agent orders-agent", "chat qwen3:4b", "execute_tool sales", "chat qwen3:4b"]
    assert {s["gen_ai.conversation.id"] for s in seen} == {"c1"}
    assert seen[1]["gen_ai.usage.input_tokens"] == 100 and seen[1]["gen_ai.response.tokens_per_second"] == 20.0
    assert json.loads(seen[2]["gen_ai.tool.call.arguments"]) == OCTOBER


def test_a_bad_tool_call_is_an_error_span_and_the_agent_goes_on(shop, spans):
    result, _ = run(shop, [say("", ("sales", {"group_by": "week"})), say("", ("no_such_tool", {})), say("Sorry.")])
    assert result.answer == "Sorry."
    assert [s.get("error.type") is not None for s in spans() if s["name"].startswith("execute_tool")] == [True, True]


def test_it_stops_after_max_steps(shop, spans):
    result, requests = run(shop, [say("", ("sales", OCTOBER))], Setup("test", "Answer.", max_steps=3))
    assert result.answer == "" and len(requests) == 3
    assert spans()[0]["error.type"] == "no_answer"


def test_a_failed_model_call_ends_the_question_not_the_program(shop, spans):
    result, _ = run(shop, [say("", ("sales", OCTOBER)), None])
    assert result.answer == "" and result.steps == 1
    assert "HTTPStatusError" in spans()[0]["sentry.status.message"]


def test_a_call_that_hits_the_output_limit_is_an_error_and_is_asked_once_more(shop, spans):
    endless = {**say(""), "done_reason": "length", "eval_count": 3000}
    result, requests = run(shop, [say("", ("sales", OCTOBER)), endless, say("Done.")])
    assert result.answer == "Done." and result.cut_off == 1
    assert requests[1]["messages"] == requests[2]["messages"]  # the half answer is not in the second try
    assert [s.get("error.type") for s in spans() if s["name"].startswith("chat")] == [None, "output_limit", None]

    result, requests = run(shop, [endless])
    assert result.answer == "" and len(requests) == 2


@pytest.mark.parametrize("setting, arrives", [("on", True), ("off", False)])
def test_sentry_text_off_keeps_every_text_on_this_computer(shop, monkeypatch, setting, arrives):
    sent, init = [], sentry_sdk.init

    class Collect(Transport):
        def capture_envelope(self, envelope):
            sent.append(envelope.serialize())

    monkeypatch.setenv("SENTRY_DSN", "https://key@localhost/1")
    monkeypatch.setenv("SENTRY_TEXT", setting)
    monkeypatch.setattr(sentry_sdk, "init", lambda **k: init(**k, transport=Collect))
    tracing.start("test")
    bad = {"group_by": "BADGROUP"}
    run(shop, [say("", ("sales", OCTOBER)), say("", ("sales", bad)), say("MODELANSWER")], Setup("test", "SHOPPROMPT"))
    sentry_sdk.flush(5)
    init()
    everything = b"".join(sent)
    assert b"invoke_agent" in everything and b"gen_ai.usage.input_tokens" in everything and b"tool_error" in everything
    for text in (b"How much in October?", b"SHOPPROMPT", b"MODELANSWER", b"2026-10-31", b"revenue_eur", b"BADGROUP"):
        assert (text in everything) is arrives, text


def test_calculator_is_exact_and_only_calculates():
    assert calculate("482,582.31 / 785").startswith("614.754")
    assert calculate("-(2 + 3) * 4") == "-20"
    for bad in ("__import__('os')", "a + 1", "2 ** 9", "1 / 0", "'a' * 3", "1 +", "1" * 201):
        with pytest.raises(ValueError):
            calculate(bad)


def test_the_calculator_is_there_only_when_the_setup_asks_for_it(shop, spans):
    replies = [say("", ("calculate", {"expression": "482582.31 / 785"})), say("614.75")]
    _, requests = run(shop, replies, Setup("test", "Answer.", calculator=True))
    assert "calculate" in [t["function"]["name"] for t in requests[0]["tools"]]
    assert requests[1]["messages"][-1]["content"].startswith("614.754")
    assert not any(s.get("error.type") for s in spans() if s["name"] == "execute_tool calculate")

    _, requests = run(shop, replies)
    assert "calculate" not in [t["function"]["name"] for t in requests[0]["tools"]]
    assert "614.754" not in requests[1]["messages"][-1]["content"]
