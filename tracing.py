"""Sentry spans for an agent that no Sentry integration covers: Ollama for the model, MCP for the tools.

One question is one `invoke_agent` span. Its children are `chat` spans (model calls) and `execute_tool` spans.
Names: https://docs.sentry.io/platforms/python/agent-tracing/manual-instrumentation/
"""

import json
import os
from contextlib import contextmanager
from pathlib import Path

import sentry_sdk

AGENT = "orders-agent"
PROVIDER = "ollama"
# What people and the shop wrote. SENTRY_TEXT=off keeps all of it out of Sentry; tokens, times and errors still go there.
TEXT = {"gen_ai.system_instructions", "gen_ai.input.messages", "gen_ai.output.messages",
        "gen_ai.tool.call.arguments", "gen_ai.tool.call.result", "sentry.status.message"}


def send_text() -> bool:
    return os.environ.get("SENTRY_TEXT", "on") != "off"


def put(span, key: str, value) -> None:
    if key not in TEXT or send_text():
        span.set_attribute(key, value)


def start(release: str) -> None:
    """Without a DSN nothing is sent and the agent still works."""
    dsn = os.environ.get("SENTRY_DSN", "")
    if not dsn and (path := os.environ.get("SENTRY_DSN_FILE")):
        dsn = Path(path).read_text().strip()
    sentry_sdk.init(
        dsn=dsn or None,
        release=f"{AGENT}@{release}",
        traces_sample_rate=1.0,
        # This covers Sentry's own integrations. The spans below are written by hand, so put() has to do it for them.
        data_collection={"gen_ai": {"inputs": send_text(), "outputs": send_text()}},
    )


@contextmanager
def _span(operation: str, name: str, conversation: str, **attributes):
    with sentry_sdk.start_span(
        name=f"{operation} {name}",
        attributes={
            "sentry.op": f"gen_ai.{operation}",
            "gen_ai.operation.name": operation,
            "gen_ai.agent.name": AGENT,
            "gen_ai.conversation.id": conversation,
        },
    ) as span:
        for key, value in attributes.items():
            put(span, f"gen_ai.{key}", value)
        yield span


def agent(conversation: str, model: str):
    return _span("invoke_agent", AGENT, conversation, **{"request.model": model, "provider.name": PROVIDER})


def chat(conversation: str, model: str, messages: list[dict], tools: list[dict], options: dict):
    system = "\n".join(m["content"] for m in messages if m["role"] == "system")
    attributes = {
        "provider.name": PROVIDER,
        "request.model": model,
        "system_instructions": system,
        "input.messages": json.dumps([_message(m) for m in messages if m["role"] != "system"]),
        "tool.definitions": json.dumps([t["function"] for t in tools]),
    }
    if "num_predict" in options:
        attributes["request.max_tokens"] = options["num_predict"]
    if "temperature" in options:
        attributes["request.temperature"] = float(options["temperature"])
    return _span("chat", model, conversation, **attributes)


def tool(conversation: str, name: str, description: str, arguments: dict):
    return _span("execute_tool", name, conversation, **{
        "tool.name": name, "tool.description": description, "tool.call.arguments": json.dumps(arguments)})


def chat_result(span, reply: dict) -> None:
    prompt, output = reply.get("prompt_eval_count", 0), reply.get("eval_count", 0)
    span.set_attribute("gen_ai.response.model", reply["model"])
    put(span, "gen_ai.output.messages", json.dumps([_message(reply["message"])]))
    span.set_attribute("gen_ai.response.finish_reasons", json.dumps([reply.get("done_reason", "stop")]))
    span.set_attribute("gen_ai.usage.input_tokens", prompt)
    span.set_attribute("gen_ai.usage.output_tokens", output)
    span.set_attribute("gen_ai.usage.total_tokens", prompt + output)
    if reply.get("eval_duration"):
        span.set_attribute("gen_ai.response.tokens_per_second", round(output / (reply["eval_duration"] / 1e9), 1))


def failed(span, kind: str, message: str) -> None:
    span.status = "error"
    span.set_attribute("error.type", kind)
    put(span, "sentry.status.message", message[:300])


def _message(message: dict) -> dict:
    """An Ollama message in the shape Sentry shows as a conversation."""
    if message["role"] == "tool":
        return {"role": "tool", "parts": [{"type": "tool_call_response", "id": message["tool_call_id"],
                                           "name": message["tool_name"], "content": message["content"]}]}
    parts = []
    if message.get("thinking"):
        parts.append({"type": "reasoning", "content": message["thinking"]})
    if message.get("content"):
        parts.append({"type": "text", "content": message["content"]})
    for call in message.get("tool_calls") or []:
        parts.append({"type": "tool_call", "id": call.get("id", ""), "name": call["function"]["name"],
                      "arguments": call["function"]["arguments"]})
    return {"role": message["role"], "parts": parts}
