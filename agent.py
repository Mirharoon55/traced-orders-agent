"""An agent that answers a shop owner's questions about orders, with a small open model on your own computer."""

import os
import time
import uuid
from dataclasses import dataclass, field

import httpx
from mcp import Client

import tracing
from calculator import TOOL as CALCULATOR, calculate

OLLAMA = os.environ.get("OLLAMA_URL", "http://localhost:11434")


@dataclass(frozen=True)
class Setup:
    """Everything that can be tuned. The name becomes the Sentry release, so two setups can be compared there."""

    name: str
    prompt: str
    model: str = "qwen3:4b"
    think: bool = True
    options: dict = field(default_factory=dict)
    max_steps: int = 8
    calculator: bool = False


@dataclass
class Result:
    answer: str
    tools: list[str]
    input_tokens: int = 0
    output_tokens: int = 0
    seconds: float = 0
    steps: int = 0
    cut_off: int = 0
    messages: list[dict] = field(default_factory=list)


class Agent:
    def __init__(self, mcp: Client, setup: Setup):
        self.mcp, self.setup = mcp, setup
        self.tools: list[dict] = []
        self.http = httpx.AsyncClient(timeout=600)

    async def load_tools(self) -> None:
        for t in (await self.mcp.list_tools()).tools:
            self.tools.append({"type": "function", "function": {
                "name": t.name, "description": t.description or "", "parameters": t.input_schema}})
        if self.setup.calculator:
            self.tools.append(CALCULATOR)

    async def ask(self, question: str, history: list[dict] | None = None, conversation: str | None = None) -> Result:
        conversation = conversation or uuid.uuid4().hex[:12]
        system = self.setup.prompt + "\n" + (self.mcp.instructions or "")
        messages = (history or [{"role": "system", "content": system}]) + [{"role": "user", "content": question}]
        result = Result("", [], messages=messages)
        problem, started = "", time.perf_counter()
        with tracing.agent(conversation, self.setup.model) as span:
            for _ in range(self.setup.max_steps):
                try:
                    reply, cut_off = await self._chat(conversation, messages, result)
                except httpx.HTTPError as error:  # Sentry marks the chat span itself as failed
                    problem = f", the last one failed: {type(error).__name__}"
                    break
                if cut_off:  # half a thought is no use to the next call: ask the same thing once more, then give up
                    result.cut_off += 1
                    if result.cut_off > 1:
                        problem = ", two of them hit the output limit"
                        break
                    continue
                messages.append(reply)
                if not reply.get("tool_calls"):
                    result.answer = reply.get("content", "").strip()
                    break
                for call in reply["tool_calls"]:
                    messages.append(await self._call(conversation, call, result))
            if not result.answer:
                tracing.failed(span, "no_answer", f"No answer after {result.steps} model calls{problem}")
        result.seconds = time.perf_counter() - started
        return result

    async def _chat(self, conversation: str, messages: list[dict], result: Result) -> tuple[dict, bool]:
        s = self.setup
        with tracing.chat(conversation, s.model, messages, self.tools, s.options) as span:
            response = await self.http.post(f"{OLLAMA}/api/chat", json={
                "model": s.model, "messages": messages, "tools": self.tools, "think": s.think,
                "options": s.options, "stream": False})
            response.raise_for_status()
            reply = response.json()
            for call in reply["message"].get("tool_calls") or []:
                call.setdefault("id", uuid.uuid4().hex[:8])
            tracing.chat_result(span, reply)
            cut_off = reply.get("done_reason") == "length"
            if cut_off:
                tracing.failed(span, "output_limit", f"Stopped after {reply.get('eval_count', 0)} output tokens")
        result.steps += 1
        result.input_tokens += reply.get("prompt_eval_count", 0)
        result.output_tokens += reply.get("eval_count", 0)
        return reply["message"], cut_off

    async def _call(self, conversation: str, call: dict, result: Result) -> dict:
        name, arguments = call["function"]["name"], call["function"]["arguments"]
        description = next((t["function"]["description"] for t in self.tools if t["function"]["name"] == name), "")
        result.tools.append(name)
        with tracing.tool(conversation, name, description, arguments) as span:
            try:
                if name == "calculate" and self.setup.calculator:
                    text = calculate(**arguments)
                else:
                    answer = await self.mcp.call_tool(name, arguments)
                    text = "\n".join(c.text for c in answer.content if c.type == "text")
                    if answer.is_error:
                        tracing.failed(span, "tool_error", text)
            except Exception as error:  # the model may ask for a tool that does not exist
                text = f"{type(error).__name__}: {error}"
                tracing.failed(span, type(error).__name__, text)
            tracing.put(span, "gen_ai.tool.call.result", text)
        return {"role": "tool", "tool_name": name, "tool_call_id": call["id"], "content": text}
