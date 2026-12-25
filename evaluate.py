"""Asks the agent the 14 questions of orders-mcp-server and compares each answer with plain SQL.

Usage: python evaluate.py <setup> [question numbers]
Needs Ollama with qwen3:4b, and https://github.com/Mirharoon55/orders-mcp-server in the folder next to this one.
"""

import asyncio
import json
import re
import subprocess
import sys
import time
from pathlib import Path

import sentry_sdk
from mcp import Client, StdioServerParameters

import tracing
from agent import Agent
from setups import SETUPS

HERE = Path(__file__).resolve().parent
SERVER = HERE.parent / "orders-mcp-server"


def questions():
    sys.path.insert(0, str(SERVER / "eval"))
    import run  # makes the shop database in a temporary folder and works out the right answers with SQL

    return run.QUESTIONS, run.DB


def check(answer: str, must: list[str], must_not: list[str]) -> bool:
    plain = answer.replace(",", "").replace("*", "")
    found = [re.search(p, plain, re.IGNORECASE) for p in must]
    return bool(answer) and all(found) and not any(re.search(p, plain, re.IGNORECASE) for p in must_not)


def cool_down(limit: int = 60, longest: int = 240) -> None:
    """Wait, outside every measured span, until the graphics card is cool: a hot laptop slows down and then switches off."""
    end = time.time() + longest
    while time.time() < end:
        try:
            shown = subprocess.run(["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader"], capture_output=True, text=True)
            if int(shown.stdout.split()[0]) <= limit:
                return
        except (OSError, ValueError, IndexError):  # no such card in this computer
            return
        time.sleep(5)


async def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    setup, only = SETUPS[sys.argv[1]], [int(n) for n in sys.argv[2:]]
    asked, database = questions()
    tracing.start(setup.name)
    # A run that was stopped goes on where it was: finished questions are kept in a .part file.
    part = HERE / "results" / f"{setup.name}.part"
    part.parent.mkdir(exist_ok=True)
    rows = [json.loads(line) for line in part.read_text(encoding="utf-8").splitlines()] if part.exists() and not only else []
    done = {row["question"] for row in rows}
    server = StdioServerParameters(command=sys.executable, args=[str(SERVER / "server.py")], env={"SHOP_DB": str(database)})
    async with Client(server) as mcp:
        agent = Agent(mcp, setup)
        await agent.load_tools()
        for number, (question, must, must_not) in enumerate(asked, start=1):
            if number in done or only and number not in only:
                continue
            cool_down()
            sentry_sdk.new_trace()  # without this, all questions end up in one trace
            with sentry_sdk.start_span(name=f"question {number}", attributes={"sentry.op": "eval.question", "eval.question": number}) as span:
                r = await agent.ask(question, conversation=f"{setup.name}-q{number:02}-{int(time.time())}")
                passed = check(r.answer, must, must_not)
                span.set_attribute("eval.passed", passed)
            rows.append({"question": number, "passed": passed, "seconds": round(r.seconds, 1), "steps": r.steps, "cut_off": r.cut_off, "tools": r.tools,
                         "input_tokens": r.input_tokens, "output_tokens": r.output_tokens, "text": question, "answer": r.answer})
            # Single questions are extra runs of the same setup. They are kept apart from the full run.
            with (part if not only else part.with_name("extra_runs.jsonl")).open("a", encoding="utf-8") as file:
                file.write(json.dumps({"setup": setup.name, **rows[-1]} if only else rows[-1], ensure_ascii=False) + "\n")
            print(f"{number:2} {'PASS' if passed else 'FAIL'} {r.seconds:6.1f}s  in {r.input_tokens:6}  out {r.output_tokens:5}  "
                  f"steps {r.steps}  {', '.join(r.tools)}\n     {r.answer[:260]!r}", flush=True)
    sentry_sdk.flush(20)
    total = {k: round(sum(row[k] for row in rows), 1) for k in ("seconds", "input_tokens", "output_tokens", "steps")}
    print(f"{sum(row['passed'] for row in rows)} of {len(rows)} passed  {total}")
    if not only:
        (HERE / "results" / f"{setup.name}.json").write_text(
            json.dumps({"setup": setup.name, "model": setup.model, "total": total, "rows": rows}, indent=1, ensure_ascii=False), encoding="utf-8")
        part.unlink()


if __name__ == "__main__":
    asyncio.run(main())
