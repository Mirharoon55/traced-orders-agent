"""One conversation of three turns, where every turn needs the one before it. Sentry shows it under Conversations.

Usage: python converse.py <setup>
"""

import asyncio
import sys
import time

import sentry_sdk
from mcp import Client, StdioServerParameters

import tracing
from agent import Agent
from evaluate import SERVER, questions
from setups import SETUPS

# Four customers are called Anna Moreau, and one of them lives in Portugal.
TURNS = ["What is the status of Anna Moreau's last order?", "I mean the one in Portugal.", "What is in that order?"]


async def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    setup = SETUPS[sys.argv[1]]
    _, database = questions()
    tracing.start(setup.name)
    server = StdioServerParameters(command=sys.executable, args=[str(SERVER / "server.py")], env={"SHOP_DB": str(database)})
    async with Client(server) as mcp:
        agent, history = Agent(mcp, setup), None
        await agent.load_tools()
        conversation = f"{setup.name}-talk-{int(time.time())}"
        for turn in TURNS:
            sentry_sdk.new_trace()  # one trace per turn; the conversation id keeps them together
            r = await agent.ask(turn, history=history, conversation=conversation)
            history = r.messages
            print(f"> {turn}\n  [{', '.join(r.tools) or 'no tool'}; {r.seconds:.0f} s; in {r.input_tokens}, out {r.output_tokens}]\n{r.answer}\n", flush=True)
    sentry_sdk.flush(20)


if __name__ == "__main__":
    asyncio.run(main())
