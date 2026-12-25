"""The setups that were measured, oldest first."""

from agent import Setup

FIRST = Setup(
    name="1-first",
    prompt="You answer questions about the orders of a shop. Use the tools to look things up. Today is 1 December 2026.",
)

SETUPS = {s.name: s for s in (FIRST,)}
