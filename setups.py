"""The setups, oldest first. Each one changes one thing compared with the one it is made from."""

from dataclasses import replace

from agent import Setup

FIRST = Setup(
    name="1-first",
    prompt="You answer questions about the orders of a shop. Use the tools to look things up. Today is 1 December 2026.",
)

# The traces show that nearly all the time goes to the model. By default Ollama put only a part of it on the 4 GB graphics card.
# Twice as fast, but the laptop got too hot after about 90 seconds and hibernated, twice. Never finished, and not used below.
ON_CARD = replace(FIRST, name="2-on-the-card", options={"num_gpu": 99})

# Correct answers came with a wrong warning, because the model read "more": true as "there are better rows".
CLEAR_MORE = replace(FIRST, name="3-clear-more", prompt=FIRST.prompt + (
    ' In a tool result, "more": true only means that the list was cut at its limit. The rows you got are right and in the right'
    " order, so do not mention it when they answer the question."))

# Question 6 failed by one cent: right numbers from the tool, wrong division by the model.
CALCULATOR = replace(CLEAR_MORE, name="4-calculator", calculator=True,
                     prompt=CLEAR_MORE.prompt + " Do every calculation with the calculate tool.")

# Most output tokens are thinking. Does it work without?
NO_THINKING = replace(CALCULATOR, name="5-no-thinking", think=False)

# In question 7 one model call did not finish in ten minutes: no answer. The average call needs about 900 output tokens.
# With a limit the runaway call is an error span after about five minutes at most, and the agent asks once more.
LIMIT = replace(CALCULATOR, name="6-limit", options={"num_predict": 3000})

SETUPS = {s.name: s for s in (FIRST, ON_CARD, CLEAR_MORE, CALCULATOR, NO_THINKING, LIMIT)}
