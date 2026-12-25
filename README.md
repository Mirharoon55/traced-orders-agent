# traced-orders-agent

A small agent that answers a shop owner's questions about orders. It runs on your own computer with an open model, and every step it takes can be read in [Sentry](https://sentry.io).

- **Model:** Qwen3 4B through [Ollama](https://ollama.com). No paid API.
- **Tools:** the five read-only tools of [orders-mcp-server](https://github.com/Mirharoon55/orders-mcp-server).
- **Traces:** the Sentry Python SDK, with spans written by hand in [`tracing.py`](tracing.py), because this project calls Ollama and MCP directly.

## What one question looks like in Sentry

```
question 1                      right or wrong, checked with SQL
└─ invoke_agent orders-agent    the whole answer
   ├─ chat qwen3:4b             tokens in and out, thinking, why it stopped
   ├─ execute_tool sales        arguments and result
   └─ chat qwen3:4b
```

- A tool that fails, a model call that fails, and an agent that stops without an answer are all marked as errors.
- The name of the setup is the Sentry release, so two setups can be compared.
- `eval.passed` on the top span says whether the answer was right. A fast wrong answer looks fine in every other number.

## Run it

You need Python 3.11 or newer, Ollama, and orders-mcp-server in the folder next to this one.

```
ollama pull qwen3:4b
git clone https://github.com/Mirharoon55/orders-mcp-server
git clone https://github.com/Mirharoon55/traced-orders-agent
cd traced-orders-agent
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt     # Linux and Mac: .venv/bin/python
```

Put the DSN of your Sentry project in `SENTRY_DSN`. Without it the agent works and sends nothing.

| Command | What it does |
|---|---|
| `python evaluate.py 1-first` | asks the 14 test questions and checks each answer with SQL |
| `python evaluate.py 1-first 3 7` | only questions 3 and 7 |
| `python converse.py 1-first` | one conversation of three questions |
| `python summary.py` | the saved results as tables, without asking the model |
| `python regrade.py` | checks the saved answers again after a change to the check |
| `python -m pytest` | the tests |

The setups are in [`setups.py`](setups.py): prompt, model, thinking on or off, and the options for Ollama.

| Setup | What the traces of the one before it showed | Change |
|---|---|---|
| `1-first` | | a one-line prompt |
| `2-on-the-card` | nearly all the time is the model | the whole model on the 4 GB graphics card. The laptop got too hot and hibernated, so this one was never finished |
| `3-clear-more` | right answers came with a wrong warning about missing rows | the prompt explains the `more` field |
| `4-calculator` | right numbers from the tool, wrong division by the model | a `calculate` tool |
| `5-no-thinking` | most output tokens are thinking | thinking switched off |
| `6-limit` | one model call ran into the 10-minute timeout | setup 4 with at most 3,000 output tokens a call, and one retry |

## Results

All 14 questions, one run for each setup (`results/*.json`):

| Setup | Right | Wrong question | Output tokens | Output tokens without question 7 | Model calls |
|---|---|---|---|---|---|
| `1-first` | 13 of 14 | 6 | 22,351 | 20,196 | 26 |
| `4-calculator` | 13 of 14 | 7 | 24,495 | 22,708 | 26 |
| `5-no-thinking` | 13 of 14 | 7 | 34,010 | 26,845 | 27 |

In `4-calculator`, the second model call of question 7 ran into the timeout. Its tokens were never reported, so compare the column without question 7.

The three hard questions again (`results/extra_runs.jsonl`):

| Setup | Question | Right | Calls cut at the limit |
|---|---|---|---|
| `1-first` | 6 | 0 of 3 | no limit |
| `6-limit` | 4 | 3 of 3 | 0 |
| `6-limit` | 6 | 3 of 3 | 0 |
| `6-limit` | 7 | 3 of 3 | 1, and the second try was right |

- **Question 6** needs a division. Without the calculator it was wrong in all five runs: the full one, a run that stopped after question 11 (`1-first.part`) and the three above. With the calculator in use it was right in all four.
- **Don't compare the seconds** of `5-no-thinking` and the extra runs with the others. The laptop paused those runs whenever the graphics card reached 74 °C, and the pauses are included.
- These are few runs of a small model. The same setup can give a different result next time.

## Before you use this with real customers

The questions, the answers and the tool results are sent to Sentry. That is fine here, because the shop is made up. For real data, set `SENTRY_TEXT=off`: the texts stay on your computer, and tokens, times and errors still arrive. A test checks this.

Sentry's own setting (`data_collection`) is not enough here. It covers Sentry's integrations, not spans that you write by hand.
