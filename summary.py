"""Prints the saved results as Markdown tables: full runs, then single questions that were asked again. Asks the model nothing.

Usage: python summary.py
"""

import json
from collections import defaultdict
from pathlib import Path

RESULTS = Path(__file__).resolve().parent / "results"


def main() -> None:
    print("| Setup | Right | Wrong questions | Minutes | Output tokens | Model calls |\n|---|---|---|---|---|---|")
    for file in sorted(RESULTS.glob("*.json")):
        run = json.loads(file.read_text(encoding="utf-8"))
        rows, total = run["rows"], run["total"]
        wrong = [str(r["question"]) for r in rows if not r["passed"]]
        print(f"| `{run['setup']}` | {len(rows) - len(wrong)} of {len(rows)} | {', '.join(wrong) or 'none'} "
              f"| {total['seconds'] / 60:.0f} | {total['output_tokens']:,} | {total['steps']} |")

    extra = RESULTS / "extra_runs.jsonl"
    if not extra.exists():
        return
    runs = defaultdict(list)
    for line in extra.read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        runs[row["setup"], row["question"]].append(row)
    print("\n| Setup | Question | Right | Seconds, each run | Calls cut at the limit |\n|---|---|---|---|---|")
    for (setup, question), rows in sorted(runs.items()):
        print(f"| `{setup}` | {question} | {sum(r['passed'] for r in rows)} of {len(rows)} "
              f"| {', '.join(str(round(r['seconds'])) for r in rows)} | {sum(r['cut_off'] for r in rows)} |")


if __name__ == "__main__":
    main()
