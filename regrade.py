"""Checks the saved answers again, after the check itself was corrected. Asks the model nothing.

Usage: python regrade.py
"""

import json
from pathlib import Path

from evaluate import check, questions


def main() -> None:
    asked, _ = questions()
    for file in sorted((Path(__file__).resolve().parent / "results").glob("*.json")):
        saved = json.loads(file.read_text(encoding="utf-8"))
        changed = []
        for row in saved["rows"]:
            text, must, must_not = asked[row["question"] - 1]
            assert text == row["text"], f"{file.name}: question {row['question']} is another question now"
            passed = check(row["answer"], must, must_not)
            if passed != row["passed"]:
                changed.append(f"question {row['question']} is now {'PASS' if passed else 'FAIL'}")
                row["passed"] = passed
        if changed:
            file.write_text(json.dumps(saved, indent=1, ensure_ascii=False), encoding="utf-8")
        print(f"{file.name}: {sum(r['passed'] for r in saved['rows'])} of {len(saved['rows'])} passed. {', '.join(changed) or 'No change.'}")


if __name__ == "__main__":
    main()
