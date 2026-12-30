"""LLM judge: marks replies pass or fail. Usage: python evals/judge.py [--limit 30]

Do not trust it until it agrees with you. Label the same replies in the dashboard;
the dashboard then shows the agreement (Cohen's kappa).
"""
import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.db import connect
from app.llm import get_llm

RUBRIC = """You check replies written by a support assistant. A reply passes only if all are true:
1. It is polite and about the reporter's problem.
2. It says the same thing as the decision (links the given ticket, or says a person will review it).
3. It does not promise a fix, a date or a refund.
Answer with one line: PASS or FAIL, then a short reason."""


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--limit", type=int, default=30)
    a = p.parse_args()
    with connect() as db:
        rows = db.execute("""SELECT id, title, decision FROM runs r WHERE decision IS NOT NULL AND NOT EXISTS
            (SELECT 1 FROM reply_labels l WHERE l.run_id=r.id AND l.labeller='llm-judge')
            ORDER BY id DESC LIMIT %s""", (a.limit,)).fetchall()
    for r in rows:
        d = r["decision"]
        text = get_llm().start(RUBRIC, f"Ticket: {r['title']}\nDecision: {d['action']} {d['duplicate_of'] or ''}\n"
                                       f"Reply: {d['reply']}", []).text
        m = re.search(r"\b(PASS|FAIL)\b", text)
        if not m:
            print(r["id"], "unclear answer, skipped")
            continue
        with connect() as db:
            db.execute("INSERT INTO reply_labels (run_id, labeller, passed, reason) VALUES (%s,'llm-judge',%s,%s)",
                       (r["id"], m[1] == "PASS", text[:300]))
        print(r["id"], text[:100])


if __name__ == "__main__":
    main()
