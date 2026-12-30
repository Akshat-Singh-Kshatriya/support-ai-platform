"""Try the agent on a few validation tickets while changing the prompt.
Keeps evals/cases.jsonl for the final comparison only. Usage: try_agent.py [count] [version]
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.agent import PROMPT_VERSION, handle_ticket
from app.db import connect

n = int(sys.argv[1]) if len(sys.argv) > 1 else 10
version = sys.argv[2] if len(sys.argv) > 2 else PROMPT_VERSION
PICK = """(SELECT id, title, body, created_at, duplicate_of FROM tickets t WHERE split='val' AND length(body) > 80
 AND {} ORDER BY md5(id::text) LIMIT %s)"""
NEW = "NOT is_duplicate AND type IS NOT NULL AND NOT EXISTS (SELECT 1 FROM tickets d WHERE d.duplicate_of=t.id)"
with connect() as db:
    rows = db.execute(PICK.format("duplicate_of IS NOT NULL") + " UNION ALL " + PICK.format(NEW), (n // 2, n - n // 2)).fetchall()
right = 0
for r in rows:
    out = handle_ticket(r["title"], r["body"][:1200], "eval", before=r["id"], version=version, asof=r["created_at"])
    d = out["decision"] or {}
    ok = bool(d) and d["duplicate_of"] == r["duplicate_of"]
    right += ok
    print("OK  " if ok else "MISS", "want", r["duplicate_of"], "got", d.get("duplicate_of"), "fallback" if d.get("fallback") else "",
          f"{out['latency_ms']} ms", out["error"] or "", "|", r["title"][:60], "|", d.get("reply", "")[:200], flush=True)
print(f"{right}/{len(rows)} correct")
