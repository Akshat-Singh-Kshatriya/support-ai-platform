"""Compute embeddings for every ticket. Usage: embed_tickets.py base|tuned"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.db import connect
from app.search import embed, ticket_text


def main(which: str) -> None:
    col = {"base": "emb_base", "tuned": "emb_tuned"}[which]
    with connect() as db:
        rows = db.execute("SELECT id, title, body FROM tickets ORDER BY id").fetchall()
        vecs = embed([ticket_text(r["title"], r["body"]) for r in rows], tuned=which == "tuned")
        db.execute("CREATE TEMP TABLE e (id integer, v vector(384)) ON COMMIT DROP")
        with db.cursor() as cur, cur.copy("COPY e FROM STDIN WITH (FORMAT BINARY)") as copy:
            copy.set_types(["int4", "vector"])
            for r, v in zip(rows, vecs):
                copy.write_row((r["id"], v))
        db.execute(f"UPDATE tickets t SET {col} = e.v FROM e WHERE e.id = t.id")
    print(f"embedded {len(rows)} tickets into {col}")


if __name__ == "__main__":
    main(sys.argv[1])
