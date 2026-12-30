"""Score every search method on real duplicates. Usage: eval_search.py [val|test]

Recall@k: how often the true original is in the top k results.
MRR: 1 / position of the original, averaged (0 if it is not in the top 10).
"""
import json
import sys
import time

import numpy as np
from pairs import connect, ticket_text

from app import search as S
from app.db import ROOT


def main(split: str) -> None:
    with connect() as db:
        qs = db.execute("SELECT id, title, body, duplicate_of, emb_base, emb_tuned FROM tickets "
                        "WHERE split=%s AND duplicate_of IS NOT NULL ORDER BY id", (split,)).fetchall()
        if db.execute("SELECT 1 FROM tickets WHERE emb_base IS NULL OR emb_tuned IS NULL LIMIT 1").fetchone():
            sys.exit("Some embeddings are missing. Run scripts/embed_tickets.py base and tuned first.")
        kw = lambda q: S.keyword_ids(db, q["title"], 50, q["id"])
        vec = lambda q, tuned: S.vector_ids(db, q["emb_tuned" if tuned else "emb_base"], 50, q["id"], tuned)
        systems = {
            "keyword (PostgreSQL full text)": kw,
            "base embeddings": lambda q: vec(q, False),
            "fine-tuned embeddings": lambda q: vec(q, True),
            "fine-tuned + keyword (hybrid)": lambda q: S.fuse(vec(q, True), kw(q), weights=(1, .3)),
        }
        if S.RERANKER.exists():
            def reranked(q):
                ids = vec(q, True)[:20]
                t = {r["id"]: S.ticket_text(r["title"], r["body"]) for r in
                     db.execute("SELECT id, title, body FROM tickets WHERE id = ANY(%s)", (ids,))}
                s = S.reranker().predict([(ticket_text(q["title"], q["body"]), t[i]) for i in ids],
                                         show_progress_bar=False)
                return [ids[i] for i in np.argsort(-s)]
            reranked(qs[0])  # load the model before timing
            systems["fine-tuned + reranker"] = reranked
        rng, out = np.random.default_rng(0), {}
        for name, fn in systems.items():
            pos, ms = [], []
            for q in qs:
                t = time.perf_counter()
                ids = fn(q)
                ms.append((time.perf_counter() - t) * 1000)
                pos.append(ids.index(q["duplicate_of"]) + 1 if q["duplicate_of"] in ids else 10**6)
            pos = np.array(pos)
            hit5 = pos <= 5
            boot = [hit5[rng.integers(0, len(pos), len(pos))].mean() for _ in range(2000)]
            out[name] = {"recall@1": float((pos == 1).mean()), "recall@5": float(hit5.mean()),
                         "recall@5_95ci": [float(x) for x in np.percentile(boot, [2.5, 97.5])],
                         "recall@10": float((pos <= 10).mean()),
                         "mrr@10": float(np.where(pos <= 10, 1 / pos, 0).mean()),
                         "median_ms": float(np.median(ms))}
            print(f"{name:34s} R@1 {out[name]['recall@1']:.3f}  R@5 {out[name]['recall@5']:.3f} "
                  f"MRR {out[name]['mrr@10']:.3f}  {out[name]['median_ms']:.0f} ms", flush=True)
    (ROOT / "results" / f"search_{split}.json").write_text(json.dumps({"queries": len(qs), "systems": out}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "test")
