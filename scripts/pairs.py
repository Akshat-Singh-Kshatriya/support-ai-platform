"""Shared data loading for the training scripts."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.db import connect
from app.search import encode, ticket_text


def load():
    """Return texts by id, searchable ids (sorted), and (query, original) pairs per split."""
    with connect() as db:
        rows = db.execute("SELECT * FROM tickets ORDER BY id").fetchall()
    text = {r["id"]: ticket_text(r["title"], r["body"]) for r in rows}
    corpus = np.array([r["id"] for r in rows if not r["is_duplicate"]])
    pairs = {s: [(r["id"], r["duplicate_of"]) for r in rows if r["split"] == s and r["duplicate_of"]]
             for s in ("train", "val", "test")}
    # Originals that appear in val or test are kept out of training, so scores measure
    # new problems and not remembered ones.
    held_out = {o for s in ("val", "test") for _, o in pairs[s]}
    pairs["train"] = [(q, o) for q, o in pairs["train"] if o not in held_out]
    return text, corpus, pairs


def rank(model, text, corpus, pairs, k=20):
    """Top-k searchable ids for each query, limited to tickets older than the query."""
    c = encode(model, [text[i] for i in corpus])
    q = encode(model, [text[i] for i, _ in pairs])
    sims = q @ c.T
    sims[corpus[None, :] >= np.array([i for i, _ in pairs])[:, None]] = -np.inf
    top = np.argpartition(-sims, k, axis=1)[:, :k]
    order = np.take_along_axis(-sims, top, 1).argsort(1)
    return corpus[np.take_along_axis(top, order, 1)]


def recall(top, pairs, k) -> float:
    return float(np.mean([o in t[:k] for t, (_, o) in zip(top, pairs)]))
