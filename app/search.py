"""Find similar past tickets by keyword, by meaning, or both.

The live search uses the fine-tuned embeddings alone. On validation data they beat the hybrid
and the reranker, which stay here so scripts/eval_search.py can compare them.
"""
from functools import lru_cache

import numpy as np

from .db import ROOT, connect

BASE_MODEL = "BAAI/bge-small-en-v1.5"
TUNED_MODEL = ROOT / "models" / "embedder"
RERANKER = ROOT / "models" / "reranker"


@lru_cache
def embedder(tuned: bool = True):
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(str(TUNED_MODEL) if tuned else BASE_MODEL)
    model.max_seq_length = 256
    return model


@lru_cache
def reranker():
    from sentence_transformers import CrossEncoder
    return CrossEncoder(str(RERANKER), max_length=320)


def ticket_text(title: str, body: str) -> str:
    return f"{title}\n{body}"


def encode(model, texts: list[str]) -> np.ndarray:
    """Unit-length vectors. Half precision on a GPU: much faster, nearly identical output."""
    import torch
    with torch.autocast("cuda", torch.float16, enabled=torch.cuda.is_available()):
        v = model.encode(texts, batch_size=128, show_progress_bar=False).astype(np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def embed(texts: list[str], tuned: bool = True) -> np.ndarray:
    return encode(embedder(tuned), texts)


# Duplicates are left out of the results so each problem appears once, as its original.
# `before` hides tickets newer than the query, as they would be in real use.
KEYWORD = """
WITH q AS (SELECT replace(plainto_tsquery('english', %(text)s)::text, '&', '|')::tsquery AS q)
SELECT id FROM tickets, q
WHERE tsv @@ q.q AND NOT is_duplicate AND id < %(before)s
ORDER BY ts_rank(tsv, q.q) DESC LIMIT %(k)s"""
VECTOR = """
SELECT id FROM tickets WHERE NOT is_duplicate AND id < %(before)s
ORDER BY {col} <=> %(vec)s LIMIT %(k)s"""


def keyword_ids(db, title: str, k: int = 50, before: int = 2**31 - 1) -> list[int]:
    return [r["id"] for r in db.execute(KEYWORD, {"text": title, "k": k, "before": before})]


def vector_ids(db, vec, k: int = 50, before: int = 2**31 - 1, tuned: bool = True) -> list[int]:
    sql = VECTOR.format(col="emb_tuned" if tuned else "emb_base")
    return [r["id"] for r in db.execute(sql, {"vec": vec, "k": k, "before": before})]


def fuse(*rankings: list[int], weights: tuple[float, ...] | None = None, c: int = 60) -> list[int]:
    """Reciprocal rank fusion: merge rankings using positions, not raw scores."""
    weights = weights or (1.0,) * len(rankings)
    score: dict[int, float] = {}
    for w, ranking in zip(weights, rankings):
        for pos, i in enumerate(ranking):
            score[i] = score.get(i, 0) + w / (c + pos + 1)
    return sorted(score, key=score.get, reverse=True)


def search(title: str, body: str = "", k: int = 5, before: int = 2**31 - 1,
           rerank: bool = False) -> list[dict]:
    """Tickets closest in meaning, best first."""
    vec = embed([ticket_text(title, body)])[0]
    with connect() as db:
        ids = vector_ids(db, vec, 20 if rerank else k, before)
        rows = {r["id"]: r for r in db.execute(
            "SELECT id, title, body, type, 1 - (emb_tuned <=> %s) AS similarity "
            "FROM tickets WHERE id = ANY(%s)", (vec, ids))}
    hits = [rows[i] for i in ids]
    if rerank and hits:
        scores = reranker().predict([(ticket_text(title, body), ticket_text(h["title"], h["body"]))
                                     for h in hits], show_progress_bar=False)
        for h, s in zip(hits, scores):
            h["match"] = float(s)
        hits.sort(key=lambda h: h["match"], reverse=True)
    return hits[:k]
