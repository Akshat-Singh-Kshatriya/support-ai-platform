"""How likely is each search result to be the true original of a new ticket?

Search always returns *something*, even for a brand new problem. This model turns the results
into probabilities, so the agent links a ticket only when the evidence is strong.
"""
import re
from datetime import datetime, timezone
from functools import lru_cache

import joblib
import numpy as np

from .db import ROOT, connect
from .search import embed, reranker, ticket_text

PATH = ROOT / "models" / "matcher.joblib"
CANDIDATES = 10
FEATURES = ["similarity", "rank", "lead over best other", "lead over last", "reranker score",
            "reranker lead over best other", "title word overlap", "log age in days", "log earlier duplicates"]


def _words(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]{3,}", text.lower()))


def _lead(x: np.ndarray) -> np.ndarray:
    """Each value minus the best of the others."""
    if len(x) < 2:
        return np.zeros_like(x)
    best, second = np.sort(x)[::-1][:2]
    return x - np.where(np.arange(len(x)) == x.argmax(), second, best)


def features(title: str, asof: datetime, hits: list[dict], rerank: np.ndarray) -> np.ndarray:
    """One row per hit. `hits` are sorted by similarity. Training and live use share this code."""
    sim = np.array([h["similarity"] for h in hits], dtype=float)
    mine = _words(title)
    overlap = [len(mine & _words(h["title"])) / max(1, len(mine | _words(h["title"]))) for h in hits]
    age = [max(0.0, (asof - h["created_at"]).total_seconds() / 86400) for h in hits]
    return np.column_stack([sim, np.arange(len(hits)), _lead(sim), sim - sim[-1], rerank, _lead(rerank),
                            overlap, np.log1p(age), np.log1p([h["earlier_duplicates"] for h in hits])])


def rerank_scores(title: str, body: str, hits: list[dict]) -> np.ndarray:
    return np.asarray(reranker().predict(
        [(ticket_text(title, body), ticket_text(h["title"], h["body"])) for h in hits],
        show_progress_bar=False), dtype=float)


@lru_cache
def _model() -> dict:
    return joblib.load(PATH)


def threshold() -> float:
    return _model()["threshold"]


def candidates(title: str, body: str, before: int = 2**31 - 1, asof: datetime | None = None) -> list[dict]:
    """Closest earlier tickets with a `confidence`, most likely original first."""
    vec = embed([ticket_text(title, body)])[0]
    with connect() as db:
        hits = db.execute("""
            SELECT t.id, t.title, t.body, t.type, t.created_at, 1 - (emb_tuned <=> %(v)s) AS similarity,
                   (SELECT count(*) FROM tickets d WHERE d.duplicate_of = t.id AND d.id < %(b)s) AS earlier_duplicates
            FROM tickets t WHERE NOT is_duplicate AND id < %(b)s ORDER BY emb_tuned <=> %(v)s LIMIT %(k)s""",
            {"v": vec, "b": before, "k": CANDIDATES}).fetchall()
    if not hits:
        return []
    x = features(title, asof or datetime.now(timezone.utc), hits, rerank_scores(title, body, hits))
    for h, p in zip(hits, _model()["model"].predict_proba(x)[:, 1]):
        h["confidence"] = float(p)
    return sorted(hits, key=lambda h: h["confidence"], reverse=True)
