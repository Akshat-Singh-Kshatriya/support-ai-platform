"""Tests use their own database and a scripted LLM, so they need no GPU and no real data."""
import os
import sys
from pathlib import Path

import psycopg
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["WEBHOOK_SECRET"] = "test-secret"

if url := os.getenv("TEST_DATABASE_URL"):
    os.environ["DATABASE_URL"] = url
else:
    os.environ.pop("DATABASE_URL", None)
    import pixeltable_pgserver
    server = pixeltable_pgserver.get_server(ROOT / "pgdata", cleanup_mode=None)
    with psycopg.connect(server.get_uri(), autocommit=True) as c:
        if not c.execute("SELECT 1 FROM pg_database WHERE datname='support_test'").fetchone():
            c.execute("CREATE DATABASE support_test")
    os.environ["DATABASE_URL"] = server.get_uri("support_test")

from app import agent
from app.db import connect, database_url
from app.llm import Call, Step


@pytest.fixture(autouse=True)
def clean_db(monkeypatch):
    assert "test" in database_url()  # never wipe the real data
    with connect() as db:
        db.execute("TRUNCATE tickets, runs, actions, spans, webhook_events, eval_runs, eval_results, reply_labels")
        db.execute("INSERT INTO tickets (id,title,body,type,created_at,split) VALUES "
                   "(100,'Side bar width resets','Toggle with Ctrl+B','bug','2025-01-01','train'),"
                   "(200,'Terminal font is tiny','GPU acceleration','bug','2025-02-01','train')")
    hit = {"id": 100, "title": "Side bar width resets", "body": "Toggle with Ctrl+B", "type": "bug", "similarity": .9}
    monkeypatch.setattr(agent, "search", lambda q, k=5, before=2**31: [hit] if before > 100 else [])
    monkeypatch.setattr(agent, "threshold", lambda: .5)
    monkeypatch.setattr(agent, "candidates", lambda *a: [{**hit, "confidence": .9}, {
        "id": 200, "title": "Terminal font is tiny", "body": "GPU acceleration", "confidence": .1}])
    monkeypatch.setattr(agent, "predict_type", lambda t, b: {"label": "bug", "confidence": .9})


class FakeLLM:
    """Plays back a fixed list of tool calls."""
    model = "fake"

    def __init__(self, *turns):
        self.turns, self.received = list(turns), []

    def _next(self):
        turn = self.turns.pop(0) if self.turns else []
        if isinstance(turn, Exception):
            raise turn
        return Step("", [Call(f"c{i}", n, a) for i, (n, a) in enumerate(turn)], 10, 5)

    def start(self, system, user, tools):
        return self._next()

    def step(self, results):
        self.received.append([out for _, out in results])
        return self._next()

    def say(self, text):
        return self._next()


@pytest.fixture
def fake_llm():
    return FakeLLM
