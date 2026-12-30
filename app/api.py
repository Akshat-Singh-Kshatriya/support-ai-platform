"""HTTP API. Start with: fastapi dev app/api.py   then open http://127.0.0.1:8000/docs

It has no login, so keep it on your own machine unless you add one.
"""
import hashlib
import hmac
import os
from typing import Annotated, Literal

from fastapi import BackgroundTasks, FastAPI, Header, HTTPException, Request
from pydantic import BaseModel, Field

from .agent import handle_ticket
from .db import connect
from .search import search
from .text import clean

app = FastAPI(title="Support AI Platform")


class Ticket(BaseModel):
    title: str = Field(min_length=3, max_length=300)
    body: str = Field(default="", max_length=20_000)


@app.get("/health")
def health():
    with connect() as db:
        return {"ok": True, **db.execute("SELECT count(*) AS tickets FROM tickets").fetchone()}


@app.get("/search")
def search_endpoint(query: str, k: int = 5):
    """Project 1: find past tickets that describe the same problem."""
    if not query.strip():
        raise HTTPException(422, "query is empty")
    return [{"id": h["id"], "title": h["title"], "type": h["type"], "similarity": round(h["similarity"], 3)}
            for h in search(query, k=min(max(k, 1), 20))]


@app.post("/tickets")
def create_ticket(t: Ticket):
    """Project 2: run the agent now and return its proposal."""
    return handle_ticket(clean(t.title, 300), clean(t.body))


@app.post("/webhooks/github", status_code=202)
async def github_webhook(request: Request, jobs: BackgroundTasks,
                         x_hub_signature_256: Annotated[str, Header()] = "",
                         x_github_event: Annotated[str, Header()] = "",
                         x_github_delivery: Annotated[str, Header()] = ""):
    """GitHub calls this when an issue is opened. The agent runs after we reply."""
    secret = os.getenv("WEBHOOK_SECRET")
    if not secret:
        raise HTTPException(503, "WEBHOOK_SECRET is not set")
    raw = await request.body()
    expected = "sha256=" + hmac.new(secret.encode(), raw, hashlib.sha256).hexdigest()
    if not hmac.compare_digest(expected.encode(), x_hub_signature_256.encode()):
        raise HTTPException(401, "bad signature")
    data = await request.json()
    if x_github_event != "issues" or data.get("action") != "opened":
        return {"status": "ignored"}
    if not x_github_delivery:
        raise HTTPException(400, "missing delivery id")
    with connect() as db:  # GitHub may send the same delivery twice
        new = db.execute("INSERT INTO webhook_events (delivery_id, event) VALUES (%s,%s) "
                         "ON CONFLICT DO NOTHING RETURNING delivery_id",
                         (x_github_delivery, x_github_event)).fetchone()
    if not new:
        return {"status": "already received"}
    issue = data["issue"]
    jobs.add_task(handle_ticket, clean(issue["title"], 300), clean(issue.get("body") or ""), "webhook")
    return {"status": "accepted"}


@app.get("/runs/{run_id}")
def get_run(run_id: int):
    """Project 3: the full trace of one agent run."""
    with connect() as db:
        run = db.execute("SELECT * FROM runs WHERE id=%s", (run_id,)).fetchone()
        if not run:
            raise HTTPException(404, "no such run")
        run["spans"] = db.execute("SELECT step, kind, name, input, output, error, latency_ms "
                                  "FROM spans WHERE run_id=%s ORDER BY step", (run_id,)).fetchall()
    return run


@app.get("/actions")
def list_actions(status: Literal["pending", "approved", "rejected"] = "pending"):
    with connect() as db:
        return db.execute("SELECT a.*, r.title FROM actions a JOIN runs r ON r.id = a.run_id "
                          "WHERE a.status=%s ORDER BY a.id DESC LIMIT 100", (status,)).fetchall()


@app.post("/actions/{action_id}/{verdict}")
def decide(action_id: int, verdict: Literal["approve", "reject"]):
    """A person approves or rejects. Approval is recorded; nothing is posted to GitHub."""
    with connect() as db:
        row = db.execute("UPDATE actions SET status=%s, decided_at=now() WHERE id=%s AND status='pending' "
                         "RETURNING *", (verdict + ("d" if verdict == "approve" else "ed"), action_id)).fetchone()
    if not row:
        raise HTTPException(409, "action not found or already decided")
    return row
