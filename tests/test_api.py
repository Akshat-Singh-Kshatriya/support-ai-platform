import hashlib
import hmac
import json

import pytest
from fastapi.testclient import TestClient

from app import api
from app.db import connect

client = TestClient(api.app)


@pytest.fixture
def ran(monkeypatch):
    calls = []
    monkeypatch.setattr(api, "handle_ticket", lambda *a: calls.append(a))
    return calls


def send(payload, event="issues", delivery="d1", secret="test-secret"):
    raw = json.dumps(payload).encode()
    sig = "sha256=" + hmac.new(secret.encode(), raw, hashlib.sha256).hexdigest()
    return client.post("/webhooks/github", content=raw, headers={
        "X-Hub-Signature-256": sig, "X-GitHub-Event": event, "X-GitHub-Delivery": delivery})


ISSUE = {"action": "opened", "issue": {"title": "Side bar", "body": None}}


def test_webhook_runs_the_agent_once_per_delivery(ran):
    assert send(ISSUE).json() == {"status": "accepted"}
    assert send(ISSUE).json() == {"status": "already received"}
    assert ran == [("Side bar", "", "webhook")]


def test_webhook_rejects_a_wrong_signature(ran):
    assert send(ISSUE, secret="wrong").status_code == 401
    assert client.post("/webhooks/github", json=ISSUE).status_code == 401
    assert ran == []


def test_webhook_ignores_other_events(ran):
    assert send({"action": "closed", "issue": {}}).json() == {"status": "ignored"}
    assert send({}, event="push").json() == {"status": "ignored"}
    assert ran == []


def test_an_action_can_be_decided_only_once():
    with connect() as db:
        run = db.execute("INSERT INTO runs (source,title,body,backend,model,prompt_version) "
                         "VALUES ('api','t','b','x','x','v1') RETURNING id").fetchone()["id"]
        a = db.execute("INSERT INTO actions (run_id,kind,payload) VALUES (%s,'escalate','{}') RETURNING id",
                       (run,)).fetchone()["id"]
    assert client.get("/actions").json()[0]["title"] == "t"
    assert client.post(f"/actions/{a}/approve").json()["status"] == "approved"
    assert client.post(f"/actions/{a}/reject").status_code == 409


def test_input_checks():
    assert client.get("/health").json() == {"ok": True, "tickets": 2}
    assert client.get("/search", params={"query": " "}).status_code == 422
    assert client.post("/tickets", json={"title": "x"}).status_code == 422
    assert client.get("/runs/999").status_code == 404
