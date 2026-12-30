from functools import partial

from app import agent
from app.agent import MAX_STEPS
from app.db import connect

handle_ticket = partial(agent.handle_ticket, version="v1")
handle_v2 = partial(agent.handle_ticket, version="v2")

SEARCH = [("search_tickets", {"query": "side bar"})]


def submit(action="link_duplicate", dup=100, reply="Thanks, this looks like ticket 100."):
    return [("submit_decision", {"action": action, "duplicate_of": dup, "reply": reply})]


def test_links_a_ticket_it_found_and_waits_for_a_person(fake_llm):
    out = handle_ticket("Side bar", "", llm=fake_llm(SEARCH, submit()))
    assert out["decision"]["duplicate_of"] == 100
    with connect() as db:
        assert db.execute("SELECT status FROM actions").fetchone()["status"] == "pending"
        run = db.execute("SELECT * FROM runs").fetchone()
        assert run["status"] == "done" and run["input_tokens"] == 20
        assert [s["name"] for s in db.execute("SELECT name FROM spans ORDER BY step")] == \
            ["fake", "search_tickets", "fake", "submit_decision"]


def test_cannot_link_a_ticket_the_tools_never_returned(fake_llm):
    llm = fake_llm(SEARCH, submit(dup=200), submit("escalate", None, "A person will review this."))
    out = handle_ticket("x", "", llm=llm)
    assert "must be a ticket id returned by a tool" in llm.received[1][0]
    assert out["decision"]["action"] == "escalate" and out["decision"]["duplicate_of"] is None


def test_cannot_read_tickets_newer_than_the_query(fake_llm):
    llm = fake_llm([("get_ticket", {"id": 200})], submit(dup=200))
    out = handle_ticket("x", "", before=150, llm=llm)
    assert "no such ticket" in llm.received[0][0]
    assert out["decision"]["duplicate_of"] is None


def test_bad_tool_input_is_reported_to_the_model(fake_llm):
    llm = fake_llm([("get_ticket", {"id": "abc"}), ("search_tickets", {}), ("rm_rf", {})], submit("escalate", None))
    handle_ticket("x", "", llm=llm)
    assert ["no such ticket" in llm.received[0][0], "query is required" in llm.received[0][1],
            "unknown tool" in llm.received[0][2]] == [True] * 3


def test_hands_over_to_a_person_when_it_never_decides(fake_llm):
    out = handle_ticket("x", "", llm=fake_llm(*[SEARCH] * (MAX_STEPS + 2)))
    assert out["decision"]["fallback"] and out["decision"]["action"] == "escalate"


def test_llm_failure_is_saved_and_creates_no_action(fake_llm):
    out = handle_ticket("x", "", llm=fake_llm(SEARCH, RuntimeError("model is down")))
    assert "model is down" in out["error"] and out["action_id"] is None
    with connect() as db:
        assert db.execute("SELECT status FROM runs").fetchone()["status"] == "failed"
        assert db.execute("SELECT count(*) n FROM spans").fetchone()["n"] == 2


def test_v2_links_the_strong_match_without_searching(fake_llm):
    out = handle_v2("Side bar", "", llm=fake_llm(submit()))
    assert out["decision"]["duplicate_of"] == 100


def test_v2_refuses_a_weak_match_even_if_the_llm_insists(fake_llm):
    llm = fake_llm(submit(dup=200), submit(dup=200), submit("escalate", None, "A person will review this."))
    out = handle_v2("Terminal", "", llm=llm)
    assert "not a strong enough match" in llm.received[0][0]
    assert out["decision"]["action"] == "escalate"
    assert out["decision"]["possible_matches"] == [100, 200]


def test_v2_escalates_when_nothing_is_close(fake_llm, monkeypatch):
    monkeypatch.setattr(agent, "candidates", lambda *a: [])
    out = handle_v2("Brand new", "", llm=fake_llm(submit("escalate", None, "A person will review this.")))
    assert out["decision"]["possible_matches"] == [] and not out["error"]
