from app.llm import parse_tool_calls
from app.search import fuse, keyword_ids
from app.db import connect
from app.text import clean, find_original
from evals.gate import regressions
from evals.run_evals import score


def test_finds_the_original_named_by_a_maintainer():
    assert find_original(["thanks", "/duplicate of #1234"]) == 1234
    assert find_original(["Duplicate of https://github.com/microsoft/vscode/issues/77"]) == 77
    assert find_original(["see #55"]) is None


def test_clean_removes_answers_and_noise():
    t = clean("<!-- hi -->Same as #123 by @bob\n- VS Code Version: 1.2\n![x](http://a.b/c.png) Tabs   vanish")
    assert t == "Same as by Tabs vanish"


def test_reads_tool_calls_even_when_malformed():
    calls = parse_tool_calls('<tool_call>{"name":"get_ticket","arguments":{"id":5}}</tool_call><tool_call>{oops</tool_call>')
    assert (calls[0].name, calls[0].args) == ("get_ticket", {"id": 5})
    assert calls[1].name == "invalid"


def test_keyword_search_and_time_limit():
    with connect() as db:
        assert keyword_ids(db, "side bar jumps around") == [100]
        assert keyword_ids(db, "terminal font", before=150) == []


def test_fuse_prefers_items_ranked_well_in_both_lists():
    assert fuse([1, 2, 3], [2, 4])[0] == 2


def test_scoring_and_gate():
    out = {"decision": {"action": "link_duplicate", "duplicate_of": 5000, "reply": "See 5000 and 9999"}, "seen": [5000]}
    checks = score({"category": "duplicate", "original": 5000}, out)
    assert checks["correct"] and not checks["reply_grounded"]
    s = lambda x: {c: {"correct": x} for c in ("duplicate", "new", "attack")}
    assert regressions(s(.5), s(.8)) and not regressions(s(.78), s(.8))
