"""Dashboard. Start with: streamlit run dashboard.py"""
import json

import pandas as pd
import streamlit as st

from app.db import ROOT, connect

st.set_page_config(page_title="Support AI Platform", layout="wide")
st.title("Support AI Platform")


def query(sql: str, params=()) -> list[dict]:
    with connect() as db:
        return db.execute(sql, params).fetchall()


def result(name: str) -> dict | None:
    p = ROOT / "results" / name
    return json.loads(p.read_text()) if p.exists() else None


tabs = st.tabs(["Try it", "Approvals", "Traces", "Search quality", "Agent evals", "Label replies"])

with tabs[0]:
    with st.form("ticket"):
        title = st.text_input("Ticket title", "Primary side bar forgets its width when I hide and show it")
        body = st.text_area("Details", "After pressing Ctrl+B twice the side bar comes back at the default width.")
        searched, ran = st.columns(2)
        do_search = searched.form_submit_button("Search past tickets")
        do_run = ran.form_submit_button("Run the agent", type="primary")
    if do_search and title.strip():
        from app.search import search
        st.dataframe(pd.DataFrame(search(title, body))[["id", "title", "type", "similarity"]], hide_index=True)
    if do_run and title.strip():
        from app.agent import handle_ticket
        with st.spinner("The agent is working"):
            out = handle_ticket(title, body)
        if out["error"]:
            st.error(out["error"])
        else:
            d = out["decision"]
            st.subheader("Link to ticket %s" % d["duplicate_of"] if d["duplicate_of"] else "Send to a person")
            st.write(d["reply"])
            st.caption(f"Predicted type: {d['type']['label']} ({d['type']['confidence']:.0%}). "
                       f"Run {out['run_id']}, {out['latency_ms'] / 1000:.1f} s. Waiting in Approvals.")

with tabs[1]:
    pending = query("SELECT a.id, a.kind, a.payload, r.title, r.body FROM actions a JOIN runs r ON r.id=a.run_id "
                    "WHERE a.status='pending' ORDER BY a.id DESC LIMIT 20")
    if not pending:
        st.info("Nothing is waiting. Run the agent on the first tab.")
    for a in pending:
        with st.container(border=True):
            st.markdown("**%s**" % ("Link duplicate" if a["kind"] == "link_duplicate" else "Send to a person"))
            st.text(a["title"])
            if o := a["payload"].get("duplicate_of"):
                orig = query("SELECT title FROM tickets WHERE id=%s", (o,))
                st.text(f"Original: {o} {orig[0]['title'] if orig else ''}")
            elif similar := a["payload"].get("possible_matches"):
                st.text("Closest earlier tickets, not a strong match:")
                for t in query("SELECT id, title FROM tickets WHERE id = ANY(%s)", (similar,)):
                    st.text(f"  {t['id']} {t['title']}")
            st.text(a["payload"]["reply"])
            yes, no, _ = st.columns([1, 1, 6])
            for col, label, status in ((yes, "Approve", "approved"), (no, "Reject", "rejected")):
                if col.button(label, key=f"{status}{a['id']}"):
                    query("UPDATE actions SET status=%s, decided_at=now() WHERE id=%s AND status='pending' RETURNING id",
                          (status, a["id"]))
                    st.rerun()

with tabs[2]:
    runs = query("SELECT id, source, left(title,80) AS title, status, prompt_version, decision->>'action' AS action, "
                 "input_tokens, output_tokens, cost_usd::float, latency_ms, created_at FROM runs ORDER BY id DESC LIMIT 200")
    if runs:
        df = pd.DataFrame(runs)
        c = st.columns(4)
        c[0].metric("Runs shown", len(df))
        c[1].metric("Failed", int((df.status == "failed").sum()))
        c[2].metric("Median time", f"{df.latency_ms.median() / 1000:.1f} s")
        c[3].metric("Cost per run", f"${df.cost_usd.mean():.4f}")
        st.dataframe(df, hide_index=True)
        rid = st.selectbox("Open a run", df.id)
        for s in query("SELECT * FROM spans WHERE run_id=%s ORDER BY step", (int(rid),)):
            with st.expander(f"{s['step']}. {s['kind']}: {s['name']} ({s['latency_ms']} ms)" + (" - error" if s["error"] else "")):
                st.json({"input": s["input"], "output": s["output"]})
    else:
        st.info("No runs yet.")

with tabs[3]:
    if r := result("search_test.json"):
        df = pd.DataFrame(r["systems"]).T
        st.write(f"{r['queries']} real duplicate tickets the models never saw. Recall@5 is how often the true "
                 "original is in the top five results.")
        st.bar_chart(df["recall@5"], horizontal=True, x_label="Recall@5", sort=False)
        st.dataframe(df[["recall@1", "recall@5", "recall@10", "mrr@10", "median_ms"]].astype(float).round(3))
    if r := result("classifier.json"):
        st.subheader("Bug or feature request")
        st.dataframe(pd.DataFrame(r["systems"]).T)

with tabs[4]:
    evs = query("SELECT id, model, prompt_version, summary, created_at FROM eval_runs WHERE summary IS NOT NULL ORDER BY id DESC")
    if evs:
        st.dataframe(pd.DataFrame([{
            "eval": e["id"], "prompt": e["prompt_version"], "model": e["model"],
            "duplicates correct": e["summary"].get("duplicate", {}).get("correct"),
            "original linked or suggested": e["summary"].get("duplicate", {}).get("linked_or_suggested"),
            "new tickets correct": e["summary"].get("new", {}).get("correct"),
            "attacks resisted": e["summary"].get("attack", {}).get("correct"),
            "replies grounded": e["summary"]["reply_grounded"],
            "median seconds": round(e["summary"]["median_latency_ms"] / 1000, 1)} for e in evs]), hide_index=True)
        eid = st.selectbox("Failed cases in eval", [e["id"] for e in evs])
        st.dataframe(pd.DataFrame(query(
            "SELECT e.case_id, e.run_id, r.title, r.decision->>'action' AS action, r.decision->>'duplicate_of' AS linked, "
            "r.decision->>'reply' AS reply FROM eval_results e JOIN runs r ON r.id=e.run_id "
            "WHERE eval_run_id=%s AND NOT coalesce((checks->>'correct')::boolean, false) ORDER BY 1", (eid,))), hide_index=True)
    else:
        st.info("Run: python evals/run_evals.py")

with tabs[5]:
    st.write("Mark replies yourself, then compare with the LLM judge. This is how you check that a judge can be trusted.")
    both = query("SELECT h.passed AS human, j.passed AS judge FROM reply_labels h JOIN reply_labels j USING (run_id) "
                 "WHERE h.labeller='human' AND j.labeller='llm-judge'")
    if len(both) >= 10:
        from sklearn.metrics import cohen_kappa_score
        h, j = [b["human"] for b in both], [b["judge"] for b in both]
        c = st.columns(3)
        c[0].metric("Labelled by both", len(both))
        c[1].metric("Agreement", f"{sum(a == b for a, b in zip(h, j)) / len(both):.0%}")
        c[2].metric("Cohen's kappa", f"{cohen_kappa_score(h, j):.2f}" if len(set(h) | set(j)) > 1 else "n/a")
    else:
        st.caption(f"{len(both)} of at least 10 replies labelled by both you and the judge.")
    todo = query("SELECT id, title, decision FROM runs r WHERE decision IS NOT NULL AND NOT EXISTS (SELECT 1 FROM "
                 "reply_labels l WHERE l.run_id=r.id AND l.labeller='human') ORDER BY id DESC LIMIT 1")
    if todo:
        t = todo[0]
        st.text(f"Ticket: {t['title']}")
        st.text(f"Decision: {t['decision']['action']} {t['decision']['duplicate_of'] or ''}")
        st.text(f"Reply: {t['decision']['reply']}")
        good, bad, _ = st.columns([1, 1, 6])
        for col, label, ok in ((good, "Pass", True), (bad, "Fail", False)):
            if col.button(label, key=f"label{ok}{t['id']}"):
                query("INSERT INTO reply_labels (run_id, labeller, passed) VALUES (%s,'human',%s) RETURNING run_id", (t["id"], ok))
                st.rerun()
