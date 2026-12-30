"""Train the model that decides when a search result is really the same problem.

It learns from the validation split, because the embedding model and reranker have already seen the
training split. Scores below use 5-fold cross-validation; the test split is only scored at the end.
"""
import bisect
import json

import joblib
import numpy as np
from pairs import connect, ticket_text
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from app.db import ROOT
from app.matcher import CANDIDATES, FEATURES, PATH, features
from app.search import reranker


def build(rows, split):
    """Feature rows for every duplicate and every new ticket in a split."""
    emb = np.stack([r["emb_tuned"].to_numpy() for r in rows]).astype(np.float32)
    ids = np.array([r["id"] for r in rows])
    pool = np.flatnonzero([not r["is_duplicate"] for r in rows])
    dups_of: dict[int, list[int]] = {}
    for r in rows:  # rows are sorted by id, so each list is sorted too
        if r["duplicate_of"]:
            dups_of.setdefault(r["duplicate_of"], []).append(r["id"])
    qs = [i for i, r in enumerate(rows) if r["split"] == split and
          (r["duplicate_of"] or (not r["is_duplicate"] and r["type"] and r["id"] not in dups_of))]
    sims = emb[qs] @ emb[pool].T
    sims[ids[pool][None] >= ids[qs][:, None]] = -np.inf
    top = np.argsort(-sims, axis=1)[:, :CANDIDATES]
    hits = [[{**{k: rows[pool[j]][k] for k in ("id", "title", "body", "created_at")}, "similarity": float(sims[n, j]),
              "earlier_duplicates": bisect.bisect_left(dups_of.get(int(ids[pool[j]]), []), rows[i]["id"])}
             for j in top[n]] for n, i in enumerate(qs)]
    pairs = [(ticket_text(rows[i]["title"], rows[i]["body"]), ticket_text(h["title"], h["body"]))
             for i, hs in zip(qs, hits) for h in hs]
    rr = np.asarray(reranker().predict(pairs, batch_size=128, show_progress_bar=False), dtype=float).reshape(len(qs), -1)
    x = np.concatenate([features(rows[i]["title"], rows[i]["created_at"], hs, s) for i, hs, s in zip(qs, hits, rr)])
    original = np.array([rows[i]["duplicate_of"] or 0 for i in qs])
    found = np.array([[h["id"] for h in hs] for hs in hits])
    # Tickets about the same original stay in one fold, so no answer leaks between folds.
    group = np.repeat([rows[i]["duplicate_of"] or rows[i]["id"] for i in qs], CANDIDATES)
    return x, (found == original[:, None]), original > 0, group


def outcome(p, right, is_dup, t):
    best = p.argmax(1)
    linked = p.max(1) >= t
    correct = right[np.arange(len(p)), best]
    return {"duplicates_correct": float((linked & correct)[is_dup].mean()), "new_correct": float((~linked)[~is_dup].mean()),
            "links_that_are_right": float(correct[linked].mean()) if linked.any() else 0.0}


def main() -> None:
    with connect() as db:
        rows = db.execute("SELECT id,title,body,type,created_at,is_duplicate,duplicate_of,split,emb_tuned "
                          "FROM tickets ORDER BY id").fetchall()
    x, right, is_dup, group = build(rows, "val")
    grid = np.arange(.05, .95, .01)
    balanced = lambda o: (o["duplicates_correct"] + o["new_correct"]) / 2
    options = {
        "similarity only": make_pipeline(StandardScaler(), LogisticRegression()),
        "logistic regression": make_pipeline(StandardScaler(), LogisticRegression()),
        "gradient boosting": HistGradientBoostingClassifier(max_iter=120, learning_rate=.05, max_leaf_nodes=8,
                                                            min_samples_leaf=40, l2_regularization=1, random_state=0)}
    best = None
    for name, model in options.items():
        cols = x[:, :1] if name == "similarity only" else x
        p = cross_val_predict(model, cols, right.ravel(), groups=group, cv=GroupKFold(5),
                              method="predict_proba")[:, 1].reshape(right.shape)
        t = max(grid, key=lambda t: balanced(outcome(p, right, is_dup, t)))
        o = outcome(p, right, is_dup, t)
        print(f"{name:20s} threshold {t:.2f}  " + "  ".join(f"{k} {v:.3f}" for k, v in o.items()), flush=True)
        if name != "similarity only" and (best is None or balanced(o) > best[0]):
            best = (balanced(o), name, float(t), o)
    _, name, t, val = best
    model = options[name].fit(x, right.ravel())
    joblib.dump({"model": model, "threshold": t}, PATH)
    xt, right_t, dup_t, _ = build(rows, "test")
    test = outcome(model.predict_proba(xt)[:, 1].reshape(right_t.shape), right_t, dup_t, t)
    out = {"model": name, "threshold": t, "features": FEATURES, "validation": val,
           "test": {**test, "duplicates": int(dup_t.sum()), "new": int((~dup_t).sum())}}
    (ROOT / "results" / "matcher.json").write_text(json.dumps(out, indent=1))
    print("test:", json.dumps(out["test"]))


if __name__ == "__main__":
    main()
