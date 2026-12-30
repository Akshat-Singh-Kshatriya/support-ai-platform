"""Bug or feature request? Compare a TF-IDF baseline with our embeddings."""
import json

import joblib
import numpy as np
from pairs import connect, ticket_text
from sklearn.dummy import DummyClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import make_pipeline

from app.classifier import PATH
from app.db import ROOT


def main() -> None:
    with connect() as db:
        rows = db.execute("SELECT title, body, type, split, emb_tuned FROM tickets "
                          "WHERE type IS NOT NULL ORDER BY id").fetchall()
    if any(r["emb_tuned"] is None for r in rows):
        raise SystemExit("Run scripts/embed_tickets.py tuned first.")
    train = [r for r in rows if r["split"] == "train"]
    test = [r for r in rows if r["split"] == "test"]
    y, yt = [r["type"] for r in train], [r["type"] for r in test]
    texts = lambda rs: [ticket_text(r["title"], r["body"]) for r in rs]
    vecs = lambda rs: np.stack([r["emb_tuned"].to_numpy() for r in rs])
    lr = lambda: LogisticRegression(max_iter=2000, class_weight="balanced")
    ours = lr().fit(vecs(train), y)
    preds = {
        "always the most common type": DummyClassifier().fit(texts(train), y).predict(texts(test)),
        "TF-IDF + logistic regression": make_pipeline(
            TfidfVectorizer(ngram_range=(1, 2), min_df=3, sublinear_tf=True), lr()).fit(texts(train), y).predict(texts(test)),
        "fine-tuned embeddings + logistic regression": ours.predict(vecs(test)),
    }
    out = {"train": len(train), "test": len(test), "systems": {
        n: {"accuracy": round(accuracy_score(yt, p), 3), "macro_f1": round(f1_score(yt, p, average="macro"), 3)}
        for n, p in preds.items()}}
    joblib.dump(ours, PATH)
    (ROOT / "results" / "classifier.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
