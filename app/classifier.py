"""Bug or feature request? Logistic regression on the fine-tuned embeddings."""
from functools import lru_cache

import joblib

from .db import ROOT
from .search import embed, ticket_text

PATH = ROOT / "models" / "type_classifier.joblib"


@lru_cache
def _model():
    return joblib.load(PATH)


def predict_type(title: str, body: str) -> dict:
    model = _model()
    p = model.predict_proba(embed([ticket_text(title, body)]))[0]
    return {"label": str(model.classes_[p.argmax()]), "confidence": round(float(p.max()), 3)}
