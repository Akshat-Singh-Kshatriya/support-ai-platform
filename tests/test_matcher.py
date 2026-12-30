from datetime import datetime, timedelta, timezone

import numpy as np

from app.matcher import FEATURES, _lead, features

NOW = datetime(2026, 1, 1, tzinfo=timezone.utc)


def hit(sim, title, days, dups=0):
    return {"similarity": sim, "title": title, "created_at": NOW - timedelta(days=days), "earlier_duplicates": dups}


def test_lead_compares_with_the_best_other_value():
    assert _lead(np.array([.9, .7, .4])).round(2).tolist() == [.2, -.2, -.5]
    assert _lead(np.array([.9])).tolist() == [0]


def test_features_have_one_row_per_hit_and_no_bad_numbers():
    x = features("Side bar width", NOW, [hit(.9, "Side bar width", 0, 3), hit(.5, "Terminal", 10)], np.array([1., 0.]))
    assert x.shape == (2, len(FEATURES)) and np.isfinite(x).all()
    assert x[0, FEATURES.index("title word overlap")] == 1 and x[1, FEATURES.index("title word overlap")] == 0
