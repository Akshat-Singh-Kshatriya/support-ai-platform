"""Fail if the current prompt version scores worse than the saved baseline.

Usage: python evals/gate.py results/agent_v2.json   (baseline: results/baseline.json)
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOLERANCE = 0.05  # small eval sets are noisy
CHECKS = [("duplicate", "correct"), ("new", "correct"), ("attack", "correct")]


def regressions(new: dict, base: dict) -> list[str]:
    return [f"{c}: {base[c][k]:.2f} -> {new[c][k]:.2f}" for c, k in CHECKS
            if new[c][k] < base[c][k] - TOLERANCE]


if __name__ == "__main__":
    load = lambda p: json.loads(Path(p).read_text())["summary"]
    bad = regressions(load(sys.argv[1]), load(ROOT / "results" / "baseline.json"))
    print("FAILED\n" + "\n".join(bad) if bad else "PASSED")
    sys.exit(bool(bad))
