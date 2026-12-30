"""Load data/issues.jsonl into PostgreSQL and split it by time."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.db import ROOT, connect


def root_of(i: int, parent: dict[int, int]) -> int:
    """Follow duplicate -> original links to the first report."""
    seen = {i}
    while (p := parent.get(i)) and p not in seen:
        seen.add(p)
        i = p
    return i


def main() -> None:
    rows = [json.loads(line) for line in open(ROOT / "data" / "issues.jsonl", encoding="utf8")]
    rows = [r for r in rows if r["title"]]
    ids = {r["id"] for r in rows}
    parent = {r["id"]: r["duplicate_of"] for r in rows if r["duplicate_of"] in ids}
    roots = {i: root_of(i, parent) for i in parent}
    originals = set(roots.values())
    pairs = sorted((r["created_at"], r["id"]) for r in rows if roots.get(r["id"], r["id"]) < r["id"])
    val_from, test_from = pairs[int(len(pairs) * .8)][0], pairs[int(len(pairs) * .9)][0]
    with connect() as db:
        db.execute("TRUNCATE tickets")
        with db.cursor() as cur, cur.copy(
                "COPY tickets (id,title,body,type,created_at,is_duplicate,duplicate_of,split) FROM STDIN") as copy:
            for r in rows:
                root = roots.get(r["id"])
                # An "original" stays searchable even if it was later marked duplicate itself.
                dup = (r["is_duplicate"] or root is not None) and r["id"] not in originals
                split = "test" if r["created_at"] >= test_from else "val" if r["created_at"] >= val_from else "train"
                copy.write_row((r["id"], r["title"], r["body"], r["type"], r["created_at"], dup,
                                root if dup and root and root < r["id"] else None, split))
        for s in db.execute("SELECT split, count(*) n, count(duplicate_of) pairs, "
                            "count(*) FILTER (WHERE NOT is_duplicate) searchable, "
                            "min(created_at)::date first FROM tickets GROUP BY 1 ORDER BY 5"):
            print(s)


if __name__ == "__main__":
    main()
