"""Download public VS Code issues from the GitHub API into data/issues.jsonl.

Uses GITHUB_TOKEN, or the GitHub CLI login if that is unset. Read-only.
Finished months are cached in data/raw, so a stopped run can be restarted.
No usernames are requested or saved.
"""
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.text import clean, find_original

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
WORKERS = 10  # well under GitHub's limit of 100 concurrent requests
FIELDS = "number title body createdAt labels(first:15){nodes{name}}"
SEARCH = """query($q:String!,$after:String){search(type:ISSUE,first:50,query:$q,after:$after){
 pageInfo{endCursor hasNextPage} nodes{... on Issue{%s}}}}"""
COMMENTS = " comments(first:8){nodes{body}}"  # slow to load, so only requested for duplicates


def token() -> str:
    return os.getenv("GITHUB_TOKEN") or subprocess.run(
        ["gh", "auth", "token"], capture_output=True, text=True, check=True).stdout.strip()


HEAD = {"Authorization": f"Bearer {token()}"}


def graphql(query: str, variables: dict | None = None) -> dict:
    for attempt in range(6):
        try:
            r = requests.post("https://api.github.com/graphql", headers=HEAD, timeout=60,
                              json={"query": query, "variables": variables or {}})
            if r.ok and r.json().get("data"):
                return r.json()["data"]
            wait = int(r.headers.get("Retry-After", 2 ** attempt))
        except (requests.RequestException, ValueError):
            wait = 2 ** attempt
        time.sleep(min(wait, 60))
    raise RuntimeError("GitHub API kept failing")


def fetch_month(job: tuple[str, str, str, int]) -> list[dict]:
    kind, label, month, pages = job
    path = RAW / f"{kind}-{month}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf8"))
    y, m = map(int, month.split("-"))
    end = f"{y + m // 12}-{m % 12 + 1:02d}-01"
    q = f"repo:microsoft/vscode is:issue label:{label} created:{month}-01..{end}"
    query = SEARCH % (FIELDS + (COMMENTS if kind == "dup" else ""))
    out, after = [], None
    for _ in range(pages):
        s = graphql(query, {"q": q, "after": after})["search"]
        out += [n for n in s["nodes"] if n]
        after = s["pageInfo"]["endCursor"]
        if not s["pageInfo"]["hasNextPage"]:
            break
    path.write_text(json.dumps(out), encoding="utf8")
    return out


def fetch_numbers(numbers: list[int]) -> list[dict]:
    path = RAW / f"orig-{numbers[0]}-{numbers[-1]}-{len(numbers)}.json"
    if path.exists():
        return json.loads(path.read_text(encoding="utf8"))
    body = " ".join(f"i{n}:issueOrPullRequest(number:{n}){{... on Issue{{{FIELDS}}}}}" for n in numbers)
    repo = graphql('{repository(owner:"microsoft",name:"vscode"){%s}}' % body)["repository"]
    out = [v for v in repo.values() if v and v.get("number")]
    path.write_text(json.dumps(out), encoding="utf8")
    return out


def row(n: dict, original: int | None = None, is_dup: bool = False) -> dict:
    labels = [x["name"] for x in n["labels"]["nodes"]]
    kind = next((k for k in ("bug", "feature-request") if k in labels), None)
    return {"id": n["number"], "title": clean(n["title"], 300), "body": clean(n["body"]),
            "created_at": n["createdAt"], "type": kind, "is_duplicate": is_dup, "duplicate_of": original}


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    months = [f"{y}-{m:02d}" for y in range(2022, 2027) for m in range(1, 13)]
    jobs = [("dup", "*duplicate", m, 4) for m in months]
    jobs += [("bug", "bug", m, 2) for m in months]
    jobs += [("feat", "feature-request", m, 2) for m in months]
    issues: dict[int, dict] = {}
    with ThreadPoolExecutor(WORKERS) as pool:
        for i, (job, nodes) in enumerate(zip(jobs, pool.map(fetch_month, jobs)), 1):
            for n in nodes:
                comments = n.get("comments", {}).get("nodes", [])
                orig = find_original([c["body"] for c in comments]) if job[0] == "dup" else None
                if n["number"] not in issues or orig:
                    issues[n["number"]] = row(n, orig if orig != n["number"] else None, job[0] == "dup")
            if i % 20 == 0:
                print(f"{i}/{len(jobs)} months, {len(issues)} issues", flush=True)
        need = sorted({r["duplicate_of"] for r in issues.values() if r["duplicate_of"]} - issues.keys())
        chunks = [need[i:i + 40] for i in range(0, len(need), 40)]
        for nodes in pool.map(fetch_numbers, chunks):
            for n in nodes:
                issues.setdefault(n["number"], row(n))
    for r in issues.values():  # originals that no longer exist cannot be found by search
        if r["duplicate_of"] not in issues:
            r["duplicate_of"] = None
    with open(ROOT / "data" / "issues.jsonl", "w", encoding="utf8") as f:
        for r in sorted(issues.values(), key=lambda r: r["id"]):
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    rows = list(issues.values())
    print(f"saved {len(rows)} issues, {sum(bool(r['duplicate_of']) for r in rows)} duplicate pairs, "
          f"{sum(r['type'] == 'bug' for r in rows)} bugs, "
          f"{sum(r['type'] == 'feature-request' for r in rows)} feature requests")


if __name__ == "__main__":
    main()
