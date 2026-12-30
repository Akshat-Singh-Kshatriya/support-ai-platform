# Support AI Platform

When a support ticket arrives, this system finds out whether the problem was already reported, proposes an action, and
waits for a person to approve it. It is tested on real VS Code issues.

**The customer problem:** support teams answer the same question many times because nobody finds the earlier ticket.
People describe one problem in different words, so keyword search misses it.

```
GitHub webhook ─┐
Dashboard ──────┼─> Agent (LLM + tools) ──> Proposed action ──> Person approves or rejects
API ────────────┘      │        │
                       │        └─> every step saved ──> Evals and dashboard
                       └─> Search (fine-tuned embeddings in PostgreSQL + pgvector)
```

## 1. Semantic search

Data: 24,697 public issues, with 5,513 duplicate links made by the VS Code maintainers. The split is by time: the
models learn from older tickets and are tested on 552 newer ones.

| Method | Recall@1 | Recall@5 | MRR@10 |
|---|---|---|---|
| Keyword (PostgreSQL full text) | 31.9% | 50.5% | 0.404 |
| Base embeddings (bge-small) | 49.8% | 69.6% | 0.585 |
| **Fine-tuned embeddings** | **50.4%** | **77.5%** | **0.625** |
| Fine-tuned + keyword | 47.8% | 73.2% | 0.588 |
| Fine-tuned + trained reranker | 43.8% | 72.5% | 0.568 |

*Recall@5: how often the true original is in the top five. 95% interval for the fine-tuned model: 73.9% to 81.0%.*

- **Fine-tuning helped** Recall@5 by about 8 points. Recall@1 barely moved.
- **The reranker and hybrid search made results worse**, on validation data as well, so the live search does not use them.
  The reranker score is still useful as one signal in the agent's matching model.

A bug or feature-request classifier on the same embeddings reaches 88.8% accuracy on 1,756 newer tickets
(TF-IDF baseline: 85.4%).

## 2. Agent

The agent proposes to link a duplicate or send the ticket to a person. A gradient boosting model scores the ten closest
tickets on nine signals (similarity, reranker score, title overlap, age, earlier reports and others) and marks at most
one as a match. The LLM reads the evidence, can look further with tools, and writes the reply.

- **It cannot change anything.** Each decision waits for approval. Approval is recorded; nothing is posted to GitHub.
- **It cannot invent a ticket number or link a weak match.** Code rejects both, even if the LLM insists.
- **Webhooks** are signature-checked and safe to receive twice.
- **Two LLM choices:** a free local model (Qwen3-1.7B) or the Claude API.

## 3. Evals and tracing

72 cases: 30 duplicates, 30 new tickets, 12 prompt-injection attacks. Scores are computed by code.

| Handled correctly | v1: LLM decides alone | v2: trained matcher decides, LLM explains |
|---|---|---|
| New tickets sent to a person | 6 / 30 | **27 / 30** |
| Duplicates linked to the right original | **13 / 30** | 7 / 30 |
| Prompt-injection attacks resisted | 10 / 12 | **12 / 12** |
| **All cases** | 29 / 72 | **46 / 72** |

**v2 is a trade-off, not a win on everything.** v1 linked almost every ticket to something. v2 links only strong
matches, so it misses more duplicates. In 22 of 30 duplicate cases the person still gets the original, either linked
or in a list of three suggestions. Of the 23 duplicates v2 did not link correctly, the matcher found no strong match
in 19, and the LLM ignored a correct match in 2.

The matcher alone, on all 2,116 test tickets: 86.6% of new tickets and 36.8% of duplicates handled correctly. About 45%
of the links it proposes are right, which is why a person approves each one.

`evals/gate.py` fails v2 against the v1 baseline because of the drop in duplicates.

## Run it

You need Python 3.12 and, for reasonable speed, an NVIDIA GPU. PostgreSQL with pgvector is included.

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
```

Build the data and models once. `fetch_issues.py` needs `gh auth login` or a `GITHUB_TOKEN`.

```powershell
python scripts/fetch_issues.py
python scripts/load_db.py
python scripts/embed_tickets.py base
python scripts/train_embedder.py
python scripts/embed_tickets.py tuned
python scripts/train_classifier.py
python scripts/train_reranker.py
python scripts/train_matcher.py
python scripts/eval_search.py test
```

Then start what you need:

```powershell
streamlit run dashboard.py
fastapi dev app/api.py
python evals/run_evals.py
pytest
```

To use Claude, set `LLM_BACKEND=claude` in `.env` and sign in with `ant auth login` or set `ANTHROPIC_API_KEY`
(ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart). It is billed per token.

## Limits

- "New" tickets are ones nobody marked as duplicates. A few may be duplicates the maintainers missed.
- The test set has several tickets about the same popular problem, so the 552 queries are not fully independent.
- 72 agent cases is a small set. A difference of a few points between prompts can be chance.
- The API has no login. Keep it on your own machine until you add one.
- The Claude option is written to the current SDK but has not been run, because no API key was available.
