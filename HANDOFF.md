# Handoff: document agent work in progress

Branch `rag-eval-wip` (same commits as the local `feature/document-agent`). The goal is to
turn ragjudge into a "document AI agent with proof": take messy scanned or fax-like PDFs,
extract structured fields with evidence, flag duplicates, and require human approval before
anything is written downstream. Every number must be measured.

Status on 2026-12-12: steps 0 and 1 are partly done; steps 2 to 11 have not started.

## What's done

| Area | State |
|---|---|
| Repo after the move | Valid git repo. The editable install pointed at the old path (`Projects/play/...`). Reinstalled with `uv pip install -p .venv/bin/python -e ".[dev]"`. |
| CPU-only torch | The venv had a CUDA build (`2.15.0+cu132`, 5.8 GB venv). Replaced with `torch==2.15.0+cpu` and removed the `nvidia-*` wheels (venv is now 2.4 GB). |
| Existing tests | 30 / 30 pass, ruff clean. |
| Earlier uncommitted changes | Committed as-is in `6ff30b4` (generic heading detection, rare-term on-topic check). |
| Backend selection (`backends.py`, `llm.py`, `config.py`) | Priority order self-hosted VLM → Llama API → OpenRouter → offline (`RAGJUDGE_BACKEND_ORDER`). Each backend gets one tiny JSON request (vision: read a number from an image). Records model, prices, skip reasons. OpenRouter: cheapest suitable model from its models API, free first, hard cap $0.50 / $1.50 per 1M tokens, switches model on persistent 429, run budget $2 capped at the key's remaining credit. The client now tracks token usage and cost and honours `Retry-After`. Tried live, but **no unit tests yet**. |
| Schemas (`schemas.py`) | Pydantic models for clinic referral, RFQ (with line items), insurance claim; field kinds for normalising; PII field list; duplicate key fields. |
| Generator (`synth.py`) | Faker values, 3 to 4 layouts per type, printed and handwriting fonts (pinned by SHA-256, fetched to `data/fonts/`), blank optional fields, distractors (fax header, phone numbers, stamps), Augraphy degradation at clean / office / fax, exact and near duplicates, dev/test split by duplicate group, small sample writer. **Smoke-tested only** (10 per type: 30 docs in 22 s). The full 60-per-type set has not been generated. |

### What the health checks found (2026-12-12)

| Backend | Result |
|---|---|
| Self-hosted VLM | not configured (`RAGJUDGE_LOCAL_VLM_URL` unset) |
| Llama API | chat: HTTP 403 "The requested model is not available for your application"; `/models`: HTTP 402 billing issue on the Meta team. **Not usable until billing is fixed.** |
| OpenRouter, text | `nvidia/nemotron-3.5-super-vl:free` (answers), `google/gemma-4-26b-a4b-it:free` (judge). Both $0. |
| OpenRouter, vision | Free image models were rate-limited or returned no JSON; the cheapest that passed was `google/gemma-4-26b-a4b-it:tee` at $0.032 / $0.117 per 1M tokens. |
| OpenRouter key | Hard limit $0.50 with **$0.4477 left**; not free tier; 1,000 free-model requests per day. The effective run budget is therefore $0.45, not $2. |

The cheapest model changes from day to day because the pick runs live; the result above was
one run. Before these numbers, the probe allowed only 60 tokens, so some reasoning models
"returned no JSON". It now allows 400; rerun the check to see whether the pick changes.

### Environment facts

* No GPU, no sudo (so no apt Tesseract; the plan uses docTR on CPU).
* Docker Desktop is installed on Windows, but its engine isn't running and WSL integration is
  off. `docker` isn't on PATH in WSL. Step 10 needs Docker Desktop started with WSL
  integration enabled.
* Installed in the venv but **not yet in `pyproject.toml`** (no code uses them yet):
  `pypdfium2==5.15.2`, `python-doctr==1.2.0`, `rapidfuzz==3.14.7`,
  `presidio-analyzer==2.2.366` (pulls in spaCy). Installing them downgraded numpy 2.5.5 →
  2.4.6 (numba constraint).
* Augraphy 8.2.6 quirks: `BadPhotoCopy` raises AssertionError, `DirtyRollers` takes ~16 s
  per page, `Geometric` takes whole-degree rotation only (office skew uses OpenCV instead).

## What's left

Original brief order; nothing below exists yet unless noted.

0. **Baseline** – write `PLAN.md` (≤1 page: plan, backend findings above, risks, "Decisions").
1. **Dataset** – generate the full set (`per_type=60`, seed 7: ~180 docs, ~90 MB, gitignored),
   look through a few pages per level, commit the ~15-doc sample (watch size: ~0.5 MB/doc;
   consider lower JPEG quality), add a `gen-data` CLI command + `make gen-data`, an optional
   CORD/FUNSD fetch script and `docs/DATASETS.md`. Near-duplicates with typos need
   `per_type >= 20`.
2. **Ingestion** – per-page text-layer check, pypdfium2 render, docTR OCR with word boxes,
   OCR cache in `data/cache/`, and Q&A indexing/highlighting on scanned pages.
3. **Extraction** – document-type classifier; rules extractor (offline) and VLM extractor
   through the selected backend; Pydantic validation with capped repair retries; per-field
   value / confidence / page / evidence; verification against OCR (date, ID and amount
   normalisation, fuzzy match, NPI checksum); verified / unverified / missing.
4. **Duplicates** – perceptual hash + normalised key hash (exact), rapidfuzz on key fields
   (near), thresholds tuned on dev only.
5. **Approval queue** – SQLite queue, approve / edit-then-approve / reject, diffs, append-only
   audit log, idempotent outbox to a mock EMR/ERP sink, pause switch, kill-and-restart test.
6. **Privacy** – Presidio + regex logging filter; test that no ground-truth PII reaches logs.
7. **UI/API** – extract view with page boxes, duplicate panel, queue and audit tabs, backend
   in header; new endpoints; README API table.
8. **Benchmarks** – `ragjudge bench-extract` (+ EXTRACT_BENCHMARK.md/json, CI regression set)
   and the LLM rows of `ragjudge bench` via OpenRouter within budget.
9. **Tests/CI** – unit tests for all new modules incl. mocked backend selection (self-hosted
   skipped, Llama → OpenRouter fallthrough, cheapest pick / free preference / 429 skip / price
   cap, budget stop), integration test, CI workflow with the offline regression bench.
10. **HF Space** – Dockerfile on port 7860, `docs/DEPLOY_HF_SPACE.md`, local build and run.
11. **Docs** – README update, `.env.example` (names only, incl. `OPEN_ROUTER_KEY`,
    `RAGJUDGE_LOCAL_VLM_*`, `RAGJUDGE_BACKEND_ORDER`), `docs/GPU_BACKEND.md`,
    `docs/LOOM_SCRIPT.md`, Playwright screenshots.

## How to run the baselines

The benchmark questions are about the motor policy booklet. `data/corpus/` currently holds
a different PDF (an English Quran translation uploaded through the UI; the upload moved the
booklet to `data/corpus.bak/`). Point the benchmark at a copy of the booklet with its own
index and report folders, so neither `data/corpus/` nor `reports/` is touched:

```bash
mkdir -p /tmp/bl/motor && cp data/corpus.bak/motor-policy-booklet.pdf /tmp/bl/motor/
RAGJUDGE_CORPUS_DIR=/tmp/bl/motor RAGJUDGE_INDEX_DIR=/tmp/bl/idx \
RAGJUDGE_REPORTS_DIR=/tmp/bl/reports .venv/bin/python -m ragjudge.cli bench --offline
cat /tmp/bl/reports/BENCHMARK.md
```

To compare against the code before this work, check out the previous commit in a separate
worktree and put its `src` first on the path:

```bash
git worktree add --detach /tmp/bl/head b92a0ea
cd /tmp/bl/head && PYTHONPATH=/tmp/bl/head/src RAGJUDGE_CORPUS_DIR=/tmp/bl/motor \
  RAGJUDGE_INDEX_DIR=/tmp/bl/idx_head RAGJUDGE_REPORTS_DIR=/tmp/bl/rep_head \
  RAGJUDGE_BENCHMARK_DIR=$OLDPWD/data/benchmark \
  $OLDPWD/.venv/bin/python -m ragjudge.cli bench --offline
```

A run takes about 12 minutes alone on this CPU (about 25 when two run at once).

### Baseline results

Run 2026-12-12, offline mode (no LLM), motor policy booklet, 156 chunks. Full reports:
`reports/baseline/head-b92a0ea.json` (code before this work) and
`reports/baseline/wip-6ff30b4.json` (with the heading/rare-term commit).

| Metric | README (2026-12-08) | HEAD `b92a0ea` | With `6ff30b4` |
|---|---|---|---|
| Hit@1 / Hit@3 (hybrid + re-rank) | 94.2% / 100% | 94.2% / 100% | 94.2% / 100% |
| MRR@5 | 0.968 | 0.968 | 0.968 |
| Answer accuracy (key facts) | 82.7% | 82.7% | 82.7% |
| Correctness (NLI) | 58.5% | 58.5% | 58.5% |
| Faithfulness | 100% | 100% | 100% |
| Cites the right page | 94.2% | 94.2% | 94.2% |
| Out-of-scope refused / wrongly refused | 40.0% / 0.0% | 40.0% / 0.0% | 40.0% / 0.0% |
| Judge (NLI claim-level): balanced acc. / caught / κ | 88.4% / 89.3% / 0.768 | 88.4% / 89.3% / 0.768 | 88.4% / 89.3% / 0.768 |
| Latency p50 | 8,389 ms | 16,626 ms | 16,748 ms |

Every quality metric is identical, so the committed changes don't regress the benchmark.
The higher latency is not a code change: both runs went at the same time on the same CPU
(with the generator smoke test for part of it). Rerun one alone if you need latency numbers.
The LLM judge rows are still missing; they need step 8 (OpenRouter run within budget).

## How to run the backend health checks

There is no `make backends` target yet. Until then:

```bash
.venv/bin/python - <<'EOF'
import json
from ragjudge.config import get_settings
from ragjudge.backends import Backends
b = Backends(get_settings())
for purpose in ("text", "vision"):
    d = b.resolve(purpose).to_dict()
    print(purpose, json.dumps({k: d[k] for k in
          ("backend", "model", "judge_model", "prices_per_1m", "skipped", "tried", "budget")},
          indent=1))
EOF
```

It reads `LLAMA_API_KEY` and `OPEN_ROUTER_KEY` (or `OPENROUTER_API_KEY`) from `.env` and never
prints them. Each OpenRouter run costs a fraction of a cent at most (probes are tiny) and
counts against the free-model daily quota. Error messages are stripped of URLs, because the
Meta billing message embeds a team id.

## Smoke test for the generator

```bash
.venv/bin/python -c "
from pathlib import Path
from ragjudge.synth import build_dataset
print(build_dataset(Path('/tmp/smoke'), Path('data/fonts'), per_type=10, seed=7, workers=6))"
```

Fonts download on first use (about 1.4 MB, verified by SHA-256).
