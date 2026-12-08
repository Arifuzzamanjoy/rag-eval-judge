# ragjudge

**Ask questions about a long document and get short answers that come with proof, or a clear
warning when the proof isn't there.**

Document chatbots have one big weakness: now and then they make something up and say it
with total confidence. In insurance, legal or medical documents that's the one thing you can't
afford. ragjudge answers from the document and then grades its own answer, statement by
statement, before you see it. Each statement is marked as backed or not backed, and you can
click through to the highlighted sentence on the original page.

The demo uses a real 44-page UK car insurance policy booklet, but you can drop in any PDF.

![Asking the policy booklet a question: the answer, the per-statement check, and the source page with the supporting text highlighted](docs/ask.jpg)

```
$ ragjudge ask "Is the cost of draining the wrong fuel covered?"

We won't cover the cost of draining, flushing or replacing the fuel if the wrong fuel
is put in your car. [1]

[GROUNDED] The statement in this answer is backed by the document.
  ✔ We won't cover the cost of draining, flushing or replacing the fuel ...  (support 1.00)

Sources: page 18
```

---

## Results at a glance

Measured on the policy booklet with questions I wrote and checked by hand against the
document (no generated test data). Full report: [reports/BENCHMARK.md](reports/BENCHMARK.md).

| What we measured | Result |
|---|---|
| Search puts the right page first (Hit@1) | **94.2%** |
| Right page within the top 3 | **100%** |
| Answers containing every required fact (52 questions) | **82.7%** |
| Answer statements backed by the document (verbatim quotes in local mode, so expected) | **100%** |
| Judge: hallucinated answers caught (28 planted errors) | **89.3%** |
| Judge: balanced accuracy vs. human labels | **88.4% (κ = 0.77)** |

![Scoreboard tab](docs/scoreboard.jpg)

These numbers come from the **fully local mode** (no API calls). See
[What changes with Llama switched on](#what-changes-with-llama-switched-on).

---

## For non-technical readers: what's going on

Think of it as three people working together.

1. **The librarian** finds the pages that matter. It searches by exact words (good for "£250"
   or "Nürburgring") and by meaning (so "someone scratched my car on purpose" still finds the
   vandalism section), then rereads the best candidates and puts the most relevant first.
2. **The writer** answers using only those pages and notes which page each sentence came from.
   If the pages don't contain the answer, it says so rather than guess.
3. **The fact-checker** takes the answer apart into single facts and checks each one against the
   pages. It doesn't trust the writer. If a fact can't be traced back to a sentence in the
   document, it is flagged in red.

You then see one of four labels:

| Label | Meaning |
|---|---|
| **Grounded** | Every statement is backed by the document. |
| **Partly grounded** | Some statements are not. They're highlighted so you know what to double-check. |
| **Not grounded** | Don't rely on this answer. |
| **Declined** | The document doesn't cover the question, so no answer was made up. |

The fact-checker is itself tested: I wrote 52 answers, about half of them deliberately wrong
in sneaky ways (a changed number, a flipped "not", an invented extra perk), and measured how
many the checker catches.

---

## Quick start

Needs Python 3.10+ and about 2 GB of disk for the small local models. Runs on CPU.

```bash
git clone <this repo> && cd <this repo>
make install          # creates .venv and installs dependencies
make serve            # downloads the demo PDF, builds the index, starts the app
```

Open <http://127.0.0.1:8000>. The first start downloads three small models (~700 MB) and takes
a minute or two; after that it starts in seconds.

Without `make`:

```bash
python -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
ragjudge fetch-demo
ragjudge serve
```

Other commands:

```bash
ragjudge ask "Is the cost of draining the wrong fuel covered?"
ragjudge bench            # rerun every benchmark, writes reports/
ragjudge bench --offline  # same, without calling any API
```

With Docker:

```bash
docker build -t ragjudge .
docker run --rm -p 8000:8000 --env-file .env ragjudge
```

### Connecting Meta Llama

Copy `.env.example` to `.env` and set your key from
[llama.developer.meta.com](https://llama.developer.meta.com):

```
LLAMA_API_KEY=LLM|<app id>|<secret>
```

The app checks the key at start-up. If it works, answers are written by Llama and the
fact-checker gains an LLM judge. If the key is missing, out of credit or lacks access to the
model, the app says so in the header ("Local mode") and keeps working with local models
only. It never hangs or crashes on an API problem.

Any OpenAI-compatible server works too (Ollama, vLLM, Groq, Together...):

```
RAGJUDGE_LLM_BASE_URL=http://localhost:11434/v1
RAGJUDGE_LLM_MODEL=llama3.1:8b
LLAMA_API_KEY=ollama
```

---

## How it works (technical)

```
PDF ──► clean & re-flow text ──► page-bounded chunks + section headings
                                          │
question ──► BM25 ─┐                      ▼
          ──► bge-small embeddings ─► Reciprocal Rank Fusion ─► cross-encoder re-rank ─► top 5
                                                                        │
                       confidence too low? ──► "not in the document"    │
                                                                        ▼
                                     Llama (cite [n], may refuse)  or  extractive quotes
                                                                        │
                                                                        ▼
                        judge: split into claims ─► NLI vote + LLM vote with quote check
                                                                        │
                                                                        ▼
                              grounded / partly / not grounded / declined + evidence + page
```

### Retrieval

* **Cleaning.** PDF text is re-flowed (wrapped lines joined, bullets kept), and the booklet's
  tick/cross glyphs, which the PDF font encodes as the digits 4 and 8, are restored.
* **Chunking.** ~900 characters with overlap, never crossing a page, so every citation is one
  real page. Each chunk is indexed together with its section heading
  ("Section 8: Guaranteed Hire Car Plus"). Short clauses like "up to 21 days" are useless
  without that context.
* **Hybrid search.** BM25 and `BAAI/bge-small-en-v1.5` dense vectors, fused with Reciprocal
  Rank Fusion (k=60), so neither score scale needs calibrating.
* **Re-ranking.** `cross-encoder/ms-marco-MiniLM-L-6-v2` reads each (question, passage) pair.
  Its top score also decides whether to refuse. The threshold (0.1) was picked on a separate
  dev set of 20 questions ([data/benchmark/refusal_dev.jsonl](data/benchmark/refusal_dev.jsonl)),
  not on the benchmark.

### Answering

* **LLM mode.** Llama 4 Maverick via the Meta Llama API, temperature 0. The prompt requires a
  citation on every sentence and an exact refusal phrase when the passages don't answer the
  question.
* **Extractive mode** (no API). The re-ranker scores every sentence in the top passages and
  quotes the best one or two verbatim. A sentence ending in ":" keeps its bullet list.
  It can't paraphrase, but it can't invent anything either.

### The judge

This follows the claim-level design used by current RAG evaluators (RAGChecker, RAGAS
faithfulness, FActScore), with two additions aimed at making it hard to fool:

1. **Claim decomposition.** The answer is split into atomic facts (by the LLM, or by sentence
   without one).
2. **Independent NLI vote.** `MoritzLaurer/DeBERTa-v3-base-mnli-fever-docnli-ling-2c` scores
   P(entailment) of each claim against the 4 most relevant evidence windows. A window is up
   to three sentences, and a lead-in sentence always stays attached to its bullet list. The
   NLI model never sees the question, so a persuasive answer can't talk it round.
3. **LLM vote with evidence anchoring.** The LLM judge must copy the exact sentence that proves
   each claim. That quote is fuzzy-matched against the passage. If it isn't really there,
   the vote drops to half weight and needs NLI agreement.
4. **Combination.** `score = 0.6·LLM + 0.4·NLI` when both are available, otherwise the NLI
   probability. A claim is supported at ≥ 0.5. Faithfulness is the share of supported claims.

---

## Benchmarks in detail

Three test sets, all in [data/benchmark/](data/benchmark/):

| File | What it is |
|---|---|
| `motor_policy_qa.jsonl` | 52 questions with reference answers, the page(s) that answer them, and the key facts an answer must contain (e.g. `"£50"`, `"£500"`), plus 5 questions the document can't answer. |
| `judge_labels.jsonl` | 52 (question, source passage, answer) triples labelled faithful or not. The 28 unfaithful ones cover wrong numbers, negation flips, wrong entities, contradictions, scope changes, invented additions and one very subtle "including VAT" → "plus VAT" swap. |
| `refusal_dev.jsonl` | 20 questions used only to set the refusal threshold. |

**Answer accuracy** is strict and deterministic: an answer only counts if it contains every
required fact. No LLM grading, so the number can't be inflated by a lenient grader.

### Latest run

**Retrieval** (52 questions, gold page labels)

| System | Hit@1 | Hit@3 | Hit@5 | MRR@5 | ms/query |
|---|---|---|---|---|---|
| Keyword search (BM25) | 78.8% | 94.2% | 98.1% | 0.868 | 0 |
| Embedding search (bge-small) | 88.5% | 98.1% | 98.1% | 0.929 | 285 |
| Hybrid (BM25 + embeddings, RRF) | 88.5% | 98.1% | 98.1% | 0.933 | 22 |
| Hybrid + cross-encoder re-rank | 94.2% | 100.0% | 100.0% | 0.968 | 1212 |

**End to end** (local mode)

| Metric | Result | What it means |
|---|---|---|
| Answer accuracy | **82.7%** | Answer contains every required fact (amounts, days, numbers) |
| Correctness (NLI) | 58.5% | How fully the answer implies the reference answer |
| Faithfulness | 100.0% | Share of answer statements backed by the retrieved text |
| Fully grounded answers | 100.0% | Answers where every statement is backed |
| Cites the right page | 94.2% | At least one citation is on the gold page |
| Out-of-scope refused | 40.0% | Said "not in the document" instead of guessing |
| Wrongly refused | 0.0% | Refused a question the document does answer |
| Latency p50 / p95 | 8389 / 15585 ms | Search + answer + check, CPU |

**Judge vs. human labels** (24 faithful + 28 hallucinated answers)

| Judge | Balanced acc. | Hallucinations caught | Precision | F1 | Cohen's κ |
|---|---|---|---|---|---|
| Word-overlap baseline | **78.0%** | 89.3% | 75.8% | 0.820 | 0.568 |
| NLI, whole answer (no claim split) | **88.4%** | 89.3% | 89.3% | 0.893 | 0.768 |
| NLI, claim-level (offline judge) | **88.4%** | 89.3% | 89.3% | 0.893 | 0.768 |

The two NLI rows tie because almost every labelled answer is a single sentence, so splitting
doesn't change anything. Claim splitting matters for longer, multi-fact answers, which is what
LLM mode produces. The judge misses the "including VAT" → "plus VAT" swap. That one is close
to the limit of what a sentence-level NLI model can see.

### What changes with Llama switched on

The benchmark runner picks up the LLM automatically. Run `ragjudge bench` with a working key
and the report gains two extra judge rows ("LLM judge" and "LLM + NLI ensemble") and the
end-to-end answers are written by Llama instead of quoted. The numbers above were produced
without an LLM because the API key available during development returned an account error.
So treat them as the floor, not the ceiling.

### Honest limitations

* **Refusing near-topic questions.** In local mode the refusal is a relevance threshold. A
  question like "How much does Comprehensive Plus cost per month?" finds very relevant pages
  (about Comprehensive Plus) that still don't contain a price. Catching that needs a model that
  reads the passages, which is what LLM mode's refusal instruction is for.
* **Tables.** The contact-numbers page and the cover-limits table come out of the PDF as merged
  lines, which is behind most of the remaining extractive misses.
* **CPU latency.** Search takes about 1 s. The NLI check takes a few seconds per answer on a
  laptop CPU. A GPU, or the smaller `DeBERTa-v3-xsmall` NLI model, cuts that a lot.
* **One domain, small sets.** 52 + 52 hand-made examples give a solid signal for this kind of
  document, but they're not a substitute for testing on your own documents. The scripts make
  it easy to add your own `jsonl` files.

---

## API

| Method | Path | Body / params | Returns |
|---|---|---|---|
| `POST` | `/api/ask` | `{"question": "..."}` | answer, mode, sources (page, section, relevance), and `check` (label, faithfulness, per-claim verdicts with evidence) |
| `GET` | `/api/status` | | loaded documents, models, whether Llama is active and why not |
| `POST` | `/api/documents` | multipart `file` (PDF/TXT/MD, ≤ 25 MB) | replaces the document set and re-indexes. Rolls back if indexing fails |
| `GET` | `/api/pages/{doc}/{page}.png?q=...` | | page image with `q` highlighted |
| `GET` | `/api/benchmark` | | latest `reports/benchmark.json` |
| `GET` | `/healthz` | | liveness |

```bash
curl -s localhost:8000/api/ask -H 'content-type: application/json' \
  -d '{"question":"Is ADAS recalibration covered?"}' | jq '.answer, .check.label'
```

## Configuration

All settings can be overridden with `RAGJUDGE_*` environment variables or `.env`:

| Variable | Default | |
|---|---|---|
| `LLAMA_API_KEY` | – | Meta Llama API key (or any OpenAI-compatible key) |
| `RAGJUDGE_LLM_BASE_URL` | `https://api.llama.com/compat/v1` | |
| `RAGJUDGE_LLM_MODEL` | `Llama-4-Maverick-17B-128E-Instruct-FP8` | writes answers |
| `RAGJUDGE_JUDGE_MODEL` | same as above | verifies claims; a different model reduces self-preference bias |
| `RAGJUDGE_EMBED_MODEL` | `BAAI/bge-small-en-v1.5` | |
| `RAGJUDGE_RERANK_MODEL` | `cross-encoder/ms-marco-MiniLM-L-6-v2` | |
| `RAGJUDGE_NLI_MODEL` | `MoritzLaurer/DeBERTa-v3-base-mnli-fever-docnli-ling-2c` | |
| `RAGJUDGE_CONTEXT_CHUNKS` | `5` | passages given to the writer |
| `RAGJUDGE_ABSTAIN_BELOW` | `0.1` | refusal threshold |
| `RAGJUDGE_SUPPORT_THRESHOLD` | `0.5` | claim support cut-off |

## Project layout

```
src/ragjudge/
  documents.py   PDF loading, text clean-up, page-aware chunking
  retrieval.py   BM25 + embeddings + RRF + re-ranking, on-disk index cache
  answer.py      LLM answers with citations, extractive fallback, refusals
  judge.py       claim splitting, NLI + LLM verification, evidence anchoring
  llm.py         small OpenAI-compatible client: retries, clear account errors
  pipeline.py    wires it all together
  benchmark.py   retrieval / end-to-end / judge benchmarks and report writer
  server.py      FastAPI app
  web/           the single-page UI (no build step)
data/benchmark/  hand-written test sets
reports/         latest benchmark output
tests/           unit and API tests (no network, no model downloads)
```

## Development

```bash
make test     # 30+ fast tests, no network
make lint
```

The demo document is the publicly available Churchill car insurance policy booklet (09/23),
downloaded at setup time and not redistributed in this repository. This project is an
independent demo with no affiliation to the insurer.

## License

MIT
