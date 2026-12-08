"""Benchmarks. Three questions, each answered with numbers:

1. **Does search find the right page?**   (retrieval: Hit@k, MRR)
2. **Are the answers right?**              (end-to-end: key-fact accuracy, correctness,
                                           faithfulness, refusing out-of-scope questions)
3. **Can the judge be trusted?**           (judge meta-evaluation against human labels)

Everything is written to reports/benchmark.json and reports/BENCHMARK.md.
"""

from __future__ import annotations

import json
import logging
import re
import statistics
import time
import unicodedata
from datetime import datetime, timezone
from pathlib import Path

from .config import Settings, get_settings
from .judge import Judge
from .pipeline import Pipeline

log = logging.getLogger(__name__)


# --------------------------------------------------------------------------- utils
def load_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]


def _fold(s: str) -> str:
    s = s.lower().replace("’", "'").replace("‘", "'")
    return re.sub(r"\s+", " ", s)


def _ascii(s: str) -> str:
    return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()


def key_facts_present(answer: str, facts: list[str]) -> bool:
    """Every required fact must appear; a fact may list alternatives separated by '|'."""
    a = _fold(answer)
    for fact in facts:
        options = [_fold(o.strip()) for o in fact.split("|")]
        # accent-insensitive fallback ("Nurburgring"), but never drop the £ sign
        if not any(o in a or ("£" not in o and _ascii(o) in _ascii(a)) for o in options):
            return False
    return True


def pct(x: float | None) -> str:
    return "n/a" if x is None else f"{100 * x:.1f}%"


def _mean(xs: list[float]) -> float | None:
    xs = [x for x in xs if x is not None]
    return round(statistics.fmean(xs), 4) if xs else None


def _percentile(xs: list[int], q: float) -> int:
    if not xs:
        return 0
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q * (len(xs) - 1))))]


# ----------------------------------------------------------------------- retrieval
RETRIEVAL_CONFIGS = [
    ("Keyword search (BM25)", "bm25", False),
    ("Embedding search (bge-small)", "dense", False),
    ("Hybrid (BM25 + embeddings, RRF)", "hybrid", False),
    ("Hybrid + cross-encoder re-rank", "hybrid", True),
]


def eval_retrieval(pipe: Pipeline, items: list[dict]) -> list[dict]:
    rows = []
    answerable = [it for it in items if it.get("answerable", True)]
    for name, mode, rerank in RETRIEVAL_CONFIGS:
        hits1 = hits3 = hits5 = 0
        rr = 0.0
        t = time.perf_counter()
        for it in answerable:
            gold = set(it["pages"])
            hits = pipe.retrieve(it["question"], mode=mode, rerank=rerank)
            pages = [h.chunk.page for h in hits]
            first = next((i for i, p in enumerate(pages) if p in gold), None)
            if first is not None:
                rr += 1.0 / (first + 1)
                hits1 += first < 1
                hits3 += first < 3
                hits5 += first < 5
        n = len(answerable)
        rows.append(
            {
                "system": name,
                "hit@1": round(hits1 / n, 4),
                "hit@3": round(hits3 / n, 4),
                "hit@5": round(hits5 / n, 4),
                "mrr@5": round(rr / n, 4),
                "ms_per_query": int(1000 * (time.perf_counter() - t) / n),
            }
        )
        log.info("retrieval %-35s hit@1=%.3f mrr=%.3f", name, hits1 / n, rr / n)
    return rows


# ---------------------------------------------------------------------- end to end
def eval_end_to_end(pipe: Pipeline, items: list[dict]) -> dict:
    per_item = []
    for it in items:
        answerable = it.get("answerable", True)
        res = pipe.ask(it["question"], reference=it["reference"] or None)
        a, v = res.answer, res.verdict
        row = {
            "id": it["id"],
            "category": it["category"],
            "question": it["question"],
            "answer": a.text,
            "mode": a.mode,
            "answerable": answerable,
            "declined": a.abstained,
            "key_facts_ok": (not a.abstained and key_facts_present(a.text, it["key_facts"]))
            if answerable
            else None,
            "correctness": v.correctness
            if answerable and not a.abstained
            else (0.0 if answerable else None),
            "faithfulness": v.faithfulness,
            "verdict": v.label,
            "cited_pages": sorted({a.sources[i - 1].chunk.page for i in a.cited}),
            "gold_pages": it["pages"],
            "latency_ms": res.timings_ms["total"],
        }
        per_item.append(row)
        log.info("%s %-5s %s", it["id"], "OK" if row["key_facts_ok"] else "-", a.text[:80])

    ans = [r for r in per_item if r["answerable"]]
    out = [r for r in per_item if not r["answerable"]]
    declined_out = sum(r["declined"] for r in out)
    declined_in = sum(r["declined"] for r in ans)
    lat = [r["latency_ms"] for r in per_item]
    summary = {
        "questions": len(per_item),
        "answerable": len(ans),
        "out_of_scope": len(out),
        "answer_accuracy": round(sum(bool(r["key_facts_ok"]) for r in ans) / len(ans), 4),
        "mean_correctness": _mean([r["correctness"] for r in ans]),
        "mean_faithfulness": _mean([r["faithfulness"] for r in ans if not r["declined"]]),
        "grounded_rate": round(
            sum(r["verdict"] == "grounded" for r in ans if not r["declined"])
            / max(1, len(ans) - declined_in),
            4,
        ),
        "citation_page_hit": round(
            sum(bool(set(r["cited_pages"]) & set(r["gold_pages"])) for r in ans) / len(ans), 4
        ),
        "refused_out_of_scope": round(declined_out / len(out), 4) if out else None,
        "wrongly_refused": round(declined_in / len(ans), 4),
        "latency_p50_ms": _percentile(lat, 0.5),
        "latency_p95_ms": _percentile(lat, 0.95),
        "answer_mode": ans[0]["mode"] if ans else None,
    }
    by_cat: dict[str, list[bool]] = {}
    for r in ans:
        by_cat.setdefault(r["category"], []).append(bool(r["key_facts_ok"]))
    summary["accuracy_by_category"] = {
        k: round(sum(v) / len(v), 4) for k, v in sorted(by_cat.items())
    }
    return {"summary": summary, "items": per_item}


# --------------------------------------------------------------- judge meta-eval
_CONTENT = re.compile(r"[a-z0-9£%]+")
_STOP = set(
    "a an and are as at be but by for from if in is it its of on or so that the this to "
    "was were with you your yes no not".split()
)


def lexical_overlap_judge(answer: str, context: str, threshold: float = 0.8) -> bool:
    """Baseline: call an answer faithful if most of its words appear in the context."""
    aw = [w for w in _CONTENT.findall(answer.lower()) if w not in _STOP]
    cw = set(_CONTENT.findall(context.lower()))
    return bool(aw) and sum(w in cw for w in aw) / len(aw) >= threshold


def binary_metrics(gold: list[int], pred: list[int]) -> dict:
    """Metrics with 'unfaithful' (label 0) as the positive class: we care about catching it."""
    tp = sum(g == 0 and p == 0 for g, p in zip(gold, pred))
    fn = sum(g == 0 and p == 1 for g, p in zip(gold, pred))
    fp = sum(g == 1 and p == 0 for g, p in zip(gold, pred))
    tn = sum(g == 1 and p == 1 for g, p in zip(gold, pred))
    n = len(gold)
    recall_bad = tp / (tp + fn) if tp + fn else 0.0
    recall_good = tn / (tn + fp) if tn + fp else 0.0
    precision = tp / (tp + fp) if tp + fp else 0.0
    f1 = 2 * precision * recall_bad / (precision + recall_bad) if precision + recall_bad else 0.0
    po = (tp + tn) / n
    pe = ((tp + fp) * (tp + fn) + (fn + tn) * (fp + tn)) / (n * n)
    kappa = (po - pe) / (1 - pe) if pe < 1 else 0.0
    return {
        "balanced_accuracy": round((recall_bad + recall_good) / 2, 4),
        "accuracy": round(po, 4),
        "hallucination_recall": round(recall_bad, 4),
        "hallucination_precision": round(precision, 4),
        "f1": round(f1, 4),
        "cohen_kappa": round(kappa, 4),
    }


def eval_judge(settings: Settings, items: list[dict], llm_judge: Judge | None) -> dict:
    gold = [it["label"] for it in items]
    nli_judge = Judge(settings.nli_model, None, settings.support_threshold)
    systems: dict[str, list[int]] = {}

    systems["Word-overlap baseline"] = [
        int(lexical_overlap_judge(it["answer"], it["context"])) for it in items
    ]

    whole = []
    for it in items:
        v = nli_judge.evaluate(it["question"], it["answer"], [it["context"]], claims=[it["answer"]])
        whole.append(int(v.faithfulness == 1.0))
    systems["NLI, whole answer (no claim split)"] = whole

    claim_level = []
    for it in items:
        v = nli_judge.evaluate(it["question"], it["answer"], [it["context"]])
        claim_level.append(int(v.faithfulness == 1.0))
    systems["NLI, claim-level (offline judge)"] = claim_level

    if llm_judge is not None and llm_judge._llm_ok():
        llm_only = Judge(None, llm_judge.llm, settings.support_threshold)
        preds = []
        for it in items:
            v = llm_only.evaluate(it["question"], it["answer"], [it["context"]])
            preds.append(int(v.faithfulness == 1.0))
        if llm_only.llm_disabled_reason is None:
            systems[f"LLM judge ({settings.effective_judge_model})"] = preds
            ens = []
            for it in items:
                v = llm_judge.evaluate(it["question"], it["answer"], [it["context"]])
                ens.append(int(v.faithfulness == 1.0))
            systems["LLM + NLI ensemble with quote check"] = ens

    rows = []
    for name, pred in systems.items():
        m = binary_metrics(gold, pred)
        by_err: dict[str, list[bool]] = {}
        for it, p in zip(items, pred):
            if it["label"] == 0:
                by_err.setdefault(it["error"], []).append(p == 0)
        m["caught_by_error_type"] = {
            k: round(sum(v) / len(v), 4) for k, v in sorted(by_err.items())
        }
        rows.append({"system": name, **m})
        log.info("judge %-40s bal_acc=%.3f", name, m["balanced_accuracy"])
    return {
        "examples": len(items),
        "faithful": sum(gold),
        "unfaithful": len(gold) - sum(gold),
        "systems": rows,
    }


# ------------------------------------------------------------------------- runner
def run(settings: Settings | None = None, *, use_llm: bool = True, skip_e2e: bool = False) -> dict:
    s = settings or get_settings()
    pipe = Pipeline(s, use_llm=use_llm)
    pipe.probe_llm()
    pipe.load_index()
    qa = load_jsonl(s.benchmark_dir / "motor_policy_qa.jsonl")
    labels = load_jsonl(s.benchmark_dir / "judge_labels.jsonl")

    t = time.perf_counter()
    report = {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "documents": [p.name for p in pipe.corpus_files()],
        "chunks": len(pipe.index.chunks),
        "status": pipe.status(),
        "retrieval": eval_retrieval(pipe, qa),
        "end_to_end": None if skip_e2e else eval_end_to_end(pipe, qa),
        "judge": eval_judge(s, labels, pipe.judge),
    }
    report["runtime_s"] = round(time.perf_counter() - t, 1)
    s.reports_dir.mkdir(parents=True, exist_ok=True)
    (s.reports_dir / "benchmark.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (s.reports_dir / "BENCHMARK.md").write_text(to_markdown(report), encoding="utf-8")
    return report


def to_markdown(r: dict) -> str:
    st = r["status"]["llm"]
    mode = f"Llama ({st['model']})" if st["active"] else "local only (no LLM)"
    lines = [
        "# Benchmark results",
        "",
        f"Generated {r['generated_at']} on `{', '.join(r['documents'])}` "
        f"({r['chunks']} chunks). Answer/judge mode: **{mode}**.",
    ]
    if st["configured"] and not st["active"]:
        lines.append(f"\n> LLM was configured but unavailable: {st['reason']}")
    lines += [
        "",
        "## 1. Does search find the right page?",
        "",
        "Share of questions where a passage from the correct page is ranked first (Hit@1), in the "
        "top 3 / top 5, and Mean Reciprocal Rank.",
        "",
        "| System | Hit@1 | Hit@3 | Hit@5 | MRR@5 | ms/query |",
        "|---|---|---|---|---|---|",
    ]
    for row in r["retrieval"]:
        lines.append(
            f"| {row['system']} | {pct(row['hit@1'])} | {pct(row['hit@3'])} | {pct(row['hit@5'])} "
            f"| {row['mrr@5']:.3f} | {row['ms_per_query']} |"
        )
    e2e = r.get("end_to_end")
    if e2e:
        s = e2e["summary"]
        lines += [
            "",
            "## 2. Are the answers right?",
            "",
            f"{s['answerable']} hand-checked questions with known answers, plus "
            f"{s['out_of_scope']} questions the document can't answer.",
            "",
            "| Metric | Result | What it means |",
            "|---|---|---|",
            f"| Answer accuracy | **{pct(s['answer_accuracy'])}** | Answer contains every required fact (amounts, days, numbers) |",
            f"| Correctness (NLI) | {pct(s['mean_correctness'])} | How fully the answer implies the reference answer |",
            f"| Faithfulness | {pct(s['mean_faithfulness'])} | Share of answer statements backed by the retrieved text |",
            f"| Fully grounded answers | {pct(s['grounded_rate'])} | Answers where every statement is backed |",
            f"| Cites the right page | {pct(s['citation_page_hit'])} | At least one citation is on the gold page |",
            f'| Out-of-scope refused | {pct(s["refused_out_of_scope"])} | Said "not in the document" instead of guessing |',
            f"| Wrongly refused | {pct(s['wrongly_refused'])} | Refused a question the document does answer |",
            f"| Latency p50 / p95 | {s['latency_p50_ms']} / {s['latency_p95_ms']} ms | Search + answer + check, CPU |",
            "",
            "Accuracy by topic: "
            + ", ".join(f"{k} {pct(v)}" for k, v in s["accuracy_by_category"].items()),
        ]
        misses = [it for it in e2e["items"] if it["answerable"] and not it["key_facts_ok"]]
        if misses:
            lines += ["", "<details><summary>Questions missed</summary>", ""]
            for it in misses:
                lines.append(f"- **{it['id']}** {it['question']}  \n  → {it['answer'][:220]}")
            lines += ["", "</details>"]
    j = r["judge"]
    lines += [
        "",
        "## 3. Can the judge be trusted?",
        "",
        f"{j['examples']} answers labelled by hand against their source text: {j['faithful']} "
        f"faithful, {j['unfaithful']} containing a hallucination (wrong number, flipped meaning, "
        "wrong entity, or an invented extra detail). Each judge must tell them apart.",
        "",
        "| Judge | Balanced acc. | Hallucinations caught | Precision | F1 | Cohen's κ |",
        "|---|---|---|---|---|---|",
    ]
    for row in j["systems"]:
        lines.append(
            f"| {row['system']} | **{pct(row['balanced_accuracy'])}** | "
            f"{pct(row['hallucination_recall'])} | {pct(row['hallucination_precision'])} | "
            f"{row['f1']:.3f} | {row['cohen_kappa']:.3f} |"
        )
    lines += ["", "Hallucinations caught, by type:", ""]
    types = sorted({t for row in j["systems"] for t in row["caught_by_error_type"]})
    lines.append("| Judge | " + " | ".join(types) + " |")
    lines.append("|---" * (len(types) + 1) + "|")
    for row in j["systems"]:
        lines.append(
            f"| {row['system']} | "
            + " | ".join(pct(row["caught_by_error_type"].get(t)) for t in types)
            + " |"
        )
    lines += ["", f"_Total benchmark runtime: {r['runtime_s']} s._", ""]
    return "\n".join(lines)
