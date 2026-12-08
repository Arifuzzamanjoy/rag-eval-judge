"""Command line entry point: `ragjudge <command>`."""

from __future__ import annotations

import argparse
import json
import logging
import sys
import textwrap

import httpx

from .config import get_settings

DEMO_URL = "https://assets.churchill.com/motor-docs/policy-booklet-0923.pdf"
DEMO_NAME = "motor-policy-booklet.pdf"


def cmd_fetch_demo(args) -> None:
    s = get_settings()
    s.corpus_dir.mkdir(parents=True, exist_ok=True)
    dest = s.corpus_dir / DEMO_NAME
    if dest.exists() and not args.force:
        print(f"Already have {dest}")
        return
    print(f"Downloading the demo policy booklet from {DEMO_URL}")
    with httpx.stream("GET", DEMO_URL, follow_redirects=True, timeout=60) as r:
        r.raise_for_status()
        dest.write_bytes(r.read())
    print(f"Saved {dest} ({dest.stat().st_size // 1024} KB)")


def cmd_index(args) -> None:
    from .pipeline import Pipeline

    idx = Pipeline(use_llm=False).load_index(force=args.force)
    print(f"Indexed {len(idx.chunks)} passages.")


def cmd_ask(args) -> None:
    from .pipeline import Pipeline

    p = Pipeline(use_llm=not args.offline)
    p.probe_llm()
    res = p.ask(" ".join(args.question)).to_dict()
    if args.json:
        print(json.dumps(res, indent=2, ensure_ascii=False))
        return
    chk = res["check"]
    print("\n" + textwrap.fill(res["answer"], 88))
    print(f"\n[{chk['label'].upper()}] {chk['summary']}")
    for c in chk["claims"]:
        mark = "✔" if c["supported"] else "✘"
        print(f"  {mark} {c['claim']}  (support {c['score']:.2f})")
    pages = sorted({s["page"] for s in res["sources"] if s["cited"]})
    if pages:
        print(f"\nSources: page {', '.join(map(str, pages))}")
    if res["note"]:
        print(f"\nNote: {res['note']}")
    print(f"({res['mode']} mode, {res['timings_ms']['total']} ms)")


def cmd_bench(args) -> None:
    from .benchmark import run

    run(use_llm=not args.offline, skip_e2e=args.retrieval_only)
    s = get_settings()
    print((s.reports_dir / "BENCHMARK.md").read_text(encoding="utf-8"))


def cmd_serve(args) -> None:
    import uvicorn

    from .server import create_app

    uvicorn.run(create_app(), host=args.host, port=args.port, log_level="info")


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    for noisy in ("httpx", "sentence_transformers", "transformers"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    ap = argparse.ArgumentParser(prog="ragjudge", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("fetch-demo", help="download the demo insurance policy PDF")
    p.add_argument("--force", action="store_true")
    p.set_defaults(fn=cmd_fetch_demo)

    p = sub.add_parser("index", help="(re)build the search index for data/corpus")
    p.add_argument("--force", action="store_true")
    p.set_defaults(fn=cmd_index)

    p = sub.add_parser("ask", help="ask a question from the terminal")
    p.add_argument("question", nargs="+")
    p.add_argument("--offline", action="store_true", help="don't call the LLM")
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_ask)

    p = sub.add_parser("bench", help="run all benchmarks and write reports/")
    p.add_argument("--offline", action="store_true", help="don't call the LLM")
    p.add_argument("--retrieval-only", action="store_true")
    p.set_defaults(fn=cmd_bench)

    p = sub.add_parser("serve", help="start the web app")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.set_defaults(fn=cmd_serve)

    args = ap.parse_args(argv)
    args.fn(args)


if __name__ == "__main__":
    sys.exit(main())
