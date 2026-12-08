"""HTTP API + web UI.

GET  /                 the web app
GET  /api/status       documents, models, whether Llama is active
POST /api/ask          {"question": "..."} -> answer, sources, trust check
POST /api/documents    upload a PDF/TXT; it replaces the current document set
GET  /api/pages/{doc}/{page}.png?q=...   rendered page with the quoted text highlighted
GET  /api/benchmark    latest benchmark report
GET  /healthz          liveness
"""

from __future__ import annotations

import json
import logging
import re
import shutil
from contextlib import asynccontextmanager
from functools import lru_cache
from pathlib import Path

import pymupdf
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .pipeline import SUPPORTED, Pipeline

log = logging.getLogger(__name__)
WEB = Path(__file__).parent / "web"
MAX_UPLOAD_MB = 25


class AskIn(BaseModel):
    question: str = Field(min_length=2, max_length=500)


def create_app(pipeline: Pipeline | None = None) -> FastAPI:
    state: dict = {"pipe": pipeline}

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if state["pipe"] is None:
            state["pipe"] = Pipeline()
        pipe: Pipeline = state["pipe"]
        await run_in_threadpool(pipe.probe_llm)
        try:
            await run_in_threadpool(pipe.load_index)
        except FileNotFoundError as e:
            log.warning("%s", e)
        yield

    app = FastAPI(title="ragjudge", version="1.0.0", lifespan=lifespan)

    def pipe() -> Pipeline:
        return state["pipe"]

    @app.get("/healthz")
    def healthz():
        return {"ok": True}

    @app.get("/api/status")
    def status():
        return pipe().status()

    @app.post("/api/ask")
    async def ask(body: AskIn):
        p = pipe()
        if p.index is None:
            raise HTTPException(409, "No document loaded yet. Upload a PDF first.")
        result = await run_in_threadpool(p.ask, body.question)
        return result.to_dict()

    @app.post("/api/documents")
    async def upload(file: UploadFile = File(...)):
        name = Path(file.filename or "").name
        if Path(name).suffix.lower() not in SUPPORTED:
            raise HTTPException(415, f"Supported file types: {', '.join(SUPPORTED)}")
        data = await file.read()
        if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
            raise HTTPException(413, f"File is larger than {MAX_UPLOAD_MB} MB")
        if name.lower().endswith(".pdf"):
            try:
                pymupdf.open(stream=data, filetype="pdf").close()
            except Exception:
                raise HTTPException(422, "That file doesn't look like a readable PDF") from None
        p = pipe()
        corpus = p.s.corpus_dir
        backup = corpus.with_name(corpus.name + ".bak")
        if backup.exists():
            shutil.rmtree(backup)
        if corpus.exists():
            corpus.rename(backup)
        corpus.mkdir(parents=True)
        (corpus / _safe(name)).write_bytes(data)
        try:
            await run_in_threadpool(p.load_index)
        except Exception as e:
            shutil.rmtree(corpus)
            if backup.exists():
                backup.rename(corpus)
                await run_in_threadpool(p.load_index)
            raise HTTPException(422, f"Couldn't index that document: {e}") from e
        _page_doc.cache_clear()
        return p.status()

    @app.get("/api/pages/{doc}/{page}.png")
    def page_image(doc: str, page: int, q: str | None = Query(None, max_length=400)):
        path = pipe().s.corpus_dir / _safe(doc)
        if not path.exists() or path.suffix.lower() != ".pdf":
            raise HTTPException(404, "page not found")
        pdf = _page_doc(str(path), path.stat().st_mtime)
        if not 1 <= page <= pdf.page_count:
            raise HTTPException(404, "page not found")
        pg = pdf[page - 1]
        annots = []
        if q:
            for rect in _find_quote(pg, q):
                annots.append(pg.add_highlight_annot(rect))
        png = pg.get_pixmap(matrix=pymupdf.Matrix(1.6, 1.6)).tobytes("png")
        for a in annots:
            pg.delete_annot(a)
        return Response(png, media_type="image/png", headers={"Cache-Control": "max-age=300"})

    @app.get("/api/benchmark")
    def benchmark():
        f = pipe().s.reports_dir / "benchmark.json"
        if not f.exists():
            raise HTTPException(404, "No benchmark yet. Run `ragjudge bench`.")
        return json.loads(f.read_text(encoding="utf-8"))

    @app.get("/")
    def index():
        return FileResponse(WEB / "index.html")

    app.mount("/static", StaticFiles(directory=WEB), name="static")
    return app


def _safe(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", Path(name).name)[:120] or "document"


@lru_cache(maxsize=4)
def _page_doc(path: str, _mtime: float) -> pymupdf.Document:
    return pymupdf.open(path)


def _find_quote(page: pymupdf.Page, quote: str) -> list:
    """Find a quote on the page; fall back to its first words if the exact text wraps oddly."""
    quote = re.sub(r"\s*\[\d+\]", "", quote).strip(" •.")
    for attempt in (quote, " ".join(quote.split()[:8]), " ".join(quote.split()[:5])):
        if len(attempt) >= 12:
            rects = page.search_for(attempt)
            if rects:
                return rects
    return []
