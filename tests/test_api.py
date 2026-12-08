"""API tests with a stubbed pipeline (no models, no network)."""

from types import SimpleNamespace

from fastapi.testclient import TestClient

from ragjudge.answer import Answer
from ragjudge.documents import Chunk
from ragjudge.judge import Verdict
from ragjudge.pipeline import Result
from ragjudge.retrieval import Hit
from ragjudge.server import create_app


class StubPipeline:
    def __init__(self, tmp_path):
        self.s = SimpleNamespace(corpus_dir=tmp_path / "corpus", reports_dir=tmp_path / "reports")
        self.index = object()

    def probe_llm(self):
        pass

    def load_index(self):
        pass

    def status(self):
        return {
            "documents": ["doc.pdf"],
            "chunks": 1,
            "llm": {"configured": False, "active": False, "model": None, "reason": None},
            "models": {},
        }

    def ask(self, q):
        hit = Hit(
            Chunk("doc#p1-0", "doc.pdf", 1, "Section 3", "Courtesy car up to 1000cc."), 0.9, 0.9
        )
        ans = Answer(q, "Up to 1000cc [1].", "extractive", False, [hit], cited=[1])
        return Result(ans, Verdict("grounded", 1.0, [], "ok", ["nli"]), {"total": 5})


def test_ask_roundtrip(tmp_path):
    with TestClient(create_app(StubPipeline(tmp_path))) as c:
        assert c.get("/healthz").json() == {"ok": True}
        r = c.post("/api/ask", json={"question": "engine size?"})
        assert r.status_code == 200
        body = r.json()
        assert body["check"]["label"] == "grounded"
        assert body["sources"][0]["page"] == 1 and body["sources"][0]["cited"]


def test_ask_validates_input(tmp_path):
    with TestClient(create_app(StubPipeline(tmp_path))) as c:
        assert c.post("/api/ask", json={"question": ""}).status_code == 422


def test_upload_rejects_wrong_type(tmp_path):
    with TestClient(create_app(StubPipeline(tmp_path))) as c:
        r = c.post("/api/documents", files={"file": ("x.exe", b"MZ", "application/octet-stream")})
        assert r.status_code == 415


def test_benchmark_missing(tmp_path):
    with TestClient(create_app(StubPipeline(tmp_path))) as c:
        assert c.get("/api/benchmark").status_code == 404


def test_index_page_served(tmp_path):
    with TestClient(create_app(StubPipeline(tmp_path))) as c:
        r = c.get("/")
        assert r.status_code == 200 and "ragjudge" in r.text
