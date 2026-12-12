"""Turning PDFs into clean, page-aware chunks.

Two choices matter most for answer quality here:

* Chunks never cross a page boundary, so every citation points at one real page.
* Each chunk carries the heading of the section it came from ("Section 8: Guaranteed Hire
  Car Plus"). The heading is indexed together with the text, which helps retrieval a lot
  in policy documents where a paragraph like "up to 21 days" only makes sense in context.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import asdict, dataclass
from pathlib import Path

import pymupdf


@dataclass
class Page:
    doc_id: str
    page: int  # 1-based, matches what a PDF viewer shows
    text: str


@dataclass
class Chunk:
    id: str
    doc_id: str
    page: int
    section: str
    text: str

    @property
    def indexed_text(self) -> str:
        return f"{self.section}\n{self.text}" if self.section else self.text

    def to_dict(self) -> dict:
        return asdict(self)


# ---------------------------------------------------------------------------- loading
def load_pdf(path: str | Path) -> list[Page]:
    path = Path(path)
    with pymupdf.open(path) as doc:
        return [Page(path.name, i + 1, clean_text(p.get_text())) for i, p in enumerate(doc)]


def load_text(path: str | Path) -> list[Page]:
    path = Path(path)
    return [Page(path.name, 1, clean_text(path.read_text(encoding="utf-8")))]


def load_any(path: str | Path) -> list[Page]:
    return load_pdf(path) if str(path).lower().endswith(".pdf") else load_text(path)


def file_fingerprint(paths: list[Path]) -> str:
    h = hashlib.sha256()
    for p in sorted(paths):
        h.update(p.name.encode())
        h.update(p.read_bytes())
    return h.hexdigest()[:16]


# ---------------------------------------------------------------------------- cleaning
_BULLET = re.compile(r"^\s*[>•▪◦\-–]\s+")
_NUMBERED = re.compile(r"^\s*\d{1,3}[.)]\s+\S")  # "1. ...": kept as-is, numbers matter
_TICK_GLYPH = re.compile(r"^\s*4\s+(?=[A-Z£])")  # PDF font maps ✔ to "4"
_CROSS_GLYPH = re.compile(r"^\s*(?:8\s+(?=[A-Z£])|✘\s*(?=\S))")  # and ✘ to "8"
_PAGE_FOOTER = re.compile(r"^\s*Page \d+\s*$", re.I)
_END_PUNCT = (".", ":", "?", "!", ";")


def clean_text(raw: str) -> str:
    """Re-flow PDF text: join wrapped lines, keep bullets and headings on their own lines."""
    raw = raw.replace(" ", " ").replace("​", "").replace("\t", " ")
    raw = raw.replace("ﬁ", "fi").replace("ﬂ", "fl").replace("’", "'").replace("‘", "'")
    out: list[str] = []
    for line in raw.splitlines():
        line = line.strip()
        if not line or _PAGE_FOOTER.match(line):
            continue
        if line in ("8", "✘"):
            line = "✘ not included"
        elif line == "4":
            line = "✔ included"
        line = _TICK_GLYPH.sub("✔ ", line)
        line = _CROSS_GLYPH.sub("✘ ", line)
        if line in (">", "•"):  # bullet marker on its own line; text follows on the next
            out.append("•")
            continue
        is_numbered = bool(_NUMBERED.match(line))
        starts_bullet = bool(_BULLET.match(line)) or is_numbered or line.startswith(("✔", "✘"))
        if starts_bullet and not is_numbered:
            line = _BULLET.sub("• ", line)
        if out:
            prev = out[-1]
            if prev == "•":
                out[-1] = f"• {line.lstrip('• ')}"
                continue
            # a short unpunctuated line followed by a capitalised one is a heading
            heading_like = (
                len(prev) < 45 and not prev.endswith(_END_PUNCT + (",",)) and line[:1].isupper()
            )
            if not starts_bullet and not prev.endswith(_END_PUNCT) and not heading_like:
                if prev.endswith("-") and not prev.endswith(" -"):
                    out[-1] = prev[:-1] + line
                else:
                    out[-1] = f"{prev} {line}"
                continue
        out.append(line)
    text = "\n".join(out)
    return re.sub(r"[ ]{2,}", " ", text).strip()


_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9£\"'(])|\n+")


def split_sentences(text: str) -> list[str]:
    return [s.strip() for s in _SENT_SPLIT.split(text) if len(s.strip()) > 2]


# ---------------------------------------------------------------------------- chunking
_SECTION = re.compile(r"^(Section \d+: [^\n]{3,60})", re.M)
_TOP_HEADINGS = (
    "FAQs",
    "Glossary",
    "Making a claim",
    "What your cover includes",
    "Where you can drive",
    "Losses we don't cover",
    "Other conditions you need to know about",
    "How the policy works",
    "Everything else",
    "If you have a complaint",
    "If you're in an accident",
)


def _section_of(page_text: str, current: str) -> str:
    m = _SECTION.search(page_text)
    if m:
        return m.group(1).replace(" continued", "").strip()
    head = page_text[:300]
    for h in _TOP_HEADINGS:
        if h in head:
            return h
    return current


# Generic headings found in most long documents: "Chapter 3: ...", "Surah 102 ...", or a short
# ALL-CAPS title with an optional note in brackets, e.g. "ABUNDANCE (at-Takathur)".
_LINE_HEADING = re.compile(
    r"^(?:(?:Chapter|Part|Surah|Sura|Article|Appendix|Book)\s+[\w.]+\b.{0,70}"
    r"|(?:\d{1,3}[.)]?\s+)?[A-Z][A-Z'&,\- ]{4,50}(?:\s*\([^)]{2,40}\))?)$"
)


def heading_of(line: str) -> str | None:
    s = line.lstrip("•✔✘ ").strip()
    if not _LINE_HEADING.match(s):
        return None
    words = re.findall(r"[A-Za-z]{4,}", s)
    return s if words and len(s.split()) <= 10 else None


def chunk_pages(pages: list[Page], size: int = 900, overlap: int = 150) -> list[Chunk]:
    chunks: list[Chunk] = []
    section = ""
    for pg in pages:
        section = _section_of(pg.text, section)
        units = [u for u in pg.text.split("\n") if u.strip()]
        # break very long paragraphs into sentences so packing stays near `size`
        pieces: list[str] = []
        for u in units:
            pieces.extend(split_sentences(u) if len(u) > size else [u])
        buf: list[str] = []
        n = 0
        for piece in pieces:
            heading = heading_of(piece)
            if heading:
                # a new heading starts a new chunk, so the title is indexed with its own text
                if buf:
                    chunks.append(_mk(pg, section, buf, len(chunks)))
                buf, n, section = [], 0, heading
            elif buf and n + len(piece) > size:
                chunks.append(_mk(pg, section, buf, len(chunks)))
                # carry a tail of the previous chunk forward as overlap
                tail: list[str] = []
                t = 0
                for prev in reversed(buf):
                    if t + len(prev) > overlap:
                        break
                    tail.insert(0, prev)
                    t += len(prev)
                buf, n = tail, t
            buf.append(piece)
            n += len(piece) + 1
        if buf:
            chunks.append(_mk(pg, section, buf, len(chunks)))
    return chunks


def _mk(pg: Page, section: str, lines: list[str], i: int) -> Chunk:
    return Chunk(
        id=f"{pg.doc_id}#p{pg.page}-{i}",
        doc_id=pg.doc_id,
        page=pg.page,
        section=section,
        text="\n".join(lines),
    )
