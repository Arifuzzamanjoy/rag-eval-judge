FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.cache/huggingface

WORKDIR /app

# CPU-only torch keeps the image small (~1.5 GB instead of ~6 GB)
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch

COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install .

COPY data/benchmark ./data/benchmark
COPY reports ./reports

# Download the demo document and the three local models at build time, so the
# container starts fast and works without internet access.
RUN ragjudge fetch-demo && ragjudge index && python -c "\
from ragjudge.config import get_settings as g; from ragjudge import models as m; s=g(); \
m.reranker(s.rerank_model); m.nli(s.nli_model)"

RUN useradd -m app && chown -R app /app
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/healthz')"
CMD ["ragjudge", "serve", "--host", "0.0.0.0", "--port", "8000"]
