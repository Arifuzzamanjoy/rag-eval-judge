PY ?= .venv/bin/python

.PHONY: install demo serve bench bench-offline test lint docker

install:            ## create .venv and install everything
	uv venv -p 3.12 .venv || python3 -m venv .venv
	uv pip install -p $(PY) --index-url https://download.pytorch.org/whl/cpu torch || $(PY) -m pip install torch
	uv pip install -p $(PY) -e ".[dev]" || $(PY) -m pip install -e ".[dev]"

demo:               ## download the demo document and build the index
	$(PY) -m ragjudge.cli fetch-demo
	$(PY) -m ragjudge.cli index

serve: demo         ## run the web app on http://127.0.0.1:8000
	$(PY) -m ragjudge.cli serve

bench:              ## run all benchmarks (uses Llama if a key is set)
	$(PY) -m ragjudge.cli bench

bench-offline:      ## run all benchmarks without calling any API
	$(PY) -m ragjudge.cli bench --offline

test:
	$(PY) -m pytest -q -m "not slow"

lint:
	$(PY) -m ruff check src tests

docker:
	docker build -t ragjudge .
	docker run --rm -p 8000:8000 --env-file .env ragjudge
