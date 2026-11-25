.PHONY: install install-all lint test validate

install:        ## core + tests + dump reader
	pip install -e ".[dev,ingest]"

install-all:    ## everything, including embeddings (RAG)
	pip install -e ".[dev,ingest,rag]"

lint:
	ruff check . && ruff format --check .

test:
	pytest --cov=polarshift --cov-report=term-missing

validate:       ## method check on synthetic data: planted effects vs nothing planted
	polarshift synth --out data/synth/planted.parquet --insult-change 0.05 --election-bump 0.10
	polarshift analyze data/synth/planted.parquet --out-dir data/synth/res_planted --source synthetic
	polarshift synth --out data/synth/null.parquet --insult-change 0.0 --seed 7
	polarshift analyze data/synth/null.parquet --out-dir data/synth/res_null --source synthetic
