PYTHON ?= python

.PHONY: test backtest stats eval bench lint fmt clean

test:
	$(PYTHON) -m pytest tests/ -v

backtest:
	$(PYTHON) scripts/backtest_walkforward.py --db data/market.duckdb

stats:
	$(PYTHON) scripts/backtest_stats.py

eval: backtest stats

bench:
	$(PYTHON) scripts/benchmark_pipeline.py --repeats 5

lint:
	$(PYTHON) -m ruff check src api scripts tests

clean:
	rm -rf .pytest_cache results/runs/*/__pycache__
