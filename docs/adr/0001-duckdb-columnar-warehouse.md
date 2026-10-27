# ADR 0001: DuckDB as Embedded Columnar Time-Series Store

## Status
Accepted

## Context
Financial backtesting and technical analysis require high-throughput scanning across millions of OHLCV daily rows for 50+ tickers. Traditional row-oriented databases (PostgreSQL, SQLite) experience significant overhead when aggregating multi-year moving averages and covariance matrices.

## Options Considered
1. **PostgreSQL with TimescaleDB Extension:**
   - *Rejected:* Requires dedicated server hosting, network latency on analytical queries, high memory footprint.
2. **Raw Parquet Files with Pandas:**
   - *Rejected:* Lacks SQL analytical syntax, requires custom file-locking for daily ingestion writes, high memory usage when querying subsets.
3. **DuckDB Embedded Columnar Database:**
   - *Selected:* Single-file embedded zero-dependency format, vectorized execution engine, sub-millisecond aggregations on 10M+ rows, zero network overhead.

## Decision
Use DuckDB (`market.duckdb`) as the analytical time-series warehouse for historical price storage, indicator computation, and backtesting.
