# Architecture

Author: Mokshit Sharma

```mermaid
flowchart LR
    FE[frontend: Next.js] --> API[api]
    ST[app.py: Streamlit] --> SRC
    API --> SRC[src: ml, dl, rl, regimes, backtest]
    ETL[src/etl and src/pipeline] --> DB[(DuckDB)]
    SRC --> DB
    SRC --> Models[(models)]
    Integrity[src/security] --> Models
```

See the README's system architecture section for more.
