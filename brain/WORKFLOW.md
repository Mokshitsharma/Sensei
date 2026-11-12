# Workflow

Author: Mokshit Sharma

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt -r requirements-dev.txt
.venv/Scripts/python -m pytest -q
```

Frontend: `cd frontend && npm ci && npm run dev`. Branch on 2026-11-06: `hardening-gaps`. CI: `ci.yml`, `deploy-aws.yml`, `ingest.yml`. Release process: TBD – needs owner input.
