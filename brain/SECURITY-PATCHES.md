# Security patches

Author: Mokshit Sharma

## 2026-11-06

| File | Issue type | Fix |
|---|---|---|
| `.gitignore` | Sensitive and generated types not fully covered | Added missing patterns. |
| `requirements.txt`, local `.venv` | Python advisories | Same-major upgrades: certifi, gitpython, pyjwt, requests, scikit-learn, setuptools, streamlit, torch, tornado, tqdm, transformers, urllib3. |
| `frontend/package.json`, lock file | `next` critical, `sharp` and `source-map-js` high | `next` 16.3.1 to 16.4.5, and `npm audit fix`. |

Tests before and after: 104 passed, 0 failed.

## Secret scan

No tracked sensitive files. `frontend/.env.local` is ignored by git and was not opened in the final review. `tests/test_api.py:241` holds a fake header value.

## Remaining risks

| Risk | Severity | Reason not fixed |
|---|---|---|
| `filelock`, `lxml`, `pillow`, `pytest` and `transformers` advisories | High until assessed | Fixes need major upgrades. |
| `torch` and `scikit-learn` jumped several minor versions | Medium | Saved models may need checking, because tests may not load every real model. |
| `requirements-pipeline.txt`, `requirements-streamlit.txt` and `requirements-dev.txt` were not changed | Medium | They may still pin older versions; needs review. |
| The Next.js upgrade has not been built | Medium | Builds were skipped in this pass. |
| `SENSEI_SKIP_MODEL_HASH` can disable model integrity checks | Medium | Keep it unset in production. |
| 49 tracked generated files, including models | Low | See `_reports/Sensei_untrack.txt`; not run. |

## Keys to rotate

None exposed through git.

## Repository history

24 commits match the attribution trailer search. Recommended mode: fresh.

## 2026-11-06, model smoke test

`tests/test_model_smoke.py` loads each non-empty model and runs one prediction: 7 of 7 pass on the upgraded versions, so the pins were not restored. `models/lstm.pt`, `tcn.pt`, `ml_model.pkl` and `ppo_agent.zip` are empty files, absent from the hash manifest and unreferenced in `src` and `api`, so they cannot load on any version. `requirements-pipeline.txt` and `requirements-streamlit.txt` now match. PPO files emit a warning that they were saved by a newer Stable-Baselines3 than the installed 2.3.2. Full suite: 111 passed.
