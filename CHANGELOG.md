# Changelog

Software versions of Aurynix Apex. The **model version** (`apex-v1.0.0`, in `config.json`) is separate: it changes only when the model itself changes (new data or new settings).

## Unreleased

**Changed**
- **Model version:** renamed from `apex-v0.1.0` to `apex-v1.0.0`. This is a new label only: the saved model, its scores, and its test results are unchanged. Rows logged earlier keep the old label.
- **Postgres support:** the database layer now uses SQLAlchemy and psycopg 3. `DATABASE_URL` selects Postgres; without it, Apex uses local SQLite as before. The lead model, scoring, and API responses are unchanged, and older SQLite files gain the new `predictions.source` column automatically.
- `make run`, `make run-prod`, `make monitor`, and `make retrain` read `.env`.
- Streamlit demo: run times read "last run 2 min ago (7 Nov 2026, 00:48 Jerusalem time)", "Performance on real outcomes" is now "Performance on recorded outcomes", and on demo data a caption explains the score and the "vs. test" change is shown in a neutral color. The monitoring page explains PSI (Population Stability Index) and its thresholds above the drift table, and what the data quality table shows. The thresholds in that text come from `config.json`. The monitoring tables use the same field labels as the Score a lead tab ("Occupation", "Website visits", "Time per visit"), missing rates are shown as percentages, and the segment chart reads High, Medium, Low with its axis starting at 0. The Score a CSV table and download add the file's row number and the main input fields; the table shows time on website in minutes, while the download keeps seconds (`time_on_website`) so it can be uploaded again.
- Streamlit demo: the Aurynix logo replaces the emoji in the page header and browser tab.
- Streamlit demo: the new Aurynix logo and colours, from the brand kit v2.0.3 (`.streamlit/config.toml`), in light and dark.

**Fixed**
- Rejected requests are logged at 2,000 characters at most: a huge invalid request could otherwise fill the database.
- The Streamlit demo scored an uploaded CSV again on every click, which logged the same leads again.
- Parallel requests could fail with HTTP 500 (`cannot start a transaction within a transaction`): API threads shared one SQLite connection without taking turns. Database calls now hold a lock. Found by a load test; 1,000 parallel requests now succeed.

**Added**
- **Public demo protection**, off unless configured ([ADR-012](docs/decisions.md)): `X-API-Key` for `POST /outcomes` and `POST /monitoring/run` (`API_KEY`), rate limit (`RATE_LIMIT_PER_MINUTE`), batch limit (`MAX_BATCH_SIZE`, shown in `GET /model/info`), clean-up of visitor rows (`VISITOR_RETENTION_DAYS`, `MAX_VISITOR_ROWS`), and monitoring on one source only (`MONITORING_SOURCE`).
- Demo rows get fresh timestamps at most once a day, so the monitoring report never ages out.
- **Demo data** (`SEED_DEMO_DATA=true`): an empty database is filled once with 600 synthetic leads and outcomes (`make demo-seed-file`; no real rows), marked `source = 'demo_seed'` and ignored by `make retrain`, then monitoring runs once ([ADR-011](docs/decisions.md)).
- `GET /health/db` (database check) and a redirect from `/` to `/docs`. `/health` never touches the database.
- Free Render demo: `render.yaml`, `Dockerfile.render`, and the model in `deploy/models/` (`make deploy-model`). The demo waits for a sleeping API (`API_WAKE_SECONDS`), retries, and tells the user it is starting.
- Server sizing in `docs/deployment.md` (measured: API ~240 MB under load, training ~380 MB; 1 GB minimum, 2 GB comfortable).
- **Safe retraining** (`make retrain`): a new model replaces the saved one only if its PR-AUC is at least as good on the same held-out leads (real outcomes when available, otherwise a 20% holdout); the old model is archived in `models/archive/` ([ADR-010](docs/decisions.md)).

## v0.2.0 (2026-10-07)

**Added**
- **Real outcomes and performance monitoring**: every prediction returns a `prediction_id`; `POST /outcomes` records whether a lead converted; monitoring compares real PR-AUC and High-segment precision with the test results and sets `retrain_recommended` ([ADR-008](docs/decisions.md)). `make outcomes-demo`.
- **Second dataset: Bank Marketing** (UCI, 45,211 clients): the same pipeline with configuration only (`APEX_CONFIG=config_bank.json`). The leakage check catches `duration` by itself; test PR-AUC 0.359 (3.1× random); `make time-split` shows probabilities drift over time ([docs/bank_marketing.md](docs/bank_marketing.md), [ADR-009](docs/decisions.md)).
- **CI/CD** (GitHub Actions): lint and tests on every push and pull request; Docker image built on pull requests and pushed to `ghcr.io/aurynix/aurynix-apex` on `main` (`latest`, `sha-…`) and on version tags (`0.2.0`).
- Config-driven building blocks: download from Kaggle or a URL (nested zips), CSV format and target labels, leakage suspects, features (`presence_only`, `ratios`, `flags`, `bins`, `drop`), explanation labels and groups, MLflow experiment, optional model card.
- `CHANGELOG.md`; the API reports the software version from `pyproject.toml`.

**Changed**
- Removed unused dependencies (`xgboost`, `lightgbm`, `optuna`, `evidently`, `seaborn`, `pyarrow`, `python-multipart`; `shap` moved to dev): Docker image **3.51 GB → 1.49 GB**.
- Prediction responses include `prediction_id`.
- Config keys: `files.raw_leads` → `files.raw_data`, `source.kaggle_files` → `source.files`.

**Unchanged**
- The lead model: same data, settings, and results (test PR-AUC 0.787), version `apex-v0.1.0`.

## v0.1.0 (2026-10-06)

First complete version: lead scoring from data to monitoring ([BUILD_STEPS.md](BUILD_STEPS.md) phases 0–4).
- Data quality, cleaning, and a leakage audit (9 post-contact columns removed).
- Logistic Regression on 24 features from 7 lead fields; test PR-AUC 0.787, top 20% of leads hold 43% of buyers; calibrated probabilities; High / Medium / Low segments; per-lead reasons; model card.
- FastAPI service (`/predict/single`, `/predict/batch`, `/model/info`), prediction log, drift monitoring (PSI), Streamlit demo, Docker.
