# TailGraph

**Cascading Flight Delay & Aircraft Rotation Risk Predictor** — trained locally on **6.88M real 2025 US BTS flights** (`DuckDB` + `Parquet` + `LightGBM` + Conformal Quantile Regression) and served globally on **Vercel** (`FastAPI` + `React 19`) with **zero external databases**.

---

## Architecture: Train Local (US BTS), Serve Global on Vercel

1. **Offline Training on US BTS (`ml/`):**
   - Heavy data/ML dependencies (`duckdb`, `pandas`, `pyarrow`, `scikit-learn`, `mapie`, `lightgbm`, `airportsdata`) are isolated in `ml/requirements-train.txt`.
   - **Strict Transferability Constraint:** Zero airport codes (`ORIGIN`, `DEST`), carrier IDs, or tail registrations are used as model features. Only **10 route-agnostic, scale-invariant features** are engineered via $O(N \log N)$ DuckDB `RANGE` window functions with exact origin-to-UTC timezone conversion:
     - `prev_leg_arr_delay_min`
     - `turnaround_slack_min` (`sched_dep - prev_sched_arr`)
     - `effective_slack_min` (`sched_dep - prev_est_arr`)
     - `leg_number_of_day`
     - `origin_inbound_delay_rate_1h` (rolling 1-hour share of delayed arrivals at departure airport)
     - `origin_congestion_ratio` & `dest_congestion_ratio` (current 1-hour movements / airport baseline median)
     - `sched_block_min`, `hour_of_day`, `day_of_week`
   - Exports lightweight native LightGBM serving artifacts (`3.57 MB` total) into `api/artifacts/`: `model.txt` (`p50`), `model_p10.txt`, `model_p90.txt`, `model_delay15.txt`, `model_delay45.txt`, `calibration.json`, and `ablation_metrics.json`.

2. **Stateless Graph & Inference Layer (`api/` — Vercel Serverless `<250 MB`):**
   - Lean runtime `requirements.txt` contains **only** `fastapi`, `lightgbm`, `numpy`, `httpx`, and `pydantic` (verified at ~`125 MB` unzipped — well below Vercel's `250 MB` limit, with zero `duckdb`/`pandas`/`scikit-learn`).
   - Pure-Python `InMemoryRotationGraph` constructs `tail_num` chains (`Leg 1 → Leg 2 → Leg 3`) and `bisect`-indexed 1-hour airport congestion windows in milliseconds with `@lru_cache` TTL caching.
   - Unified `FlightDataSource` supporting:
     - **Replay Mode (Default Offline Demo):** Zero-cost bundled multi-hub disruption day (`api/data/replay_disruption_day.json`) with causal time-stepping (`POST /api/replay/step`).
     - **Global Live Mode:** 5-minute TTL-cached adapters for **FlightAware AeroAPI** (`AEROAPI_KEY`) and **AviationStack** (`AVIATIONSTACK_API_KEY`) keyed by global IATA hubs (`MEX`, `ICN`, `LHR`, `NRT`, `YYZ`).

3. **Minimalist UI (`frontend/` — React 19 + Vite + Tailwind CSS + `vercel.json`):**
   - Tail/flight/hub omni-search, horizontal aircraft rotation timeline with turnaround slack deficit/absorption connectors, calibrated `p10`–`p50`–`p90` CQR risk bars, Replay clock stepper, Hub Congestion Monitor, and Replay vs. Global Live toggle.
   - See [docs/UI_AND_DATA_GUIDE.md](docs/UI_AND_DATA_GUIDE.md) for a detailed walkthrough of how to read every indicator, chart, and metric in the UI.

---

## Benchmarks (Full-Year 2025 US BTS — 6,879,480 Flights)

Chronological out-of-time split (`4,484,213` train · `1,175,581` calibration · `1,219,686` test):

| Feature Set | AUC (>15m) | AUC (>45m) | Brier (>15m) | Median p50 MAE |
| :--- | :---: | :---: | :---: | :---: |
| 1. Schedule Only | `0.6203` | `0.6311` | `0.1713` | `26.45 min` |
| 2. + Rotation & Turnaround Slack | `0.7930` | `0.8317` | `0.1179` | `20.09 min` |
| **3. Full TailGraph (+ 1h Hub Congestion)** | **`0.8096`** | **`0.8474`** | **`0.1150`** | **`19.84 min`** |
| **Zero-Shot Unseen Hubs (`JFK`, `LAX`, `SFO`, 144,601 flights)** | **`0.7640`** | **`0.8053`** | **`0.1265`** | **`21.39 min`** |

---

## Quickstart

### 1. Setup Training Environment
```bash
uv venv --python 3.12 .venv-train
uv pip install --python .venv-train/bin/python -r ml/requirements-train.txt
```

### 2. Batch-Download Real US BTS Monthly CSVs (No Clicking Required)
```bash
# Download a date range (e.g., 3 summer months)
.venv-train/bin/python -m ml.download_bts --start 2025-06 --end 2025-08

# Or download a full year (extracts CSVs to ml/data/bts_raw/)
.venv-train/bin/python -m ml.download_bts --year 2025
```

### 3. Train & Export Lightweight Serving Artifacts
```bash
# Automatically detects ml/data/bts_raw/*.csv (or falls back to generated sample CSV)
.venv-train/bin/python -m ml.train

# Or specify an explicit CSV path / glob
.venv-train/bin/python -m ml.train --csv "ml/data/bts_raw/*.csv"
```

### 4. Run Tests & Local Dev Servers
```bash
# Run verification test suite
.venv-train/bin/pytest -v

# Terminal 1: FastAPI backend (port 8000)
.venv-train/bin/uvicorn api.index:app --reload --port 8000

# Terminal 2: React 19 + Vite frontend (port 5173, proxies /api -> 8000)
cd frontend && npm install && npm run dev
```

---

## API Endpoints

| Method | Endpoint | Description |
| :--- | :--- | :--- |
| `GET` | `/api/chain/{tail_num}` | Full daily rotation chain (`Leg 1 → Leg 2 → ...`), turnaround slack absorption, and calibrated `p10`/`p50`/`p90` risk |
| `GET` | `/api/flight/{flight_id}/risk` | Single-flight risk breakdown, 10 route-agnostic features, and upstream/downstream blast radius |
| `GET` | `/api/hub/{iata}/congestion` | Rolling 1-hour movement ratio, inbound delay share, hourly bank profile, and highest-risk departures |
| `POST` | `/api/replay/step` | Advance, rewind, or reset the offline Replay Mode disruption clock |
| `GET` | `/api/catalog` | Featured rotations, supported global hubs, and model calibration / ablation card |
| `GET` | `/api/health` | Runtime health check and loaded model metadata |

---

## Deploying to Vercel

1. Connect the repository in Vercel (build & routing are preconfigured in `vercel.json`).
2. *(Optional)* To enable live global telemetry in **Global Live Mode**, set one of the following Vercel Environment Variables:
   - `AEROAPI_KEY` — [FlightAware AeroAPI](https://www.flightaware.com/commercial/aeroapi/) (recommended for real global aircraft registrations)
   - `AVIATIONSTACK_API_KEY` — [AviationStack](https://aviationstack.com/)
3. Without an API key set, Replay Mode and the Global Hub Mirror work offline at zero cost.
