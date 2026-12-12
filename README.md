# Predicting Late Deliveries at Checkout — Olist E-Commerce (WP3: Data Science)

**Team 18** — Master in Data Science, Universidad Politécnica de Madrid (UPM)  
Andrea López Cerro, Ángela Martínez Carrasco, Mario Fernández Fernández, Pablo Bolaños Martínez, Javier Sánchez Mayoral

---

## Overview

This repository contains the modular, end-to-end reproducible Data Science pipeline for **Work Package 3 (WP3)** of the *Data Processes* course project.

At checkout, the system estimates the probability that an Olist marketplace order will arrive after its promised delivery date (within a `< 150 ms` production SLA) so Operations can route the highest-risk orders into **Playbook A** (a dynamic 3–5 day promise buffer, 24h seller dispatch alert, and proactive buyer communication) to protect cash freight refunds (`> 3 days late`, `R$ 120.9k` baseline) and marketplace ratings (`4.29★` on-time vs. `2.27★` late).

Only source code, tests, dependency lockfiles, and the walkthrough notebook are versioned in Git. Raw Kaggle datasets, intermediate Parquet tables, serialized models, JSON reports, and 300 DPI figures are regenerated deterministically on your machine by following the steps below.

---

## Full Reproduction Guide (From Scratch)

### 1. Prerequisites

Install **Git** and **[uv](https://docs.astral.sh/uv/)** (fast Python package & environment manager). You do **not** need to install Python 3.12 manually — `uv sync` downloads the pinned Python 3.12 runtime and exact locked dependencies from `uv.lock` automatically.

- **Windows (PowerShell):**
  ```powershell
  powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
  ```
- **macOS / Linux:**
  ```bash
  curl -LsSf https://astral.sh/uv/install.sh | sh
  ```

Verify `uv` is available:
```bash
uv --version
```

---

### 2. Clone the Repository

```bash
git clone https://github.com/javisan17/data_processes_g18_wp3.git
cd data_processes_g18_wp3
```

---

### 3. Download the Dataset and Place It in `data/raw/`

1. Download the **Brazilian E-Commerce Public Dataset by Olist** from Kaggle:  
   https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce
2. Unzip the downloaded archive (`archive.zip`) and place all **9 CSV files** directly inside the `data/raw/` folder at the root of this repository:

```text
data_processes_g18_wp3/
└── data/
    └── raw/
        ├── olist_customers_dataset.csv
        ├── olist_geolocation_dataset.csv
        ├── olist_order_items_dataset.csv
        ├── olist_order_payments_dataset.csv
        ├── olist_order_reviews_dataset.csv
        ├── olist_orders_dataset.csv
        ├── olist_products_dataset.csv
        ├── olist_sellers_dataset.csv
        └── product_category_name_translation.csv
```

> **Tip:** Alternatively, you may place Kaggle's unopened `archive.zip` directly inside `data/raw/` without unzipping — `src/olist_wp3/data/loader.py` detects and reads it automatically if the unpacked CSVs are not found.

---

### 4. Install Exact Locked Dependencies

From the root directory of the cloned repository:

```bash
uv sync
```

This creates an isolated `.venv/` with Python 3.12, installs the exact dependency versions locked in `uv.lock`, and installs the local `olist_wp3` package in editable mode.

---

### 5. Re-run the Complete Pipeline (Phases 1 to 5 + Notebook)

Run a single command to rebuild every dataset, hypothesis test, model benchmark, business simulation, SHAP explanation, 300 DPI figure, and the walkthrough notebook:

```bash
uv run python run_pipeline.py
```

- **Typical runtime:** ~5–8 minutes on a standard laptop CPU (most time is spent in Phase 3 training 5 candidate models + 10-month rolling CV + latency benchmarks).
- **Run specific phases only** (optional):
  ```bash
  uv run python run_pipeline.py --phases 1 2
  uv run python run_pipeline.py --phases 3 4 5 --skip-notebook
  ```
- **Or execute individual phase scripts directly:**
  ```bash
  uv run python scripts/01_build_gold_pit_dataset.py
  uv run python scripts/02_validate_hypotheses.py
  uv run python scripts/03_train_compare_models.py
  uv run python scripts/04_business_threshold.py
  uv run python scripts/05_explainability_errors.py
  uv run python scripts/build_executive_notebook.py
  ```

---

### 6. Run Automated Data Quality & Anti-Leakage Tests

After Phase 1 has generated `data/gold_orders_pit.parquet`, verify all WP2 data quality gates and the brute-force point-in-time anti-leakage oracle:

```bash
uv run pytest -v
```

Expected result: **`5 passed`**:
1. `test_population_and_wp1_wp2_targets` — Reconciles exact WP1/WP2 counts (`96,470` delivered + `2,971` quarantined = `99,441`, `6,534` late, `4,664` refund-eligible totaling `R$ 120,869.13`).
2. `test_wp2_silver_quality_gates` — Verifies physical/spatial invariants and zero `NaN`/`inf` values across all 81 checkout features.
3. `test_strict_checkout_feature_boundary` — Enforces zero overlap between checkout features and all 17 forbidden post-checkout columns (`order_approved_at`, `shipping_limit_date`, deliveries, reviews, targets).
4. `test_signal_groups_partition_features` — Ensures the 12 SHAP signal groups cover every checkout feature exactly once.
5. `test_pit_rolling_features_match_bruteforce_oracle` — Independently recomputes 90d seller/corridor history (`delivered_ts < purchase_ts`), 14d open backlog, 7d/30d order volume, and 30d overdue-undelivered counts and shrunk rates (seller, corridor, global: promise expired in `[t-30d, t)` and not delivered by `t`) by brute force on 50 random orders to mathematically prove zero temporal leakage.

---

### 7. Explore Generated Artifacts & Expected Benchmarks

Once `run_pipeline.py` finishes, the following folders are populated automatically:

- `data/` — `gold_orders_pit.parquet` (`96,470 × 136`) and `silver_orders_unlabelled.parquet` (`2,971` quarantined orders).
- `outputs/` — `phase1_gold_audit.json` through `phase5_explainability_and_mlops.json`, `monthly_regime_summary.csv`, `h1_nlp_audit_samples.csv`, out-of-sample prediction Parquet files, and `best_model_artifacts.joblib`.
- `figures/` — 10 publication-ready 300 DPI PNG figures used in `TEAM-WP3.pdf`.
- `notebooks/WP3_Olist_Late_Delivery.ipynb` — Interactive walkthrough notebook (launch with `uv run jupyter lab` or open in VS Code).

#### Reference Benchmarks (Verify Your Reproduction)

All random seeds are fixed (`seed=42`). Your reproduced JSON files in `outputs/` should match these verified values:

| Phase | Metric | Verified Benchmark |
| :--- | :--- | :--- |
| **Phase 1 — Gold PIT Dataset** | Labelled Gold / Quarantined Silver | `96,470` / `2,971` (`99,441` total) |
| **Phase 1 — Targets** | `is_late` / `is_refund_eligible` (`>3d`) | `6,534` (`6.77%`) / `4,664` (`4.83%`, `R$ 120,869.13`) |
| **Phase 1 — Schema** | Strictly checkout-safe features | `81` (`75` numeric + `6` categorical; `0` leaked) |
| **Phase 2 — H1 (Delays -> Reviews)** | Adjusted `>3d` ATE / PT NLP delay blame | `+64.7 pp` (`OR = 31.1x`) / `73.2%` delay vs `2.5%` defect-only |
| **Phase 2 — H3 (Persistence)** | Shock-adj. lag-1 Spearman (`handoff` / `corridor`) | `0.44` / `0.40`; `72.1%` of delays failed purely in carrier transit |
| **Phase 2 — H4 (Expectation Effect)** | Equal `17–19d` transit rating / FE `>3d` penalty | `4.12★` On-Time vs `1.90★` `>3d` Late / `-1.79★` (~77 actual days) |
| **Phase 3 — Model Winner (H2)** | `Logistic_Regression` Val / Untouched OOT Test AUC | `0.7478` / `0.7103` (Platt ECE `0.01016`, Top-10% Refund `R$` `36.9%`) |
| **Phase 3 — Challenger & Heuristic** | `LightGBM` / `Heuristic_Distance` OOT Test AUC | `0.6535` / `0.4006` (collapses when SP promises cut to `10.1d`) |
| **Phase 3 — 10-Mo Rolling CV** | Monthly-retrained `Logistic_Regression` Avg AUC | `0.683 ± 0.061` (Avg Top-10% Refund `R$` `32.7%`) |
| **Phase 4 — Policy D (`P × Freight`, daily trailing p90)** | 10-Mo Cycle Net Cash after AWS (`150k` orders/mo) | **`R$ 28,771/mo`** (`95% CI: R$ 24,498 – R$ 32,938/mo`), `45.2%` Refund `R$` |
| **Phase 4 — Reputation & Break-Even** | Avoided 1–2★ reviews/mo / Break-even conv. drop | `~811` reviews/mo / `6.04%` conversion drop (best policy in `8/10` months) |
| **Phase 5 — Explainability & Drift** | LR vs LightGBM 12-signal Spearman / First PSI alert | `ρ = 0.678` (`p = 0.015`), #1 Promise Slack (`22.6%`) / **June 2018** (`PSI = 0.27 > 0.20`) |

*(Serving latency benchmarks in `phase3_model_comparison.json` naturally vary slightly by CPU hardware, typically `< 0.05 ms` p95 for Logistic Regression and `< 1 ms` for LightGBM against the `150 ms` checkout SLA.)*

---

### 8. Optional: Local Scalability Simulation (Training Volume & Concurrent Scoring)

The production deployment follows the WP2 architecture in the project report (FastAPI on ECS Fargate, ElastiCache/Redis feature store, monthly retraining in the nightly batch). `scripts/06_scalability_benchmark.py` is only a small **local simulation** that gives order-of-magnitude estimates: how training time grows with data volume and how a scoring service behaves under simultaneous requests. It is **not** part of `run_pipeline.py`: it takes ~11 minutes and its timings depend on the machine. It needs Phases 1 and 3 outputs and the `bench` dependency group:

```bash
uv sync --group bench
uv run python scripts/06_scalability_benchmark.py           # full run (~11 min)
uv run python scripts/06_scalability_benchmark.py --quick   # smoke run (~4 min)
```

Outputs: `outputs/phase6_scalability_benchmark.json` (with machine metadata) and `figures/fig_p6_scalability.png`.

- **Training:** times the PIT feature build on 10–100% of the real orders, and Logistic Regression / LightGBM fits from 10k rows up to 1.8M (one year at the WP2 volume of 150k orders/month; rows beyond the real 96k are resampled with replacement). A size is skipped, and recorded as skipped, if its memory estimate exceeds 80% of the free RAM.
- **Serving:** starts a local FastAPI + uvicorn scoring service (`src/olist_wp3/scalability/serving.py`) with the OOT test orders held in memory in place of Redis, and sends 1–64 concurrent keep-alive clients (spread over up to 4 client processes) with 1 and 4 workers. `/score/{order_id}` (shown as `/score` below) is the fast dot-product path; `/score_sklearn/{order_id}` runs `Pipeline.predict_proba` on a one-row DataFrame. Both return the same Platt-calibrated probability (checked to `< 1e-16`).

Estimates from one local run on a 4-core / 8-thread AMD laptop with 15 GB RAM (only ~2.2 GB free during the run), Windows 11, Python 3.12:

| Benchmark | Result |
| :--- | :--- |
| PIT feature build, all 99,441 orders | `53 s`; grows as `N^1.08` → ~`18 min` extrapolated for 1.8M orders |
| Logistic Regression fit, 96k / 200k rows | `4.7 s` / `13.3 s`; grows as `N^1.05` → ~`2 min` extrapolated for 1.8M |
| LightGBM fit (150 trees), 96k / 200k rows | `2.5 s` / `5.4 s`; `N^0.66` (fixed overheads dominate at these sizes, so extrapolation is optimistic) |
| 500k / 1M / 1.8M rows | **Skipped: not enough free RAM** (LR peaks at +634 MB for 200k rows; ~5.7 GB estimated for 1.8M) |
| `/score`, 1 worker, 1 → 64 clients | p95 `1.4 ms` → `68 ms`; ~`900–1,350 req/s` |
| `/score`, 4 workers, 64 clients | p95 `72 ms`; up to `2,578 req/s` (client and server share the same 4 cores) |
| `/score_sklearn`, 1 worker | ~`40–60 req/s`; p95 above the 150 ms SLA from 8 clients (`243 ms`), `1.6 s` at 64 |
| `/score_sklearn`, 4 workers | up to `147 req/s`; p95 above the SLA from 8 clients (`196 ms`), `727 ms` at 64 |

Against the WP2 design load (0.4 scoring requests/s on average, bursts of up to 45 req/s at the Black Friday peak), one local worker on the fast path served ~1,200 req/s, and its single-client p95 (1.4 ms) fits the 10 ms inference budget of the WP2 latency breakdown; the sklearn path (19 ms) does not. Extrapolated monthly retraining on one year of orders (~18 min feature build + ~2 min fit) fits the nightly batch. These are local estimates: client and server share the same cores, and there is no network, load balancer or Redis in the path, so they do not replace the production p95 measured in shadow mode.

### 9. WP4 Prototype: Checkout API, Operations & Monitoring

[`src/olist_wp3/exploitation/`](src/olist_wp3/exploitation/README.md) replays the OOT test (Jun–Aug 2018) through the checkout decision engine (Phase 4 Policy D, daily trailing p90 cutoff, Playbook B fallback) into Gold tables in Parquet + DuckDB, and serves them through:
- `POST /score`, documented in Swagger at `http://127.0.0.1:8000/docs`;
- a Streamlit app with Operations, Seller and Monitoring views.

The build stops unless it reproduces Phase 4 exactly: `10.58%` flagged, `44.69%` refund capture, `R$ -5,844/mo`. A/B groups, the Playbook A effect and Operations overrides are simulated and marked as such.

```bash
uv sync --group bench --group wp4 --group dev
uv run python scripts/07_build_wp4_replay.py                 # Gold tables + reconciliation (~70 s)
uv run uvicorn olist_wp3.scalability.serving:app             # API -> http://127.0.0.1:8000/docs
uv run streamlit run src/olist_wp3/exploitation/ui/app.py    # UI  -> http://localhost:8501
uv run python scripts/08_wp4_screenshots.py                  # PNGs -> outputs/wp4_screenshots/
```

See the [prototype README](src/olist_wp3/exploitation/README.md) for the tables, the views and what is simulated.

---

## Modular Repository Structure

```text
data_processes_g18_wp3/
├── pyproject.toml                           # uv package definition (olist_wp3, Python 3.12)
├── uv.lock                                  # Locked dependency versions for exact reproducibility
├── run_pipeline.py                          # Single CLI orchestrator (`--phases 1..5`)
├── README.md                                # Reproduction guide & verified benchmarks
├── .gitignore                               # Excludes .venv, raw CSVs, and regenerated outputs/figures
├── src/
│   └── olist_wp3/                           # Reusable modular Python package (SRP & DRY)
│       ├── config.py                        # Central paths, split dates, business params, 81 features & SHAP groups
│       ├── metrics.py                       # Shared ROC-AUC, PR-AUC, Brier, ECE, Top-k capture & PSI drift
│       ├── plotting.py                      # Shared Team 18 palette & 300 DPI matplotlib styling
│       ├── data/                            # Phase 1: CSV loader, WP2 Silver rules, O(N log N) PIT rolling features
│       │   ├── loader.py
│       │   ├── silver.py
│       │   └── pit_features.py
│       ├── hypotheses/                      # Phase 2: H1 (logit+SHAP+PT NLP), H3 (persistence), H4 (FE OLS)
│       │   ├── h1_reviews.py
│       │   ├── h3_persistence.py
│       │   ├── h4_expectations.py
│       │   └── plots.py
│       ├── modeling/                        # Phase 3: 5 candidates, Platt/isotonic calibration, latency, 10m rolling CV
│       │   ├── candidates.py
│       │   ├── rolling_cv.py
│       │   └── plots.py
│       ├── business/                        # Phase 4: R$/1-2★ cost matrix, 4 policies, bootstrap CIs & sensitivity
│       │   ├── economics.py
│       │   └── plots.py
│       ├── explainability/                  # Phase 5: 12-signal grouped SHAP, TP/TN/FN waterfalls, cold-start & PSI
│       │   ├── shap_analysis.py
│       │   └── plots.py
│       ├── scalability/                     # Optional: training-volume timing, FastAPI scoring service, load generator
│       │   ├── training.py
│       │   ├── serving.py                   # Also mounts the WP4 POST /score router
│       │   ├── load.py
│       │   └── plots.py
│       └── exploitation/                    # WP4 prototype: OOT replay, Gold tables, POST /score, Streamlit UI (README inside)
│           ├── data/                        # Sources, Gold builders, KPI SQL, DuckDB repository
│           ├── logic/                       # Policy, decision engine, reasons, dispatch, simulation, monitoring
│           ├── api.py
│           ├── replay.py
│           └── ui/
├── scripts/                                 # Thin phase CLI runners (+ optional 06 scalability benchmark)
│   ├── 01_build_gold_pit_dataset.py
│   ├── 02_validate_hypotheses.py
│   ├── 03_train_compare_models.py
│   ├── 04_business_threshold.py
│   ├── 05_explainability_errors.py
│   ├── 06_scalability_benchmark.py         # Optional (uv sync --group bench)
│   ├── 07_build_wp4_replay.py               # WP4 replay + Gold tables (uv sync --group wp4)
│   ├── 08_wp4_screenshots.py                # WP4 view screenshots (Playwright + Chrome)
│   └── build_executive_notebook.py
├── tests/
│   ├── test_pit_and_quality.py              # Automated WP2 quality gates & brute-force PIT oracle tests
│   └── test_wp4.py                          # /score vs replay, fallback, SHAP, simulation, reconciliation
├── notebooks/
│   └── WP3_Olist_Late_Delivery.ipynb        # Self-contained executive walkthrough notebook
└── data/
    └── raw/
        └── .gitkeep                         # Place the 9 Olist Kaggle CSVs here
```

---

## Production Recommendation

**DEPLOY (Phased Rollout):**
1. Deploy Regularized Logistic Regression (`~0.01 ms` p95) ranking by Expected Refund Exposure (`P(late) × freight_value_brl`) inside WP1's rolling 10% Playbook A capacity cap.
2. Execute a **2-week Shadow Mode** verifying Redis feature parity (`< 1%` fallback), followed by a **4-week randomized A/B pilot in WP4** to measure live checkout conversion elasticity (H4) and Playbook A resolution effectiveness (`α`).
3. Enforce **monthly mature-label retraining** alongside WP2's automated **`PSI > 0.20` drift gate** (which fired in June 2018, two months ahead of Olist's August static promise cut).
4. Re-evaluate the LightGBM challenger once WP2 external carrier/weather/routing feeds enter production.
