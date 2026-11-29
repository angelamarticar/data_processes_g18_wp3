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

Expected result: **`4 passed`**:
1. `test_population_and_wp1_wp2_targets` — Reconciles exact WP1/WP2 counts (`96,470` delivered + `2,971` quarantined = `99,441`, `6,534` late, `4,664` refund-eligible totaling `R$ 120,869.13`).
2. `test_wp2_silver_quality_gates` — Verifies physical/spatial invariants and zero `NaN`/`inf` values across all 76 checkout features.
3. `test_strict_checkout_feature_boundary` — Enforces zero overlap between checkout features and all 17 forbidden post-checkout columns (`order_approved_at`, `shipping_limit_date`, deliveries, reviews, targets).
4. `test_pit_rolling_features_match_bruteforce_oracle` — Independently recomputes 90d seller/corridor history (`delivered_ts < purchase_ts`), 14d open backlog, and 7d order volume by brute force on 50 random orders to mathematically prove zero temporal leakage.

---

### 7. Explore Generated Artifacts & Expected Benchmarks

Once `run_pipeline.py` finishes, the following folders are populated automatically:

- `data/` — `gold_orders_pit.parquet` (`96,470 × 128`) and `silver_orders_unlabelled.parquet` (`2,971` quarantined orders).
- `outputs/` — `phase1_gold_audit.json` through `phase5_explainability_and_mlops.json`, `monthly_regime_summary.csv`, `h1_nlp_audit_samples.csv`, out-of-sample prediction Parquet files, and `best_model_artifacts.joblib`.
- `figures/` — 10 publication-ready 300 DPI PNG figures used in `TEAM-WP3.pdf`.
- `notebooks/WP3_Olist_Late_Delivery.ipynb` — Interactive walkthrough notebook (launch with `uv run jupyter lab` or open in VS Code).

#### Reference Benchmarks (Verify Your Reproduction)

All random seeds are fixed (`seed=42`). Your reproduced JSON files in `outputs/` should match these verified values:

| Phase | Metric | Verified Benchmark |
| :--- | :--- | :--- |
| **Phase 1 — Gold PIT Dataset** | Labelled Gold / Quarantined Silver | `96,470` / `2,971` (`99,441` total) |
| **Phase 1 — Targets** | `is_late` / `is_refund_eligible` (`>3d`) | `6,534` (`6.77%`) / `4,664` (`4.83%`, `R$ 120,869.13`) |
| **Phase 1 — Schema** | Strictly checkout-safe features | `76` (`70` numeric + `6` categorical; `0` leaked) |
| **Phase 2 — H1 (Delays -> Reviews)** | Adjusted `>3d` ATE / PT NLP delay blame | `+64.7 pp` (`OR = 31.1x`) / `73.2%` delay vs `2.5%` defect-only |
| **Phase 2 — H3 (Persistence)** | Shock-adj. lag-1 Spearman (`handoff` / `corridor`) | `0.44` / `0.40`; `72.1%` of delays failed purely in carrier transit |
| **Phase 2 — H4 (Expectation Effect)** | Equal `17–19d` transit rating / FE `>3d` penalty | `4.12★` On-Time vs `1.90★` `>3d` Late / `-1.79★` (~77 actual days) |
| **Phase 3 — Model Winner (H2)** | `Logistic_Regression` Val / Untouched OOT Test AUC | `0.7330` / `0.7069` (Platt ECE `0.00831`, Top-10% Refund `R$` `36.9%`) |
| **Phase 3 — Challenger & Heuristic** | `LightGBM` / `Heuristic_Distance` OOT Test AUC | `0.6995` / `0.4006` (collapses when SP promises cut to `10.1d`) |
| **Phase 3 — 10-Mo Rolling CV** | Monthly-retrained `Logistic_Regression` Avg AUC | `0.681 ± 0.065` (Avg Top-10% Refund `R$` `32.6%`) |
| **Phase 4 — Policy D (`P × Freight`, Top-10%)** | 10-Mo Cycle Net Cash after AWS (`150k` orders/mo) | **`R$ 25,741/mo`** (`95% CI: R$ 21,698 – R$ 29,689/mo`), `39.4%` Refund `R$` |
| **Phase 4 — Reputation & Break-Even** | Avoided 1–2★ reviews/mo / Break-even conv. drop | `~646` reviews/mo / `6.4%` conversion drop (`8/10` months profitable) |
| **Phase 5 — Explainability & Drift** | LR vs LightGBM 12-signal Spearman / First PSI alert | `ρ = 0.580` (`p = 0.048`), #1 Promise Slack (`25.4%`) / **June 2018** (`PSI = 0.27 > 0.20`) |

*(Serving latency benchmarks in `phase3_model_comparison.json` naturally vary slightly by CPU hardware, typically `< 0.05 ms` p95 for Logistic Regression and `< 1 ms` for LightGBM against the `150 ms` checkout SLA.)*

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
│       ├── config.py                        # Central paths, split dates, business params, 76 features & SHAP groups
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
│       └── explainability/                  # Phase 5: 12-signal grouped SHAP, TP/TN/FN waterfalls, cold-start & PSI
│           ├── shap_analysis.py
│           └── plots.py
├── scripts/                                 # Thin phase CLI runners (44–147 lines each)
│   ├── 01_build_gold_pit_dataset.py
│   ├── 02_validate_hypotheses.py
│   ├── 03_train_compare_models.py
│   ├── 04_business_threshold.py
│   ├── 05_explainability_errors.py
│   └── build_executive_notebook.py
├── tests/
│   └── test_pit_and_quality.py              # Automated WP2 quality gates & brute-force PIT oracle tests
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
