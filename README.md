# 1-Day-Ahead Retail POS Sales Forecasting

A reproducible, leak-free Python forecasting pipeline (`run work/notebooks/w05_model.ipynb and work/notebooks/w06_validation_audit.ipynb in Jupyter or Google Colab`) and research case study evaluating a 6-feature Poisson gradient-boosted tree (GBDT) model against transparent calendar baselines for daily SKU-store unit demand.

- **Live Research Paper:** https://manutdazm10-dev.github.io/Flyrank-ml-azm/
- **Repository:** https://github.com/manutdazm10-dev/Flyrank-ml-azm

---

## What It Does & Who It's For

- **What it does:** Generates a synthetic daily retail POS dataset (weekend, payday, promo spike, and zero-sale rules), enforces strictly causal lag/rolling features, runs a target-day perturbation leakage check, trains a pooled 6-feature Poisson GBDT model, and evaluates 1-day-ahead unit demand predictions using WMAPE on a strict chronological holdout.
- **Who it's for:** ML engineers, data scientists, and technical reviewers looking for a clean, auditable template for intermittent count forecasting and leakage verification—framed around the timing and demand-allocation problem from the FlyRank ML internship lane.

*(Scope note: Outputs unit demand forecasts and evaluation metrics only. It does not compute reorder quantities, safety stock, or automated stock alerts.)*

---

## Architecture Sketch

```text
Synthetic POS Data (10,920 rows: 20 SKU-store series × 546 days)
        │
        ▼
Causal Feature Engineering (7-day lag warm-up excluded)
  • lag_7 (t-7) & 7-day rolling mean ending at t-1
  • Calendar / promo features (defined in run_experiment.py)
        │
        ▼
Target-Day Perturbation Leakage Check
  • Positive control: deliberately leaky setup → FLAGGED
  • Shifted causal setup (≤ t-1)             → PASSED
        │
        ▼
Chronological Split (no random shuffling)
  • Train:   511 days (10,220 rows)
  • Holdout:  28 days (560 rows, June 3 – June 30, 2026)
        │
        ▼
Model Comparison & WMAPE Evaluation
  • 6-feature Poisson GBDT vs. 4-week same-weekday avg vs. naive t-7
```

---

## Setup (From Scratch)

```bash
# 1. Clone the repository
git clone [https://github.com/manutdazm10-dev/Flyrank-ml-azm.git](https://github.com/manutdazm10-dev/Flyrank-ml-azm.git)
cd Flyrank-ml-azm

# 2. Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate        # macOS / Linux
# .venv\Scripts\activate         # Windows PowerShell

# 3. Install dependencies
pip install -r requirements.txt
```

*(If your environment does not use a `requirements.txt`, install `pandas`, `numpy`, and `scikit-learn` / `lightgbm` matching your imports in `run_experiment.py`.)*

---

## Usage Examples

Run the end-to-end pipeline, leakage check, and holdout evaluation:

```bash
python run_experiment.py
```

Supporting internship notebooks in `work/notebooks/`:
- `w01_research_question.ipynb` — Problem definition and research question framing
- `w02_ml_task_framing.ipynb` — ML task framing and target/label contract
- `w04_signal_audit.ipynb` — Signal audit and feature/data quality checks
- `w07_action_playbook.ipynb` — Action playbook, 5-minute demo outline, and shareable cuts

---

## v2 Evaluation Results

All models were evaluated on the identical 28-day chronological holdout (**560 rows** across 20 SKU-store series, June 3 – June 30, 2026) using **WMAPE** (total absolute error ÷ total units sold), which avoids division-by-zero on zero-sale days and weights errors by volume.

| Model / Baseline | Holdout WMAPE | Difference vs. Poisson GBDT |
| --- | ---: | ---: |
| **6-feature Poisson GBDT** | **19.06%** | — |
| Same-weekday 4-week average | 25.07% | +6.01 pp |
| Naive `t-7` baseline | 31.28% | +12.22 pp |

- **Rolling-window stability:** Across six consecutive overlapping 28-day windows, the 6-feature Poisson GBDT beat the 4-week same-weekday average by **5.89 to 7.46 percentage points** in every window.
- **Leakage check:** Target-day perturbation flagged the deliberately leaky positive control immediately and passed after shifting lags/rolling windows to `t-1` or earlier.

---

## Limitations

1. **Synthetic data gap:** Controlled synthetic data enables clean leakage testing, but omits real POS complications such as stockout-censored demand, price changes, returns, and unmodeled store shocks.
2. **Volume-weighted metric:** WMAPE was not broken out separately for slow-moving SKUs, which matters for dead-stock detection.
3. **Baseline coverage:** Benchmarked against naive `t-7` and 4-week same-weekday averages; classical seasonal models (ETS, SARIMA) and simple moving averages were not evaluated.
4. **Scope boundary:** Single 1-day-ahead horizon producing unit demand estimates only—not reorder quantities, safety stock, or stock alerts.
5. **Overlapping rolling windows:** Rolling-window checks share history within the same 546-day series, demonstrating stability over time rather than independent datasets.

---

## Acknowledgments

Built on the [FlyRank](https://flyrank.ai) ML / AI Internship lane.
