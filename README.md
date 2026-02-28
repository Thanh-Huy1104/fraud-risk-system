# Fraud Risk Scoring System (Production-Style Tabular ML)

This project builds a production-oriented **fraud risk scoring** pipeline for tabular data. It trains a LightGBM model, converts model scores into an **operations policy** (manual review queue), and serves decisions through a **FastAPI** endpoint returning `risk_score` + `action`.

The goal is **revenue impact**: minimize fraud loss while controlling operational review cost.

---

## Business framing

- **Label:** `Class = 1` → fraud, `Class = 0` → non-fraud
- **Action:** manual review queue (analyst investigates flagged transactions)
- **Cost model (configurable placeholders):**
  - False Negative (FN): missed fraud → `FN_COST = $200`
  - False Positive (FP): reviewing a legit transaction → `FP_COST = $10`
- **Objective:** maximize Expected Value (EV) of the policy:

\[
EV = -(FP \cdot FP\_COST + FN \cdot FN\_COST)
\]

---

## System overview

**Data → Model → Policy → Serving**

1) **Ingest**
- Raw CSV → Parquet → DuckDB table `transactions`

2) **Leakage-safe evaluation**
- Time-based split using `Time` into:
  - `train_transactions` (earliest 70%)
  - `val_transactions` (next 15%)
  - `test_transactions` (last 15%)

3) **Model**
- LightGBM (tabular workhorse)
- Key ablation that improved EV:
  - `min_child_samples=20` (better rare-event isolation)

4) **Policy**
- Manual review queue using **Top-K** ranked scores
- EV is computed under costs; best K can vary by day under realistic volume

5) **API**
- FastAPI `POST /score` returns:
  - `risk_score`
  - `action` ∈ {`approve`, `review`}
  - `threshold` (if using a threshold policy)

---

## Repository structure

- `pipelines/` — runnable scripts (ingest, split, training, policy evaluation)
- `src/fraud_risk/serving/` — FastAPI app
- `models/artifacts/` — exported model artifact(s)
- `reports/` — policy summaries / notes
- `data/` — raw/processed/duckdb (gitignored)

---

## Quickstart

### 1) Install
```bash
make setup