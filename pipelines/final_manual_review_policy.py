import duckdb
import lightgbm as lgb
import numpy as np

DB_PATH = "data/duckdb/fraud.duckdb"

LABEL = "Class"
FEATURES = [f"V{i}" for i in range(1, 29)] + ["Amount"]
TIME_COL = "Time"

# Cost model (manual review)
FN_COST = 200.0
FP_COST = 10.0

# Operational constraint
MAX_K_PER_DAY = 300

# How many K values to test (1..MAX_K). Step keeps it fast.
K_STEP = 25

SECONDS_IN_DAY = 86400


def topk_ev(y_true: np.ndarray, scores: np.ndarray, k: int):
    k = min(k, len(y_true))
    idx = np.argsort(scores)[::-1][:k]
    tp = int(y_true[idx].sum())
    total_pos = int(y_true.sum())
    fp = k - tp
    fn = total_pos - tp
    ev = -(fp * FP_COST + fn * FN_COST)
    precision = tp / k if k else 0.0
    recall = tp / total_pos if total_pos else 0.0
    return {"k": k, "ev": ev, "tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall}


def main():
    con = duckdb.connect(DB_PATH)

    # Load full timeline for daily policy execution
    cols_all = ", ".join([TIME_COL] + FEATURES + [LABEL])
    df_all = con.execute(f"SELECT {cols_all} FROM transactions").df()

    # Train using train/val split with early stopping (stable + fast)
    cols_tv = ", ".join(FEATURES + [LABEL])
    df_train = con.execute(f"SELECT {cols_tv} FROM train_transactions").df()
    df_val = con.execute(f"SELECT {cols_tv} FROM val_transactions").df()

    con.close()

    X_train = df_train[FEATURES]
    y_train = df_train[LABEL].astype(int).to_numpy()
    X_val = df_val[FEATURES]
    y_val = df_val[LABEL].astype(int).to_numpy()

    print("=== Training ===")
    print(f"Train rows={len(y_train):,} positives={int(y_train.sum()):,}")
    print(f"Val   rows={len(y_val):,} positives={int(y_val.sum()):,}\n")

    model = lgb.LGBMClassifier(
        objective="binary",
        learning_rate=0.05,
        num_leaves=64,
        min_child_samples=20,   # WINNING PARAM
        n_estimators=4000,
        random_state=42,
        n_jobs=1,
    )
    model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        eval_metric="auc",
        callbacks=[lgb.early_stopping(100, verbose=False)],
    )

    # Score full data
    scores_all = model.predict_proba(df_all[FEATURES])[:, 1]
    y_all = df_all[LABEL].astype(int).to_numpy()
    day_bucket = (df_all[TIME_COL].to_numpy() // SECONDS_IN_DAY).astype(int)

    print("=== Final Manual Review Policy ===")
    print(f"Costs: FN_COST={FN_COST}, FP_COST={FP_COST}")
    print(f"Constraint: MAX_K_PER_DAY={MAX_K_PER_DAY}, K_STEP={K_STEP}\n")

    # Evaluate each day and choose best K within capacity
    policy_rows = []
    for day in sorted(np.unique(day_bucket)):
        mask = day_bucket == day
        y_day = y_all[mask]
        s_day = scores_all[mask]
        rows = int(mask.sum())
        frauds = int(y_day.sum())

        if rows == 0:
            continue

        best = None
        for k in range(K_STEP, MAX_K_PER_DAY + 1, K_STEP):
            res = topk_ev(y_day, s_day, k)
            if best is None or res["ev"] > best["ev"]:
                best = res

        tmin = float(df_all.loc[mask, TIME_COL].min())
        tmax = float(df_all.loc[mask, TIME_COL].max())

        print(
            f"DayBucket={day} time=[{tmin:.0f},{tmax:.0f}] rows={rows:,} frauds={frauds} | "
            f"Choose Top-{best['k']}: EV={best['ev']:.0f} tp={best['tp']} fp={best['fp']} fn={best['fn']} "
            f"precision={best['precision']:.3f} recall={best['recall']:.3f}"
        )

        policy_rows.append(
            (
                int(day),
                int(rows),
                int(frauds),
                int(best["k"]),
                float(best["ev"]),
                int(best["tp"]),
                int(best["fp"]),
                int(best["fn"]),
                float(best["precision"]),
                float(best["recall"]),
            )
        )

    # Optional: write policy summary back into DuckDB (nice for “production” feel)
    con = duckdb.connect(DB_PATH)
    con.execute("DROP TABLE IF EXISTS daily_policy_summary")
    con.execute(
        """
        CREATE TABLE daily_policy_summary (
            day_bucket INTEGER,
            rows INTEGER,
            frauds INTEGER,
            chosen_k INTEGER,
            ev DOUBLE,
            tp INTEGER,
            fp INTEGER,
            fn INTEGER,
            precision DOUBLE,
            recall DOUBLE
        )
        """
    )
    con.executemany(
        "INSERT INTO daily_policy_summary VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        policy_rows,
    )
    con.close()

    print("\n✅ Wrote daily_policy_summary table into DuckDB.")


if __name__ == "__main__":
    main()