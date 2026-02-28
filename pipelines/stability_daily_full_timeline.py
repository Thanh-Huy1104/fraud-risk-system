import duckdb
import numpy as np
import lightgbm as lgb

DB_PATH = "data/duckdb/fraud.duckdb"
LABEL = "Class"
FEATURES = [f"V{i}" for i in range(1, 29)] + ["Amount"]

FN_COST = 200.0
FP_COST = 10.0
K = 50
SECONDS_IN_DAY = 86400

def topk_stats(y_true: np.ndarray, scores: np.ndarray, k: int):
    idx = np.argsort(scores)[::-1][:k]
    tp = int(y_true[idx].sum())
    total_pos = int(y_true.sum())
    fp = k - tp
    fn = total_pos - tp
    ev = -(fp * FP_COST + fn * FN_COST)
    precision = tp / k if k else 0.0
    recall = tp / total_pos if total_pos else 0.0
    return ev, tp, fp, fn, precision, recall

def main():
    con = duckdb.connect(DB_PATH)

    # Full timeline (for daily buckets)
    cols_all = ", ".join(["Time"] + FEATURES + [LABEL])
    df_all = con.execute(f"SELECT {cols_all} FROM transactions").df()

    # Keep a validation set for early stopping (fast + stable)
    cols = ", ".join(FEATURES + [LABEL])
    df_train = con.execute(f"SELECT {cols} FROM train_transactions").df()
    df_val = con.execute(f"SELECT {cols} FROM val_transactions").df()

    con.close()

    X_train = df_train[FEATURES]
    y_train = df_train[LABEL].astype(int).to_numpy()
    X_val = df_val[FEATURES]
    y_val = df_val[LABEL].astype(int).to_numpy()

    print(f"Train rows={len(y_train):,} positives={int(y_train.sum()):,}")
    print(f"Val   rows={len(y_val):,} positives={int(y_val.sum()):,}")

    model = lgb.LGBMClassifier(
        objective="binary",
        learning_rate=0.05,
        num_leaves=64,
        min_child_samples=20,
        n_estimators=4000,
        random_state=42,
        n_jobs=1,
    )
    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        eval_metric="auc",
        callbacks=[lgb.early_stopping(100, verbose=False)],
    )

    scores_all = model.predict_proba(df_all[FEATURES])[:, 1]
    y_all = df_all[LABEL].astype(int).to_numpy()
    day_bucket = (df_all["Time"].to_numpy() // SECONDS_IN_DAY).astype(int)

    print("\n=== Daily queue stability (Top-50 per day) on full timeline ===")
    print(f"Costs: FN_COST={FN_COST}, FP_COST={FP_COST}, Policy: Top-{K} per day\n")

    for day in sorted(np.unique(day_bucket)):
        mask = day_bucket == day
        y_day = y_all[mask]
        s_day = scores_all[mask]

        total = int(mask.sum())
        frauds = int(y_day.sum())
        if total == 0:
            continue

        k_eff = min(K, total)
        ev, tp, fp, fn, prec, rec = topk_stats(y_day, s_day, k_eff)

        tmin = float(df_all.loc[mask, "Time"].min())
        tmax = float(df_all.loc[mask, "Time"].max())

        print(
            f"DayBucket={day} time=[{tmin:.0f},{tmax:.0f}] rows={total:,} frauds={frauds} | "
            f"Top-{k_eff}: EV={ev:.0f} tp={tp} fp={fp} fn={fn} precision={prec:.3f} recall={rec:.3f}"
        )

if __name__ == "__main__":
    main()