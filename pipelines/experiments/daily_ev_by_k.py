import duckdb
import lightgbm as lgb
import numpy as np

DB_PATH = "data/duckdb/fraud.duckdb"
LABEL = "Class"
FEATURES = [f"V{i}" for i in range(1, 29)] + ["Amount"]

FN_COST = 200.0
FP_COST = 10.0
SECONDS_IN_DAY = 86400

K_VALUES = [50, 100, 200, 500, 1000, 2000, 5000]


def load_all(con):
    cols_all = ", ".join(["Time"] + FEATURES + [LABEL])
    return con.execute(f"SELECT {cols_all} FROM transactions").df()


def load_split(con, table):
    cols = ", ".join(FEATURES + [LABEL])
    return con.execute(f"SELECT {cols} FROM {table}").df()


def topk_ev(y_true, scores, k):
    k = min(k, len(y_true))
    idx = np.argsort(scores)[::-1][:k]
    tp = int(y_true[idx].sum())
    total_pos = int(y_true.sum())
    fp = k - tp
    fn = total_pos - tp
    ev = -(fp * FP_COST + fn * FN_COST)
    return ev, tp, fp, fn


def main():
    con = duckdb.connect(DB_PATH)
    df_all = load_all(con)
    df_train = load_split(con, "train_transactions")
    df_val = load_split(con, "val_transactions")
    con.close()

    X_train = df_train[FEATURES]
    y_train = df_train[LABEL].astype(int).to_numpy()
    X_val = df_val[FEATURES]
    y_val = df_val[LABEL].astype(int).to_numpy()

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

    scores_all = model.predict_proba(df_all[FEATURES])[:, 1]  # pyright: ignore[reportIndexIssue, reportCallIssue, reportArgumentType]
    y_all = df_all[LABEL].astype(int).to_numpy()
    day_bucket = (df_all["Time"].to_numpy() // SECONDS_IN_DAY).astype(int)

    print("=== Daily EV by review capacity K ===")
    print(f"FN_COST={FN_COST} FP_COST={FP_COST}\n")

    for day in sorted(np.unique(day_bucket)):
        mask = day_bucket == day
        y_day = y_all[mask]
        s_day = scores_all[mask]
        frauds = int(y_day.sum())
        rows = int(mask.sum())

        print(f"\nDayBucket={day} rows={rows:,} frauds={frauds}")
        best = None
        for k in K_VALUES:
            ev, tp, fp, fn = topk_ev(y_day, s_day, k)
            if best is None or ev > best["ev"]:
                best = {"k": k, "ev": ev, "tp": tp, "fp": fp, "fn": fn}
            print(f"  Top-{k:<5d} EV={ev:<8.0f} tp={tp:<4d} fp={fp:<5d} fn={fn:<4d}")

        print(f"  -> Best K: {best['k']}  EV={best['ev']:.0f}  tp={best['tp']} fp={best['fp']} fn={best['fn']}")  # pyright: ignore[reportOptionalSubscript]

if __name__ == "__main__":
    main()