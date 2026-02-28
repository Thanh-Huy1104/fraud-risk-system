import duckdb
import numpy as np
import lightgbm as lgb
from sklearn.metrics import average_precision_score, roc_auc_score

DB_PATH = "data/duckdb/fraud.duckdb"
LABEL = "Class"
FEATURES = [f"V{i}" for i in range(1, 29)] + ["Amount"]

FN_COST = 200.0
FP_COST = 10.0
K_VALUES = [25, 50, 75, 100, 150, 200, 300, 500, 1000]


def load(con, table: str):
    cols = ", ".join(FEATURES + [LABEL])
    df = con.execute(f"SELECT {cols} FROM {table}").df()
    X = df[FEATURES]
    y = df[LABEL].astype(int).to_numpy()
    return X, y


def topk_stats(y_true: np.ndarray, scores: np.ndarray, k: int):
    idx = np.argsort(scores)[::-1][:k]
    tp = int(y_true[idx].sum())
    total_pos = int(y_true.sum())
    fp = k - tp
    fn = total_pos - tp
    precision = tp / k
    recall = tp / max(1, total_pos)
    ev = -(fp * FP_COST + fn * FN_COST)
    return {"k": k, "tp": tp, "fp": fp, "fn": fn, "precision": precision, "recall": recall, "ev": ev}


def main():
    con = duckdb.connect(DB_PATH)
    X_train, y_train = load(con, "train_transactions")
    X_val, y_val = load(con, "val_transactions")
    X_test, y_test = load(con, "test_transactions")
    con.close()

    model = lgb.LGBMClassifier(
        objective="binary",
        learning_rate=0.05,
        num_leaves=64,
        min_child_samples=20,  # use the param LightGBM actually accepts in sklearn wrapper
        n_estimators=2000,
        random_state=42,
    )
    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        eval_metric="auc",
        callbacks=[lgb.early_stopping(100, verbose=False)],
    )

    scores_test = model.predict_proba(X_test)[:, 1]

    print("=== Model quality (TEST) ===")
    print(f"ROC-AUC: {roc_auc_score(y_test, scores_test):.4f} | PR-AUC: {average_precision_score(y_test, scores_test):.4f}")
    print(f"Total frauds in TEST: {int(y_test.sum())} / {len(y_test)}")
    print(f"FN_COST={FN_COST} FP_COST={FP_COST}\n")

    best = None
    for k in K_VALUES:
        res = topk_stats(y_test, scores_test, k)
        print(
            f"Top-{k:<4d} EV={res['ev']:<8.0f}  tp={res['tp']:<3d} fp={res['fp']:<4d} fn={res['fn']:<3d} "
            f"precision={res['precision']:.3f} recall={res['recall']:.3f}"
        )
        if best is None or res["ev"] > best["ev"]:
            best = res

    print("\n=== Best K by EV (TEST) ===")
    print(f"K={best['k']}  EV={best['ev']:.0f}  tp={best['tp']} fp={best['fp']} fn={best['fn']}")

if __name__ == "__main__":
    main()