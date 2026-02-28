import duckdb
import numpy as np
import lightgbm as lgb
from sklearn.metrics import average_precision_score, roc_auc_score

DB_PATH = "data/duckdb/fraud.duckdb"
LABEL = "Class"
FEATURES = [f"V{i}" for i in range(1, 29)] + ["Amount"]

# Manual review cost model (placeholders, but realistic)
FN_COST = 200.0   # missed fraud loss
FP_COST = 10.0    # review cost / friction for legit flagged

# Queue capacities to report (ops-friendly)
K_VALUES = [50, 100, 200, 500, 1000]


def load(con, table: str):
    cols = ", ".join(FEATURES + [LABEL])
    df = con.execute(f"SELECT {cols} FROM {table}").df()
    X = df[FEATURES]  # keep as DataFrame to preserve feature names
    y = df[LABEL].astype(int).to_numpy()
    return X, y


def ev_from_threshold(y_true: np.ndarray, scores: np.ndarray, t: float):
    y_pred = (scores >= t).astype(int)
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    cost = fp * FP_COST + fn * FN_COST
    ev = -cost
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    return {"t": float(t), "ev": float(ev), "fp": fp, "fn": fn, "tp": tp, "alerts": int(y_pred.sum())}


def precision_recall_at_k(y_true: np.ndarray, scores: np.ndarray, k: int):
    idx = np.argsort(scores)[::-1][:k]
    tp = int(y_true[idx].sum())
    precision = tp / k
    recall = tp / max(1, int(y_true.sum()))
    return precision, recall, tp


def choose_threshold_on_val(y_val: np.ndarray, scores_val: np.ndarray):
    # Search thresholds using score quantiles (fast, stable)
    thresholds = np.quantile(scores_val, np.linspace(0, 1, 400))
    best = None
    for t in thresholds:
        res = ev_from_threshold(y_val, scores_val, float(t))
        if best is None or res["ev"] > best["ev"]:
            best = res
    return best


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
        min_data_in_leaf=200,
        n_estimators=4000,
        random_state=42,
    )

    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        eval_metric="auc",
        callbacks=[lgb.early_stopping(150, verbose=False)],
    )

    scores_val = model.predict_proba(X_val)[:, 1]
    print("Score sanity:")
    print("  val min/mean/max:", float(scores_val.min()), float(scores_val.mean()), float(scores_val.max()))
    scores_test = model.predict_proba(X_test)[:, 1]

    print("=== Model quality (ranking) ===")
    print(f"VAL  ROC-AUC: {roc_auc_score(y_val, scores_val):.4f} | PR-AUC: {average_precision_score(y_val, scores_val):.4f}")
    print(f"TEST ROC-AUC: {roc_auc_score(y_test, scores_test):.4f} | PR-AUC: {average_precision_score(y_test, scores_test):.4f}")
    print("")

    # 1) Choose threshold on VAL by EV
    best_val = choose_threshold_on_val(y_val, scores_val)
    t_star = best_val["t"]

    # 2) Evaluate that threshold on TEST (no peeking)
    test_res = ev_from_threshold(y_test, scores_test, t_star)

    print("=== Manual review policy (threshold chosen on VAL) ===")
    print(f"FN_COST={FN_COST}  FP_COST(review)={FP_COST}")
    print(f"Chosen threshold t* (VAL): {t_star:.6f}")
    print(f"VAL  EV={best_val['ev']:.2f} alerts={best_val['alerts']} tp={best_val['tp']} fp={best_val['fp']} fn={best_val['fn']}")
    print(f"TEST EV={test_res['ev']:.2f} alerts={test_res['alerts']} tp={test_res['tp']} fp={test_res['fp']} fn={test_res['fn']}")
    print("")

    # Ops view: Top-K queue performance on TEST
    print("=== Ops view (TEST): Precision@K / Recall@K ===")
    total_frauds = int(y_test.sum())
    print(f"Test frauds total: {total_frauds} / {len(y_test)} ({y_test.mean():.6f})")
    for k in K_VALUES:
        p, r, tp = precision_recall_at_k(y_test, scores_test, k)
        print(f"Top-{k:<4d} precision={p:.3f} recall={r:.3f} frauds_caught={tp}")

if __name__ == "__main__":
    main()