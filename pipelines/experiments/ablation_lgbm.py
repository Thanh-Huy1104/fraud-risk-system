import duckdb
import numpy as np
import lightgbm as lgb
from sklearn.metrics import average_precision_score, roc_auc_score

DB_PATH = "data/duckdb/fraud.duckdb"
LABEL = "Class"
FEATURES = [f"V{i}" for i in range(1, 29)] + ["Amount"]

FN_COST = 200.0
FP_COST = 10.0
K = 50

def load(con, table: str):
    cols = ", ".join(FEATURES + [LABEL])
    df = con.execute(f"SELECT {cols} FROM {table}").df()
    X = df[FEATURES]
    y = df[LABEL].astype(int).to_numpy()
    return X, y

def ev_topk(y_true: np.ndarray, scores: np.ndarray, k: int):
    idx = np.argsort(scores)[::-1][:k]
    tp = int(y_true[idx].sum())
    total_pos = int(y_true.sum())
    fp = k - tp
    fn = total_pos - tp
    ev = -(fp * FP_COST + fn * FN_COST)
    return ev, tp, fp, fn

def run_config(name: str, params: dict):
    con = duckdb.connect(DB_PATH)
    X_train, y_train = load(con, "train_transactions")
    X_val, y_val = load(con, "val_transactions")
    X_test, y_test = load(con, "test_transactions")
    con.close()

    model = lgb.LGBMClassifier(**params)
    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        eval_metric="auc",
        callbacks=[lgb.early_stopping(100, verbose=False)]
    )

    scores_test = model.predict_proba(X_test)[:, 1]
    ev, tp, fp, fn = ev_topk(y_test, scores_test, K)

    print(f"\n=== {name} ===")
    print(f"TEST ROC-AUC: {roc_auc_score(y_test, scores_test):.4f} | PR-AUC: {average_precision_score(y_test, scores_test):.4f}")
    print(f"Top-{K} EV={ev:.0f}  tp={tp} fp={fp} fn={fn}")

def main():
    base = dict(
        objective="binary",
        learning_rate=0.05,
        num_leaves=64,
        n_estimators=4000,
        random_state=42,
        n_jobs=1,
    )

    run_config("A) baseline min_child_samples=200", {**base, "min_child_samples": 200})
    run_config("B) flexible min_child_samples=20", {**base, "min_child_samples": 20})

if __name__ == "__main__":
    main()