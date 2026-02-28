import duckdb
import numpy as np

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
import lightgbm as lgb

DB_PATH = "data/duckdb/fraud.duckdb"
LABEL = "Class"
FEATURES = [f"V{i}" for i in range(1, 29)] + ["Amount"]

def load(con, table: str):
    cols = ", ".join(FEATURES + [LABEL])
    df = con.execute(f"SELECT {cols} FROM {table}").df()
    X = df[FEATURES]
    y = df[LABEL].astype(int).to_numpy()
    return X, y

def precision_recall_at_k(y_true, scores, k):
    # take top-k scores
    idx = np.argsort(scores)[::-1][:k]
    y_top = y_true[idx]
    tp = int(y_top.sum())
    precision = tp / k
    recall = tp / max(1, int(y_true.sum()))
    return precision, recall, tp

def main():
    con = duckdb.connect(DB_PATH)
    X_train, y_train = load(con, "train_transactions")
    X_val, y_val = load(con, "val_transactions")
    X_test, y_test = load(con, "test_transactions")
    con.close()

    # Train LR
    lr = LogisticRegression(max_iter=500)
    lr.fit(X_train, y_train)
    lr_scores = lr.predict_proba(X_test)[:, 1]

    # Train LGBM (basic)
    lgbm = lgb.LGBMClassifier(
        objective="binary",
        learning_rate=0.05,
        num_leaves=64,
        n_estimators=2000,
        random_state=42,
    )
    lgbm.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        eval_metric="auc",
        callbacks=[lgb.early_stopping(100, verbose=False)],
    )
    lgb_scores = lgbm.predict_proba(X_test)[:, 1] # type: ignore

    print(f"Test frauds total: {int(y_test.sum())} / {len(y_test)} ({y_test.mean():.6f})")
    print(f"LR   PR-AUC: {average_precision_score(y_test, lr_scores):.4f}")
    print(f"LGBM PR-AUC: {average_precision_score(y_test, lgb_scores):.4f}")
    print("")

    # Choose some realistic review capacities
    for k in [50, 100, 200, 500, 1000]:
        p_lr, r_lr, tp_lr = precision_recall_at_k(y_test, lr_scores, k)
        p_gb, r_gb, tp_gb = precision_recall_at_k(y_test, lgb_scores, k)

        print(f"Top-{k}:")
        print(f"  LR   precision={p_lr:.3f} recall={r_lr:.3f} frauds_caught={tp_lr}")
        print(f"  LGBM precision={p_gb:.3f} recall={r_gb:.3f} frauds_caught={tp_gb}")

if __name__ == "__main__":
    main()