import duckdb
import numpy as np
import lightgbm as lgb
from sklearn.metrics import average_precision_score

DB_PATH = "data/duckdb/fraud.duckdb"
LABEL = "Class"
FEATURES = [f"V{i}" for i in range(1, 29)] + ["Amount"]

FN_COST = 200.0   # missed fraud
FP_COST = 10.0    # false alert (review)

def load(con, table):
    cols = ", ".join(FEATURES + [LABEL])
    df = con.execute(f"SELECT {cols} FROM {table}").df()
    X = df[FEATURES]
    y = df[LABEL].astype(int).to_numpy()
    return X, y

def expected_value(y_true, y_pred):
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    return -(fp * FP_COST + fn * FN_COST), fp, fn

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
        n_estimators=2000,
        random_state=42,
    )
    model.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        eval_metric="auc",
        callbacks=[lgb.early_stopping(100, verbose=False)],
    )

    scores = model.predict_proba(X_test)[:, 1] # type: ignore
    print(f"PR-AUC: {average_precision_score(y_test, scores):.4f}")

    # Sweep thresholds (use percentiles to keep it fast)
    thresholds = np.quantile(scores, np.linspace(0, 1, 400))
    best = None

    for t in thresholds:
        y_pred = (scores >= t).astype(int)
        ev, fp, fn = expected_value(y_test, y_pred)
        if best is None or ev > best["ev"]:
            best = {"t": float(t), "ev": float(ev), "fp": fp, "fn": fn}

    print("=== Best threshold by expected value ===")
    print(f"FN_COST={FN_COST}  FP_COST={FP_COST}")
    print(f"threshold={best['t']:.6f}  EV={best['ev']:.2f}  FP={best['fp']}  FN={best['fn']}")

if __name__ == "__main__":
    main()