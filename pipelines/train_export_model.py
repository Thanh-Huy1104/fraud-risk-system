import pickle
from pathlib import Path

import duckdb
import lightgbm as lgb
import numpy as np

DB_PATH = "data/duckdb/fraud.duckdb"
LABEL = "Class"
FEATURES = [f"V{i}" for i in range(1, 29)] + ["Amount"]

# Your “winning” model config
MODEL_PARAMS = dict(
    objective="binary",
    learning_rate=0.05,
    num_leaves=64,
    min_child_samples=20,
    n_estimators=4000,
    random_state=42,
    n_jobs=1,
)

# Manual review threshold (use the one you picked on VAL earlier, or keep a default)
# If you want to be strict, set it from your manual_review_policy.py output.
THRESHOLD = 0.008488

OUT_PATH = Path("models/artifacts/fraud_lgbm.pkl")


def load(con, table: str):
    cols = ", ".join(FEATURES + [LABEL])
    df = con.execute(f"SELECT {cols} FROM {table}").df()
    X = df[FEATURES]
    y = df[LABEL].astype(int).to_numpy()
    return X, y


def main():
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    con = duckdb.connect(DB_PATH)
    X_train, y_train = load(con, "train_transactions")
    X_val, y_val = load(con, "val_transactions")
    con.close()

    model = lgb.LGBMClassifier(**MODEL_PARAMS)
    model.fit(
        X_train,
        y_train,
        eval_set=[(X_val, y_val)],
        eval_metric="auc",
        callbacks=[lgb.early_stopping(100, verbose=False)],
    )

    artifact = {
        "model": model,
        "features": FEATURES,
        "threshold": THRESHOLD,
        "params": MODEL_PARAMS,
    }

    with open(OUT_PATH, "wb") as f:
        pickle.dump(artifact, f)

    print(f"✅ Exported model artifact to: {OUT_PATH}")
    print(f"   threshold={THRESHOLD}")


if __name__ == "__main__":
    main()