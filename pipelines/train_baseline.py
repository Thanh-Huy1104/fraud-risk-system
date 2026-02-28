import duckdb
import numpy as np

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
import lightgbm as lgb

DB_PATH = "data/duckdb/fraud.duckdb"
LABEL = "Class"
FEATURES = [f"V{i}" for i in range(1, 29)] + ["Amount"]

def load(con, table: str):
    feature_sql = ", ".join(FEATURES)
    df = con.execute(f"SELECT {feature_sql}, {LABEL} FROM {table}").df()
    X = df[FEATURES].to_numpy(dtype=np.float32)
    y = df[LABEL].astype(int).to_numpy()
    return X, y

def main():
    con = duckdb.connect(DB_PATH)

    X_train, y_train = load(con, "train_transactions")
    X_val, y_val = load(con, "val_transactions")
    X_test, y_test = load(con, "test_transactions")

    con.close()

    # Logistic regression baseline

    "ROC curve measures:"
    "How well can the model separate classes?"
    "PR curve measures:"
    "How reliable are positive predictions?"
    lr = LogisticRegression(max_iter=300)
    lr.fit(X_train, y_train)
    lr_prob = lr.predict_proba(X_test)[:, 1]

    # Logistical regression metrics
    # eval precision recall 
    # Answers: When the model predicts positive, how often is it correct?
    lr_pr_auc = average_precision_score(y_test, lr_prob) # precision-recall area under the curve
    
    # eval True Positive Rate vs False Positive Rate
    # Prob that model ranks a random positive higher than a random negative
    # area under the curve shows performance at all classification thresholds 
    lr_roc_auc = roc_auc_score(y_test, lr_prob) # receiver operating characteristic - area under the curve

    # LightGBM baseline
    lgbm = lgb.LGBMClassifier(
        objective="binary",
        learning_rate=0.05,
        num_leaves=64,
        min_data_in_leaf=200,
        feature_fraction=0.8,
        bagging_fraction=0.8,
        bagging_freq=1,
        n_estimators=2000,
        random_state=42,
    )

    lgbm.fit(
        X_train, y_train,
        eval_set=[(X_val, y_val)],
        eval_metric="auc",
        callbacks=[lgb.early_stopping(100, verbose=False)],
    )

    lgb_prob = lgbm.predict_proba(X_test)[:, 1] # type: ignore

    lgb_pr_auc = average_precision_score(y_test, lgb_prob)
    lgb_roc_auc = roc_auc_score(y_test, lgb_prob)

    print("=== Baseline Results (TEST) ===")
    print(f"Fraud rate (test): {y_test.mean():.6f}  (random PR-AUC baseline)\n")
    print(f"LogReg   ROC-AUC: {lr_roc_auc:.4f} | PR-AUC: {lr_pr_auc:.4f}")
    print(f"LightGBM ROC-AUC: {lgb_roc_auc:.4f} | PR-AUC: {lgb_pr_auc:.4f}")

if __name__ == "__main__":
    main()