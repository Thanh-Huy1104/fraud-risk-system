import pickle
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

ARTIFACT_PATH = Path("models/artifacts/fraud_lgbm.pkl")

_model = None
_features: List[str] = []
_threshold: float = 0.0

def load_artifact() -> None:
    global _model, _features, _threshold
    if not ARTIFACT_PATH.exists():
        raise FileNotFoundError(
            f"Missing model artifact at {ARTIFACT_PATH}. Run: python pipelines/train_export_model.py"
        )

    with open(ARTIFACT_PATH, "rb") as f:
        art = pickle.load(f)

    _model = art["model"]
    _features = art["features"]
    _threshold = float(art["threshold"])

def score_one(payload: Dict[str, Any]) -> Tuple[float, str, float]:
    if _model is None:
        load_artifact()

    x = np.array([[float(payload[f]) for f in _features]], dtype=np.float32)
    prob = float(_model.predict_proba(x)[0, 1])

    action = "review" if prob >= _threshold else "approve"
    return prob, action, _threshold