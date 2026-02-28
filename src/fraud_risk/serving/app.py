from fastapi import FastAPI
from fraud_risk.serving.schemas import ScoreRequest, ScoreResponse
from fraud_risk.serving.predict import load_artifact, score_one

app = FastAPI(title="Fraud Risk Scoring API")

@app.on_event("startup")
def _startup():
    # Fail fast if model missing
    load_artifact()

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/score", response_model=ScoreResponse)
def score(req: ScoreRequest):
    prob, action, threshold = score_one(req.model_dump())
    return ScoreResponse(risk_score=prob, action=action, threshold=threshold)