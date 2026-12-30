"""FastAPI scoring service.

Run: uvicorn fraud.api:app --app-dir src --port 8000
Endpoints: GET /health, POST /score, POST /score/batch, GET /model
"""
from __future__ import annotations
import os
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
from .features import FEATURES, StreamingFeatureEngine
from .model import load_current
from .store import get_store

app = FastAPI(title="Real-Time Fraud Detection", version="0.1.0")
ARTIFACTS = os.environ.get("ARTIFACTS_DIR", "artifacts")
_state = {}

def _load():
    if "bundle" not in _state:
        version, bundle, metrics = load_current(ARTIFACTS)
        _state.update(version=version, bundle=bundle, metrics=metrics,
                      engine=StreamingFeatureEngine(), store=get_store())
    return _state

class Transaction(BaseModel):
    transaction_id: str
    user_id: str
    timestamp: str
    amount: float = Field(gt=0)
    merchant_category: str

def _score_one(txn: Transaction) -> dict:
    s = _load()
    feats = s["engine"].process(txn.model_dump())
    s["store"].put(f"features:{txn.user_id}", feats)
    X = np.array([[feats[f] for f in FEATURES]], dtype=float)
    score = float(s["bundle"]["model"].predict_proba(X)[0, 1])
    return {"transaction_id": txn.transaction_id, "fraud_score": score,
            "decision": "review" if score >= 0.5 else "approve",
            "model_version": s["version"], "features": feats}

@app.get("/health")
def health():
    try:
        s = _load()
        return {"status": "ok", "model_version": s["version"]}
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"model not loaded: {e}")

@app.get("/model")
def model_info():
    s = _load()
    return {"version": s["version"], "metrics": s["metrics"]["model"],
            "baseline": s["metrics"]["baseline"]}

@app.post("/score")
def score(txn: Transaction):
    return _score_one(txn)

@app.post("/score/batch")
def score_batch(txns: list[Transaction]):
    return {"results": [_score_one(t) for t in txns]}
