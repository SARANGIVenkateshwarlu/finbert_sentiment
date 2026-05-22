"""FastAPI deployment for FinBERT sentiment prediction."""
import os
import logging
from contextlib import asynccontextmanager
from typing import List, Optional
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

logger = logging.getLogger(__name__)

# --- Schemas ---

class SentimentRequest(BaseModel):
    text: str

class BatchRequest(BaseModel):
    texts: List[str]

class SentimentResponse(BaseModel):
    text: str
    label: str
    confidence: float
    probabilities: Optional[dict] = None

# --- Lifespan ---

_predictor = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global _predictor
    from .inference import SentimentPredictor
    model_path = os.environ.get("FINBERT_MODEL_PATH", "ProsusAI/finbert")
    _predictor = SentimentPredictor(model_path)
    logger.info("Predictor loaded")
    yield
    _predictor = None

# --- App ---

app = FastAPI(
    title="FinBERT Sentiment API",
    description="Enterprise financial news sentiment classification",
    version="2.0.0",
    lifespan=lifespan,
)

@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": _predictor is not None}

@app.post("/predict", response_model=SentimentResponse)
def predict(req: SentimentRequest):
    if _predictor is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    result = _predictor.predict_single(req.text, return_probs=True)
    return SentimentResponse(**result)

@app.post("/predict/batch")
def predict_batch(req: BatchRequest):
    if _predictor is None:
        raise HTTPException(status_code=503, detail="Model not loaded")
    results = _predictor.predict_batch(req.texts)
    return {"results": results, "count": len(results)}

@app.get("/model/info")
def model_info():
    return {
        "model": os.environ.get("FINBERT_MODEL_PATH", "ProsusAI/finbert"),
        "classes": ["negative", "neutral", "positive"],
        "version": "2.0.0",
    }
