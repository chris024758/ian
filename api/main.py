"""
FastAPI REST API — Session 5
Exposes the vulnerability prediction engine as a REST endpoint.
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import Dict, Any, Optional
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from src.data.feature_extractor import CodeFeatureExtractor
from streamlit_app.utils.model_loader import load_all_models, load_preprocessors
from streamlit_app.utils.prediction_engine import PredictionEngine

app = FastAPI(
    title="Antigravity API",
    description="AI-Powered Code Vulnerability Detection API",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ─── Startup: load models once ────────────────────────────────────────────────
_engine: Optional[PredictionEngine] = None

@app.on_event("startup")
def startup():
    global _engine
    models = load_all_models()
    scaler, le, feats = load_preprocessors()
    _engine = PredictionEngine(models, scaler, le, feats)
    mode = "real models" if _engine.using_real_models else "demo (heuristic)"
    print(f"[Antigravity API] Started in {mode} mode")


# ─── Schemas ──────────────────────────────────────────────────────────────────

class AnalyzeRequest(BaseModel):
    code: str
    language: str = "python"

class AnalyzeResponse(BaseModel):
    label: str
    severity: str
    confidence: float
    probabilities: Dict[str, float]
    recommendations: list
    features: Dict[str, Any]
    mode: str


# ─── Routes ───────────────────────────────────────────────────────────────────

@app.get("/")
def root():
    return {
        "service": "Antigravity API",
        "version": "1.0.0",
        "mode": "real" if _engine and _engine.using_real_models else "demo",
    }

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/analyze", response_model=AnalyzeResponse)
def analyze(req: AnalyzeRequest):
    if not _engine:
        raise HTTPException(500, "Engine not initialised")
    if not req.code.strip():
        raise HTTPException(400, "Code must not be empty")
    result = _engine.analyze(req.code, req.language)
    return AnalyzeResponse(
        label=result["label"],
        severity=result["severity"],
        confidence=result["confidence"],
        probabilities=result["probabilities"],
        recommendations=result["recommendations"],
        features=result["features"],
        mode=result["mode"],
    )

@app.post("/features")
def extract_features(req: AnalyzeRequest):
    """Extract raw features without running prediction."""
    extractor = CodeFeatureExtractor()
    return extractor.extract_features(req.code, req.language)


# ─── Dev server ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import uvicorn
    uvicorn.run("api.main:app", host="0.0.0.0", port=8000, reload=True)
