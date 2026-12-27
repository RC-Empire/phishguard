"""Step 4: Tiny FastAPI server that serves the web UI and /predict/url endpoint.

Safe by design: purely static URL parsing, NEVER visits submitted URLs.
"""

from pathlib import Path
import sys
import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from features import explain_url, extract_features  # noqa: E402

MODEL_PATH = ROOT / "models" / "url_model.joblib"
INDEX_PATH = ROOT / "web" / "index.html"

app = FastAPI(title="PhishGuard", description="Static phishing URL detector")

# Load the trained model once when the server starts
bundle = joblib.load(MODEL_PATH)
model = bundle["model"]
feature_names = bundle["feature_names"]


class URLRequest(BaseModel):
    url: str


def verdict_from_risk(risk: float) -> str:
    if risk < 0.35:
        return "Safe"
    if risk < 0.65:
        return "Suspicious"
    return "Likely Phishing"


@app.get("/")
def serve_home():
    return FileResponse(INDEX_PATH)


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None}


@app.post("/predict/url")
def predict_url(payload: URLRequest):
    url = payload.url.strip()
    if not url:
        raise HTTPException(status_code=400, detail="Please enter a URL to check.")

    features = extract_features(url)
    row = pd.DataFrame([features])[feature_names]
    risk = float(model.predict_proba(row)[0, 1])

    return {
        "url": url,
        "verdict": verdict_from_risk(risk),
        "risk_percent": round(risk * 100, 1),
        "reasons": explain_url(url),
        "features": features,
    }
