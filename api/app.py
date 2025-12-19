"""
FastAPI service for Telecom Churn Prediction.
Loads the trained model and exposes a /predict endpoint.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

from housing_pipeline import build_preprocessing, make_estimator_for_name

MODEL_PATH = Path("/app/models/global_best_model_optuna.pkl")

app = FastAPI(
    title="Telecom Churn Prediction API",
    description="FastAPI service for predicting Customer Churn",
    version="1.0.0",
)

def load_model(path: Path):
    """Load the trained model from disk."""
    if not path.exists():
        raise FileNotFoundError(f"Model file not found: {path}")

    print(f"Loading model from: {path}")
    m = joblib.load(path)
    print("✓ Model loaded successfully!")
    return m

try:
    model = load_model(MODEL_PATH)
except Exception as e:
    print(f"✗ ERROR: Failed to load model from {MODEL_PATH}")
    print(f"  Error: {e}")
    model = None

class PredictRequest(BaseModel):
    """
    Prediction request with list of instances (dicts of features).
    """
    instances: List[Dict[str, Any]]

    class Config:
        schema_extra = {
            "example": {
                "instances": [
                    {
                        "state": "KS",
                        "account_length": 128,
                        "area_code": 415,
                        "international_plan": "no",
                        "voice_mail_plan": "yes",
                        "number_vmail_messages": 25,
                        "total_day_minutes": 265.1,
                        "total_day_calls": 110,
                        "total_day_charge": 45.07,
                        "total_eve_minutes": 197.4,
                        "total_eve_calls": 99,
                        "total_eve_charge": 16.78,
                        "total_night_minutes": 244.7,
                        "total_night_calls": 91,
                        "total_night_charge": 11.01,
                        "total_intl_minutes": 10.0,
                        "total_intl_calls": 3,
                        "total_intl_charge": 2.7,
                        "customer_service_calls": 1
                    }
                ]
            }
        }

class PredictResponse(BaseModel):
    predictions: List[int] # 0 or 1 for classification
    probabilities: Optional[List[List[float]]] = None 
    count: int

@app.get("/")
def root():
    return {
        "name": "Telecom Churn Prediction API",
        "version": "1.0.0",
        "endpoints": {
            "health": "/health",
            "predict": "/predict",
            "docs": "/docs",
        },
    }

@app.get("/health")
def health() -> Dict[str, str]:
    return {
        "status": "healthy",
        "model_loaded": str(model is not None),
        "model_path": str(MODEL_PATH),
    }

@app.post("/predict", response_model=PredictResponse)
def predict(request: PredictRequest):
    if model is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    if not request.instances:
        raise HTTPException(
            status_code=400,
            detail="No instances provided. Please provide at least one instance.",
        )

    try:
        X = pd.DataFrame(request.instances)
    except Exception as e:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid input format. Could not convert to DataFrame: {e}",
        )

    # UPDATED: Columns based on your Churn dataset
    required_columns = [
        "state", "account_length", "area_code", "international_plan", 
        "voice_mail_plan", "number_vmail_messages", "total_day_minutes", 
        "total_day_calls", "total_day_charge", "total_eve_minutes", 
        "total_eve_calls", "total_eve_charge", "total_night_minutes", 
        "total_night_calls", "total_night_charge", "total_intl_minutes", 
        "total_intl_calls", "total_intl_charge", "customer_service_calls"
    ]
    
    # Check for missing columns
    missing = set(required_columns) - set(X.columns)
    if missing:
        raise HTTPException(
            status_code=400,
            detail=f"Missing required columns: {sorted(missing)}",
        )

    try:
        # Make predictions
        preds = model.predict(X)
        
        probs = None
        if hasattr(model, "predict_proba"):
            probs = model.predict_proba(X).tolist()
            
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Model prediction failed: {e}",
        )

    preds_list = [int(p) for p in preds]

    return PredictResponse(
        predictions=preds_list, 
        probabilities=probs,
        count=len(preds_list)
    )

@app.on_event("startup")
async def startup_event():
    print("\n" + "=" * 80)
    print("Churn Prediction API - Starting Up")
    print("=" * 80)