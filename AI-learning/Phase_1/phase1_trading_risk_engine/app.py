import os
import joblib
import numpy as np
from fastapi import FastAPI, HTTPException
from src.schemas import MarketDataInput, RiskPredictionOutput
from src.config import SCALER_PATH, PCA_PATH, MODEL_PATH

app = FastAPI(
    title="Real-Time Trading risk microservice",
    description="Production API using XGBoost + PCA to classify market risk regimes.",
    version="1.0.0"
)

scaler = None
pca = None
model = None

@app.on_event("startup")
def load_artifacts():
    global scaler, pca, model
    if not (os.path.exists(SCALER_PATH) and os.path.exists(PCA_PATH) and os.path.exists(MODEL_PATH)):
        raise RuntimeError("Artifacts missing! Run 'python -m src.model' first to train and save artifacts.")
    
    scaler = joblib.load(SCALER_PATH)
    pca = joblib.load(PCA_PATH)
    model = joblib.load(MODEL_PATH)
    print("[SERVER] Loaded Scaler, PCA, and XGBoost artifacts into memory.")

@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "service": "Trading Risk Engine"
    }

@app.post("/predict", response_model=RiskPredictionOutput)
def predict_risk(data: MarketDataInput):
    try:
        # Convert Pydantic payload to numpy array
        features = np.array([[
            data.daily_return,
            data.volatility_20d,
            data.rsi_14,
            data.ma_ratio,
            data.lag_1,
            data.lag_2,
            data.lag_3
        ]])

        # Apply production pipeline transformations
        features_scaled = scaler.transform(features)
        features_pca = pca.transform(features_scaled)

        # Inference
        prediction = int(model.predict(features_pca)[0])
        probability = float(model.predict_proba(features_pca)[0][1])

        return RiskPredictionOutput(
            high_risk_regime=bool(prediction == 1),
            risk_probability=round(probability, 4),
            status="SUCCESS"
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))