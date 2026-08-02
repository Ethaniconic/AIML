import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = os.path.join(BASE_DIR, "artifacts")
os.makedirs(ARTIFACTS_DIR, exist_ok=True)

TICKER = "AAPL"
START_DATE = "2018-01-01"
END_DATE = "2026-01-01"

VOLATILITY_WINDOW = 20
RSI_WINDOW = 14

PCA_COMPONENTS = 0.95
TEST_SIZE = 0.2
RANDOM_STATE = 42

SCALER_PATH = os.path.join(ARTIFACTS_DIR, "scaler.joblib")
PCA_PATH = os.path.join(ARTIFACTS_DIR, "pca.joblib")
MODEL_PATH = os.path.join(ARTIFACTS_DIR, "model.joblib")