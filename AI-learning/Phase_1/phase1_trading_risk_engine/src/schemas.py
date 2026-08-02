from pydantic import BaseModel, Field

class MarketDataInput(BaseModel):
    daily_return: float = Field(..., example=0.012, description="Daily percentage price change")
    volatility_20d: float = Field(..., example=0.025, description="20-day rolling volatility")
    rsi_14: float = Field(..., example=62.5, description="14-day Relative Strength Index")
    ma_ratio: float = Field(..., example=1.04, description="Ratio of SMA_10 to SMA_50")
    lag_1: float = Field(..., example=0.005, description="Return from 1 day ago")
    lag_2: float = Field(..., example=-0.003, description="Return from 2 days ago")
    lag_3: float = Field(..., example=0.008, description="Return from 3 days ago")

class RiskPredictionOutput(BaseModel):
    high_risk_regime: bool
    risk_probability: float
    status: str