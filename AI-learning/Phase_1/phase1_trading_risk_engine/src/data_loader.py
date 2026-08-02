from dateutil import relativedelta
from dateutil import relativedelta
import yfinance as yf
import pandas as pd
import numpy as np
from src.config import TICKER, START_DATE, END_DATE, VOLATILITY_WINDOW, RSI_WINDOW

def fetch_real_market_data(ticker: str = TICKER, start: str = START_DATE, end: str = END_DATE) -> pd.DataFrame:
    print(f"[Data] fetching live market data for {ticker} from {start} to {end}...")
    df = yf.download(ticker, start=start, end=end)

    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df.dropna(inplace=True)
    return df

# print(fetch_real_market_data)
def engineer_technical_features(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()

    data['Daily_Return'] = data['Close'].pct_change()
    data['Volatility_20D'] = data['Daily_Return'].rolling(window=VOLATILITY_WINDOW).std()

    delta = data['Close'].diff()
    gain = delta.clip(lower=0).rolling(window=RSI_WINDOW).mean()
    loss = (-delta).clip(lower=0).rolling(window=RSI_WINDOW).mean()
    rs = gain / (loss + 1e-10)
    data['RSI_14'] = 100 - (100 / (1 + rs))

    data['SMA_10'] = data['Close'].rolling(window=10).mean()
    data['SMA_50'] = data['Close'].rolling(window=50).mean()
    data['MA_Ratio'] = data['SMA_10'] / (data['SMA_50'] + 1e-10)

    data['Lag_1'] = data['Daily_Return'].shift(1)
    data['Lag_2'] = data['Daily_Return'].shift(2)
    data['Lag_3'] = data['Daily_Return'].shift(3)

    vol_threshold = data['Volatility_20D'].quantile(0.75)
    data['Target_High_Risk'] = (data['Volatility_20D'] > vol_threshold).astype(int)

    data.dropna(inplace=True)

    feature_cols = ['Daily_Return', 'Volatility_20D', 'RSI_14', 'MA_Ratio', 'Lag_1', 'Lag_2', 'Lag_3']
    return data[feature_cols], data['Target_High_Risk']