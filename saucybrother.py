import streamlit as st
import pandas as pd
import numpy as np
import ccxt
import matplotlib.pyplot as plt
from datetime import datetime

st.title("Auto Labeling with Ticker Data")

# --- Sidebar Inputs ---
ticker_al = st.sidebar.text_input("Enter Ticker Symbol for Auto Labeling", value="BTC/USDT")
lookback_al = st.sidebar.number_input("Lookback Period for Auto Labeling (minutes)", min_value=10, max_value=1440, value=1440, step=10)
ema_window = st.sidebar.number_input("EMA Window for Chart", min_value=1, max_value=100, value=10, step=1)

# --- Function to Fetch Data via ccxt ---
def fetch_data(symbol, timeframe="1m", lookback_minutes=1440):
    exchange = ccxt.kraken()  # Using Binance public API
    now = exchange.milliseconds()
    since = now - lookback_minutes * 60 * 1000
    data = exchange.fetch_ohlcv(symbol, timeframe=timeframe, since=since)
    df = pd.DataFrame(data, columns=["timestamp", "open", "high", "low", "close", "volume"])
    return df

# --- Rogers–Satchell Volatility Estimator ---
def rogers_satchell_volatility(df, periods):
    subset = df.iloc[-periods:]
    v1 = np.log(subset['high'] / subset['close'])
    v2 = np.log(subset['high'] / subset['open'])
    v3 = np.log(subset['low'] / subset['close'])
    v4 = np.log(subset['low'] / subset['open'])
    # Compute the mean of the estimator over the window
    return np.sqrt((v1 * v2 + v3 * v4).mean())

def auto_labeling_no_horizon(data_list, timestamp_list, w):
    """
    Auto labeling function that assigns labels based on dynamic thresholds.
    It updates the base price whenever a significant price move is detected.
    
    Args:
        data_list (list or np.array): List of price data.
        timestamp_list (list or np.array): List of corresponding timestamps.
        w (float): Threshold multiplier for determining significant moves.
        
    Returns:
        labels (np.array): Array of labels (1 for upward, -1 for downward moves).
        timestamp2label_dict (dict): Dictionary mapping timestamps to labels.
    """
    labels = np.zeros(len(data_list))
    # Set the first point's label to neutral (0)
    base_price = data_list[0]
    current_label = 0
    labels[0] = current_label

    for i in range(1, len(data_list)):
        # If price increases significantly from the current base, label as upward
        if data_list[i] >= base_price * (1 + w):
            current_label = 1
            base_price = data_list[i]  # update base price
        # If price decreases significantly from the current base, label as downward
        elif data_list[i] <= base_price * (1 - w):
            current_label = -1
            base_price = data_list[i]  # update base price
        # Otherwise, continue with the current label
        labels[i] = current_label

    # Create a mapping from timestamp to label for reference
    timestamp2label_dict = {timestamp_list[i]: labels[i] for i in range(len(timestamp_list))}
    return labels, timestamp2label_dict



# --- Process Ticker Data ---
def process_ticker_data(df, ema_window):
    # Drop rows with missing OHLC data
    df = df.dropna(subset=["open", "high", "low", "close"]).copy()
    # Convert timestamps to datetime
    df["stamp"] = pd.to_datetime(df["timestamp"], unit="ms")
    
    # Compute recommended volatility using the last `periods` observations
    recommended_periods = min(60, len(df))
    vol = rogers_satchell_volatility(df, recommended_periods)
    recommended_multiplier = vol  # The multiplier is set proportional to volatility
    st.write(f"Recommended threshold multiplier based on volatility: {recommended_multiplier:.5f}")
    
    prices = df["close"].values.astype(np.float64)
    horizon = 60  # Fixed horizon (can be adjusted)
    labels = triple_barrier_labeling(prices, recommended_multiplier, horizon)
    
    # Compute EMA using pandas
    ema = pd.Series(prices).ewm(span=ema_window, adjust=False).mean().values
    
    return df["stamp"].values, prices, labels, ema

# --- Fetch Ticker Data ---
try:
    df_al = fetch_data(ticker_al, timeframe="1m", lookback_minutes=lookback_al)
except Exception as e:
    st.error(f"Error fetching ticker data for auto labeling: {e}")
    st.stop()

# --- Process Data and Compute Labels ---
timestamps, prices, labels, ema = process_ticker_data(df_al, int(ema_window))

# --- Plotting the Results ---
fig, ax = plt.subplots(figsize=(10, 4))
# Color points: blue for upward labels (1), red for downward (-1), gray for neutral (0)
point_colors = ['#10a4f4' if label == 1 else 'red' if label == -1 else 'gray' for label in labels]
ax.scatter(timestamps, prices, c=point_colors, s=5, label="Data Points", zorder=5)
ax.plot(timestamps, prices, color="gray", linewidth=0.8, alpha=0.7, label="Close Price")
ax.plot(timestamps, ema, color="black", linewidth=0.5, label=f"EMA({ema_window})")
ax.set_title(f"Auto Labeling and EMA for {ticker_al}")
ax.set_xlabel("Timestamp")
ax.set_ylabel("Price")
plt.xticks(rotation=30)
plt.legend()
st.pyplot(fig)
