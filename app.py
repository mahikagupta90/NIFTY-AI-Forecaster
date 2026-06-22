import streamlit as st
import yfinance as yf
import pandas as pd
from pandas.tseries.offsets import BDay
import numpy as np
import torch
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from model import MultivariateLSTM

# --- 1. UI  ---
st.set_page_config(page_title="Nifty 50 AI Forecaster", layout="centered")
st.title(" Nifty 50 AI Forecaster ")
st.write("This application uses a custom Multivariate LSTM neural network to predict the next day's closing price based on momentum, volume, and moving averages.")

# --- 2. Live Data  ---
@st.cache_data
def get_live_data(ticker='^NSEI'):
    # Using Ticker().history() is much more stable on cloud servers than yf.download
    stock = yf.Ticker(ticker)
    df = stock.history(period="10y")
    
    if not df.empty:
        df['MA_10'] = df['Close'].rolling(window=10).mean()
        df['MA_50'] = df['Close'].rolling(window=50).mean()
        df = df.dropna()
        
    return df

with st.spinner("Fetching live market data..."):
    df = get_live_data()

# --- SAFETY NET ---
if df.empty:
    st.error("🚨 Failed to fetch live data from Yahoo Finance. The cloud server may be temporarily rate-limited. Please wait a few minutes and refresh the page.")
    st.stop() # Stops the code here so the scaler doesn't crash!
# ------------------

st.subheader("Recent Market Data")
st.dataframe(df.tail())

# --- 3. Prediction ---
if st.button("Predict Tomorrow's Close"):
    with st.spinner("Running deep learning model..."):
        
        
        features = ['Close', 'Volume', 'MA_10', 'MA_50']
        raw_data = df[features].values
        
        scaler = MinMaxScaler(feature_range=(0, 1))
        scaled_data = scaler.fit_transform(raw_data)
        
        last_30_days = scaled_data[-30:]
        
        X_live = torch.tensor(last_30_days, dtype=torch.float32).unsqueeze(0)
        
        
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        model = MultivariateLSTM(input_size=4, hidden_size=64, num_layers=2, output_size=1).to(device)
        model.load_state_dict(torch.load("nifty_multivariate_model.pth", map_location=device))
        model.eval()
        
    
        with torch.no_grad():
            prediction = model(X_live).cpu().numpy()
            
        
        dummy_pred = np.zeros((1, 4))
        dummy_pred[0, 0] = prediction[0][0]
        predicted_price = scaler.inverse_transform(dummy_pred)[0, 0]
        
        # --- 4. Results ---
        last_date = df.index[-1]
        next_date = last_date + BDay(1)
        formatted_date = next_date.strftime("%B %d, %Y")

        st.success("Prediction Complete!")
        st.metric(label=f"Predicted Nifty 50 Close ({formatted_date})", value=f"₹ {predicted_price:,.2f}")
        
        # Plotting 60 days prediction
        st.subheader("Market Context")
        last_60_closes = df['Close'].values[-60:]
        
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(range(60), last_60_closes, label="Actual Close Prices", color="blue")
        ax.scatter(60, predicted_price, color="red", s=100, label="AI Prediction", zorder=5)
        ax.set_title(f"Last 60 Days + Prediction for {formatted_date}")
        ax.legend()
        ax.grid(True)
        st.pyplot(fig)