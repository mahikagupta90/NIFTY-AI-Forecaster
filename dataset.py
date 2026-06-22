import yfinance as yf
import numpy as np
import pandas as pd
import torch
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import MinMaxScaler

def get_multivariate_dataloaders(ticker='^NSEI', window_size=30, batch_size=64):
    print(f"📡 Fetching Multivariate data for {ticker}...")
    df = yf.download(ticker, start='2016-01-01', end='2026-01-01')
    df['MA_10'] = df['Close'].rolling(window=10).mean()
    df['MA_50'] = df['Close'].rolling(window=50).mean()

    df = df.dropna()

    features = ['Close', 'Volume', 'MA_10', 'MA_50']
    raw_data = df[features].values

    # 3. Scaling
    scaler = MinMaxScaler(feature_range=(0, 1))
    scaled_data = scaler.fit_transform(raw_data)

    # 4. Create sliding windows
    X_data, y_data = [], []
    for i in range(len(scaled_data) - window_size):
        # X gets all 4 features for the 30 days
        X_data.append(scaled_data[i : i + window_size, :])
        # y ONLY gets the 'Close' price of day 31 (Index 0 of our features list)
        y_data.append(scaled_data[i + window_size, 0])

    X_data, y_data = np.array(X_data), np.array(y_data)

    # 5. Train-Test Split (80/20)
    split_index = int(len(X_data) * 0.80)
    X_train, X_test = X_data[:split_index], X_data[split_index:]
    y_train, y_test = y_data[:split_index], y_data[split_index:]

    # Convert to Tensors
    train_dataset = TensorDataset(torch.tensor(X_train, dtype=torch.float32), 
                                  torch.tensor(y_train, dtype=torch.float32))
    test_dataset = TensorDataset(torch.tensor(X_test, dtype=torch.float32), 
                                 torch.tensor(y_test, dtype=torch.float32))

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, test_loader, scaler, X_test, y_test