📈 Nifty 50 AI Forecaster (Version 2.0)
An end-to-end deep learning pipeline that uses a custom Multivariate LSTM (Long Short-Term Memory) neural network built in PyTorch to predict the next day's closing price of the Nifty 50 index.

This version upgrades the system from a single-feature baseline to a multivariate architecture, incorporating market momentum, volume, and moving averages to significantly improve tracking accuracy.

🛠️ Tech Stack & Architecture
Framework: PyTorch (Deep Learning Engine)
Frontend UI: Streamlit (Interactive Web Dashboard)
Data Source: Yahoo Finance API (yfinance)
Core Architecture: Custom 2-layer LSTM connected to a Feed-Forward (Linear) output layer.
Feature Engineering: * Close (Target variable)
Volume (Market liquidity indicator)
MA_10 (10-Day Moving Average for short-term momentum)
MA_50 (50-Day Moving Average for medium-term trend tracking)
📊 Performance Metrics (V2 Upgrade)
By transitioning to a multivariate model and processing a 30-day chronological sliding window, the network achieved a massive optimization breakthrough during training:

Training Epochs: 80
Loss Function: Mean Squared Error (MSE)
Final Evaluation Loss: 0.000098 (Data scaled between [0, 1])
🚀 Local Installation & Setup
Clone the Repository:

git clone [https://github.com/coderunner786/Nifty-LSTMForecaster-V2.git](https://github.com/coderunner786/Nifty-LSTMForecaster-V2.git)
cd Nifty-LSTMForecaster-V2
Set Up Virtual Environment: Bash python -m venv venv

Windows:
.\venv\Scripts\activate

Mac/Linux:
source venv/bin/activate

Install Dependencies: Bash pip install -r requirements.txt

How to Run To evaluate the model and view performance plots: Bash python evaluate.py

To launch the interactive Streamlit Web UI:

Bash streamlit run app.py

🧠 Model Pipeline Details ETL Pipeline: Automatically pulls historical data from 2016 to the present day, calculates technical indicators, drops null values, and normalizes features using MinMaxScaler.

Temporal Windowing: Converts tabular data into temporal sequences of shape [batch_size, 30, 4] representing 30 consecutive trading days.

Inference Engine: Loads the pre-trained nifty_multivariate_model.pth state dictionary, tracks live daily updates, runs the forward pass, and applies an inverse transformation to output the real-world Rupee (₹) value.

The Final Push Sequence
Now that your .gitignore and README.md are perfect, here is your exact, customized command list to push this to GitHub.

Step 1: Go to GitHub.com right now and create a brand new, empty repository named exactly Nifty-LSTMForecaster-V2. (Do not check the boxes to add a README or .gitignore there).

Step 2: Open your terminal in VS Code (ensure you are in the V2 folder), and run these commands one by one:

git init
git add .
git commit -m "Initial commit: Production ready Nifty AI"
git branch -M main
git remote add origin https://github.com/coderunner786/Nifty-LSTMForecaster-V2.git
git push -u origin main