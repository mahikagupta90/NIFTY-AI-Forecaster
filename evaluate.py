import torch
import numpy as np
import matplotlib.pyplot as plt
from dataset import get_multivariate_dataloaders
from model import MultivariateLSTM

def evaluate_model():
    print(" Loading test data and model...")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    _, _, scaler, X_test, y_test = get_multivariate_dataloaders()
    
    # Load
    model = MultivariateLSTM().to(device)
    model.load_state_dict(torch.load("nifty_multivariate_model.pth"))
    model.eval() 

    print("🧠 Running predictions on unseen data...")
    with torch.no_grad():
        X_test_tensor = torch.tensor(X_test, dtype=torch.float32).to(device)
        predictions = model(X_test_tensor).cpu().numpy()

    # ---  UN-SCALING  ---
    
    dummy_pred = np.zeros((len(predictions), 4))
    dummy_pred[:, 0] = predictions[:, 0]
    unscaled_predictions = scaler.inverse_transform(dummy_pred)[:, 0]

    dummy_actual = np.zeros((len(y_test), 4))
    dummy_actual[:, 0] = y_test
    unscaled_actual = scaler.inverse_transform(dummy_actual)[:, 0]

    # Plot
    plt.figure(figsize=(12, 6))
    plt.plot(unscaled_actual, color='red', label='Actual Nifty 50 Price', alpha=0.7)
    plt.plot(unscaled_predictions, color='blue', label='Multivariate Predicted Price', alpha=0.9)
    plt.title('Nifty 50 Multivariate LSTM (Close, Vol, MA10, MA50)')
    plt.xlabel('Time (Days in Test Set)')
    plt.ylabel('Index Price')
    plt.legend()
    plt.grid(True)
    plt.show()

if __name__ == "__main__":
    evaluate_model()