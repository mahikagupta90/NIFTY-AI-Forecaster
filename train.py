import torch
import torch.nn as nn
import torch.optim as optim
from dataset import get_multivariate_dataloaders
from model import MultivariateLSTM

def train_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"⚙️ Running on device: {device}")

    # Load
    train_loader, test_loader, scaler, _, _ = get_multivariate_dataloaders()
    model = MultivariateLSTM().to(device)

    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    epochs = 80

    print("🚀 Starting Multivariate Training Loop...")
    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        
        for windows, targets in train_loader:
            windows, targets = windows.to(device), targets.to(device)
            
            optimizer.zero_grad()
            predictions = model(windows)
            loss = criterion(predictions, targets.unsqueeze(1)) 
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item()
            
        if (epoch + 1) % 10 == 0:
            print(f"Epoch [{epoch+1}/{epochs}] | Loss (MSE): {running_loss/len(train_loader):.6f}")

    print("🎉 Training Complete!")
    torch.save(model.state_dict(), "nifty_multivariate_model.pth")
    print(" Model saved as 'nifty_multivariate_model.pth'")

if __name__ == "__main__":
    train_model()