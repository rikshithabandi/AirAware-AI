
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

# 1. Load data
data = np.load("delhi_lstm_data.npz")
X = data["X"]
y = data["y"]

# 2. Chronological split
split = int(len(X) * 0.8)

X_train = X[:split]
y_train = y[:split]
X_test = X[split:]
y_test = y[split:]

# 3. Normalize using training data only
mean = X_train.mean()
std = X_train.std()

if std == 0:
    raise ValueError("Training data has no variation.")

X_train = (X_train - mean) / std
X_test = (X_test - mean) / std
y_train = (y_train - mean) / std
y_test = (y_test - mean) / std

# 4. Convert to tensors
X_train = torch.tensor(X_train, dtype=torch.float32).unsqueeze(-1)
y_train = torch.tensor(y_train, dtype=torch.float32).unsqueeze(-1)
X_test = torch.tensor(X_test, dtype=torch.float32).unsqueeze(-1)
y_test = torch.tensor(y_test, dtype=torch.float32).unsqueeze(-1)

train_loader = DataLoader(
    TensorDataset(X_train, y_train),
    batch_size=8,
    shuffle=False
)

# 5. LSTM model
class AirQualityLSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=1,
            hidden_size=32,
            num_layers=1,
            batch_first=True
        )
        self.fc = nn.Linear(32, 1)

    def forward(self, x):
        output, _ = self.lstm(x)
        return self.fc(output[:, -1, :])

model = AirQualityLSTM()
criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# 6. Train
for epoch in range(100):
    model.train()
    total_loss = 0

    for inputs, targets in train_loader:
        optimizer.zero_grad()
        predictions = model(inputs)
        loss = criterion(predictions, targets)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    if (epoch + 1) % 10 == 0:
        print(
            f"Epoch [{epoch + 1}/100], "
            f"Loss: {total_loss / len(train_loader):.4f}"
        )

# 7. LSTM predictions
model.eval()

with torch.no_grad():
    lstm_predictions = model(X_test).squeeze().numpy()

lstm_predictions = lstm_predictions * std + mean
actual = y_test.squeeze().numpy() * std + mean

# 8. Yesterday baseline
# Last value in each 7-day input sequence is yesterday's PM2.5.
baseline_predictions = X_test[:, -1, 0].numpy() * std + mean

# 9. Evaluation
def evaluate(name, predictions):
    mae = np.mean(np.abs(actual - predictions))
    rmse = np.sqrt(np.mean((actual - predictions) ** 2))

    print(f"\n{name}")
    print(f"MAE: {mae:.2f}")
    print(f"RMSE: {rmse:.2f}")

    return mae, rmse

print("\nMODEL COMPARISON")

lstm_mae, lstm_rmse = evaluate("LSTM", lstm_predictions)
base_mae, base_rmse = evaluate("Yesterday Baseline", baseline_predictions)

print("\nConclusion:")
if lstm_mae < base_mae:
    print("LSTM has lower MAE than the baseline.")
else:
    print("Yesterday Baseline has lower MAE than LSTM.")

# 10. Save model
torch.save(model.state_dict(), "airaware_lstm.pth")
print("\nModel saved successfully.")
