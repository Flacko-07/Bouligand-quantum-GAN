import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

class ConvSurrogate(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv3d(1, 16, kernel_size=3, padding=1), nn.ReLU(),
            nn.Conv3d(16, 32, kernel_size=3, padding=1), nn.ReLU(),
            nn.Conv3d(32, 64, kernel_size=3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool3d(1)
        )
        self.fc = nn.Sequential(
            nn.Linear(64, 32), nn.ReLU(),
            nn.Linear(32, 1)
        )

    def forward(self, x):
        # x shape (batch, 48) -> (batch, 1, 3, 4, 4)
        x = x.view(-1, 1, 3, 4, 4)
        x = self.conv(x)
        x = x.view(x.size(0), -1)
        return self.fc(x).view(-1)

class Surrogate:
    def __init__(self, lr=0.001, epochs=400, batch_size=256):
        self.model = ConvSurrogate()
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.y_mean = None
        self.y_std = None

    def train(self, X, y):
        self.y_mean = y.mean()
        self.y_std = y.std() + 1e-9
        y_norm = (y - self.y_mean) / self.y_std
        X_t = torch.tensor(X, dtype=torch.float32)
        y_t = torch.tensor(y_norm, dtype=torch.float32)
        loader = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(X_t, y_t),
            batch_size=self.batch_size, shuffle=True
        )
        optimizer = optim.Adam(self.model.parameters(), lr=self.lr)
        criterion = nn.MSELoss()
        self.model.train()
        for epoch in range(self.epochs):
            epoch_loss = 0.0
            for bx, by in loader:
                optimizer.zero_grad()
                pred = self.model(bx)
                loss = criterion(pred, by)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item() * bx.size(0)
            if (epoch+1) % 100 == 0:
                print(f"  Epoch {epoch+1}/{self.epochs}, Loss: {epoch_loss/len(X_t):.6f}")

    def predict(self, X):
        self.model.eval()
        with torch.no_grad():
            X_t = torch.tensor(X.reshape(-1, 48), dtype=torch.float32)
            pred_norm = self.model(X_t).numpy()
        return pred_norm * self.y_std + self.y_mean

    def score(self, bitstring):
        inp = np.array(bitstring).reshape(1, -1)
        return self.predict(inp)[0]