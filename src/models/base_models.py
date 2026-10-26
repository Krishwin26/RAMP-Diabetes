"""
RAMP-Diabetes Base Machine Learning Classifiers
Implements:
- XGBoost Classifier (Primary non-invasive benchmark)
- LightGBM Classifier
- L2-Regularized Logistic Regression (Clinical standard benchmark)
- Random Forest
- Multi-Layer Perceptron (PyTorch MLP with CUDA/MPS/CPU auto-detection)
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier


def get_torch_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    else:
        return torch.device("cpu")


def get_base_model(model_name="xgboost", random_state=42):
    """
    Factory function returning pre-configured baseline models.
    """
    name = model_name.lower()
    if name == "xgboost":
        return XGBClassifier(
            n_estimators=100,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            random_state=random_state,
            n_jobs=-1
        )
    elif name == "lightgbm":
        return LGBMClassifier(
            n_estimators=100,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=random_state,
            verbose=-1,
            n_jobs=-1
        )
    elif name == "logistic_regression":
        return LogisticRegression(
            C=1.0,
            penalty="l2",
            solver="lbfgs",
            max_iter=1000,
            random_state=random_state
        )
    elif name == "random_forest":
        return RandomForestClassifier(
            n_estimators=100,
            max_depth=6,
            random_state=random_state,
            n_jobs=-1
        )
    elif name == "mlp":
        return PyTorchMLPWrapper(random_state=random_state)
    else:
        raise ValueError(f"Unknown model name: {model_name}")


class PyTorchMLP(nn.Module):
    def __init__(self, input_dim, hidden_dims=[64, 32], dropout_rate=0.2):
        super().__init__()
        layers = []
        curr_dim = input_dim
        for h in hidden_dims:
            layers.append(nn.Linear(curr_dim, h))
            layers.append(nn.BatchNorm1d(h))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout_rate))
            curr_dim = h
        layers.append(nn.Linear(curr_dim, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x).squeeze(-1)


class PyTorchMLPWrapper:
    def __init__(self, hidden_dims=[64, 32], epochs=30, batch_size=128, lr=1e-3, random_state=42):
        self.hidden_dims = hidden_dims
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.random_state = random_state
        self.device = get_torch_device()
        self.model = None

    def fit(self, X, y):
        torch.manual_seed(self.random_state)
        X_t = torch.tensor(X, dtype=torch.float32)
        y_t = torch.tensor(y, dtype=torch.float32)

        dataset = TensorDataset(X_t, y_t)
        loader = DataLoader(dataset, batch_size=self.batch_size, shuffle=True)

        self.model = PyTorchMLP(input_dim=X.shape[1], hidden_dims=self.hidden_dims).to(self.device)
        optimizer = optim.Adam(self.model.parameters(), lr=self.lr, weight_decay=1e-4)
        criterion = nn.BCEWithLogitsLoss()

        self.model.train()
        for epoch in range(self.epochs):
            for batch_x, batch_y in loader:
                batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)
                optimizer.zero_grad()
                logits = self.model(batch_x)
                loss = criterion(logits, batch_y)
                loss.backward()
                optimizer.step()
        return self

    def predict_proba(self, X):
        self.model.eval()
        X_t = torch.tensor(X, dtype=torch.float32).to(self.device)
        with torch.no_grad():
            logits = self.model(X_t)
            probs_1 = torch.sigmoid(logits).cpu().numpy()
        probs_0 = 1.0 - probs_1
        return np.vstack([probs_0, probs_1]).T

    def predict(self, X):
        probs = self.predict_proba(X)[:, 1]
        return (probs >= 0.5).astype(int)
