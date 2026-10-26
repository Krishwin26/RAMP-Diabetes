"""
SelectiveNet: Deep Architecture with Integrated Rejection Head
Implements: Geifman & El-Yaniv (ICML 2019)
Loss: L_sel = alpha * L_selective(f, g) + (1 - alpha) * L_standard(h) + lambda * max(0, c - Phi(g))^2
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from .base_models import get_torch_device


class SelectiveNetArchitecture(nn.Module):
    def __init__(self, input_dim, feature_dim=32):
        super().__init__()
        # Shared backbone
        self.backbone = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, feature_dim),
            nn.BatchNorm1d(feature_dim),
            nn.ReLU()
        )
        # Prediction head f
        self.pred_head = nn.Sequential(
            nn.Linear(feature_dim, 16),
            nn.ReLU(),
            nn.Linear(16, 1)
        )
        # Selection head g
        self.select_head = nn.Sequential(
            nn.Linear(feature_dim, 16),
            nn.ReLU(),
            nn.Linear(16, 1),
            nn.Sigmoid()
        )
        # Auxiliary prediction head h
        self.aux_head = nn.Sequential(
            nn.Linear(feature_dim, 16),
            nn.ReLU(),
            nn.Linear(16, 1)
        )

    def forward(self, x):
        feat = self.backbone(x)
        f_logits = self.pred_head(feat).squeeze(-1)
        g_select = self.select_head(feat).squeeze(-1)
        h_logits = self.aux_head(feat).squeeze(-1)
        return f_logits, g_select, h_logits


class SelectiveNetWrapper:
    def __init__(self, target_coverage=0.80, alpha=0.5, lambda_cov=32.0, epochs=25, batch_size=128, lr=1e-3, random_state=42):
        self.target_coverage = target_coverage
        self.alpha = alpha
        self.lambda_cov = lambda_cov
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

        ds = TensorDataset(X_t, y_t)
        loader = DataLoader(ds, batch_size=self.batch_size, shuffle=True)

        self.model = SelectiveNetArchitecture(input_dim=X.shape[1]).to(self.device)
        optimizer = optim.Adam(self.model.parameters(), lr=self.lr, weight_decay=1e-4)
        bce = nn.BCEWithLogitsLoss(reduction="none")
        bce_aux = nn.BCEWithLogitsLoss()

        self.model.train()
        for epoch in range(self.epochs):
            for batch_x, batch_y in loader:
                batch_x, batch_y = batch_x.to(self.device), batch_y.to(self.device)
                optimizer.zero_grad()

                f_logits, g_select, h_logits = self.model(batch_x)
                
                # Selective risk
                loss_f = bce(f_logits, batch_y)
                empirical_cov = torch.mean(g_select)
                selective_loss = torch.sum(loss_f * g_select) / (torch.sum(g_select) + 1e-7)

                # Auxiliary loss
                aux_loss = bce_aux(h_logits, batch_y)

                # Coverage penalty
                cov_penalty = torch.clamp(self.target_coverage - empirical_cov, min=0.0) ** 2

                total_loss = self.alpha * selective_loss + (1.0 - self.alpha) * aux_loss + self.lambda_cov * cov_penalty
                total_loss.backward()
                optimizer.step()
        return self

    def predict_proba_and_selection(self, X):
        self.model.eval()
        X_t = torch.tensor(X, dtype=torch.float32).to(self.device)
        with torch.no_grad():
            f_logits, g_select, _ = self.model(X_t)
            probs_1 = torch.sigmoid(f_logits).cpu().numpy()
            select = (g_select >= 0.5).cpu().numpy().astype(int)
        probs_0 = 1.0 - probs_1
        probs = np.vstack([probs_0, probs_1]).T
        return probs, select
