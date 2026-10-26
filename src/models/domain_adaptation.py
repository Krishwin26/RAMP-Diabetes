"""
RAMP-Diabetes Neural Domain Adaptation Baselines
Implements:
- Domain-Adversarial Neural Networks (DANN, Ganin et al. 2016) with Gradient Reversal Layer (GRL)
- Deep CORAL (Sun & Saenko 2016) Covariance Alignment
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.autograd import Function
from torch.utils.data import DataLoader, TensorDataset
from .base_models import get_torch_device


class GradReverse(Function):
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = alpha
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.neg() * ctx.alpha, None


class DANNModel(nn.Module):
    def __init__(self, input_dim, feature_dim=32):
        super().__init__()
        # Shared feature extractor
        self.feature_extractor = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, feature_dim),
            nn.BatchNorm1d(feature_dim),
            nn.ReLU()
        )
        # Task label predictor
        self.label_predictor = nn.Sequential(
            nn.Linear(feature_dim, 16),
            nn.ReLU(),
            nn.Linear(16, 1)
        )
        # Domain discriminator
        self.domain_discriminator = nn.Sequential(
            nn.Linear(feature_dim, 16),
            nn.ReLU(),
            nn.Linear(16, 1)
        )

    def forward(self, x, alpha=1.0):
        feat = self.feature_extractor(x)
        class_logits = self.label_predictor(feat).squeeze(-1)
        reverse_feat = GradReverse.apply(feat, alpha)
        domain_logits = self.domain_discriminator(reverse_feat).squeeze(-1)
        return class_logits, domain_logits


class DANNWrapper:
    def __init__(self, epochs=25, batch_size=128, lr=1e-3, alpha=0.5, random_state=42):
        self.epochs = epochs
        self.batch_size = batch_size
        self.lr = lr
        self.alpha = alpha
        self.random_state = random_state
        self.device = get_torch_device()
        self.model = None

    def fit(self, X_source, y_source, X_target):
        torch.manual_seed(self.random_state)
        n_source = len(X_source)
        n_target = len(X_target)
        n_min = min(n_source, n_target)

        src_ds = TensorDataset(torch.tensor(X_source[:n_min], dtype=torch.float32), torch.tensor(y_source[:n_min], dtype=torch.float32))
        tgt_ds = TensorDataset(torch.tensor(X_target[:n_min], dtype=torch.float32))

        src_loader = DataLoader(src_ds, batch_size=self.batch_size, shuffle=True)
        tgt_loader = DataLoader(tgt_ds, batch_size=self.batch_size, shuffle=True)

        self.model = DANNModel(input_dim=X_source.shape[1]).to(self.device)
        optimizer = optim.Adam(self.model.parameters(), lr=self.lr, weight_decay=1e-4)
        bce_loss = nn.BCEWithLogitsLoss()

        self.model.train()
        for epoch in range(self.epochs):
            for (x_s, y_s), (x_t,) in zip(src_loader, tgt_loader):
                x_s, y_s, x_t = x_s.to(self.device), y_s.to(self.device), x_t.to(self.device)
                optimizer.zero_grad()

                # Source task loss + source domain loss (label = 0)
                class_logits_s, domain_logits_s = self.model(x_s, self.alpha)
                loss_class = bce_loss(class_logits_s, y_s)
                loss_domain_s = bce_loss(domain_logits_s, torch.zeros_like(domain_logits_s))

                # Target domain loss (label = 1)
                _, domain_logits_t = self.model(x_t, self.alpha)
                loss_domain_t = bce_loss(domain_logits_t, torch.ones_like(domain_logits_t))

                total_loss = loss_class + 0.5 * (loss_domain_s + loss_domain_t)
                total_loss.backward()
                optimizer.step()
        return self

    def predict_proba(self, X):
        self.model.eval()
        X_t = torch.tensor(X, dtype=torch.float32).to(self.device)
        with torch.no_grad():
            class_logits, _ = self.model(X_t, 0.0)
            probs_1 = torch.sigmoid(class_logits).cpu().numpy()
        probs_0 = 1.0 - probs_1
        return np.vstack([probs_0, probs_1]).T
