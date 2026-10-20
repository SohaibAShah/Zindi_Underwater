"""
Deep Learning Neural Architectures for Underwater Vessel Noise Challenge.

Features:
1. Multi-Modal Acoustic Spectrogram Net (UnderwaterSpecNet):
   - 2D Spectrogram Convolutional Encoder (Conv2d, Squeeze-and-Excitation, BatchNorm, GELU)
   - Temporal Bi-GRU Sequence Encoder across the 15-minute time steps
   - Tabular MLP Branch incorporating the 86 time-invariant acoustic physics features
   - Two-Stage Multi-Task Hurdle Heads (Binary Detection P + Conditional Share S)
2. GPU-Accelerated Mixed Precision Training (torch.amp.autocast)
3. 5-Fold Cross-Validation with strict reproducibility (deterministic seeds)
"""

import os
import math
import random
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import KFold
from src.utils import evaluate_metrics


# =====================================================================
# Squeeze-and-Excitation Attention Block for Spectrograms
# =====================================================================

class SEBlock(nn.Module):
    def __init__(self, channels, reduction=4):
        super().__init__()
        self.fc = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(channels, max(4, channels // reduction)),
            nn.GELU(),
            nn.Linear(max(4, channels // reduction), channels),
            nn.Sigmoid()
        )

    def forward(self, x):
        b, c, _, _ = x.shape
        w = self.fc(x).view(b, c, 1, 1)
        return x * w


# =====================================================================
# Spectrogram 2D Conv Block with Residual Connection
# =====================================================================

class ConvBlock2D(nn.Module):
    def __init__(self, in_c, out_c, kernel_size=(3, 3), stride=(1, 1), padding=(1, 1)):
        super().__init__()
        self.conv1 = nn.Conv2d(in_c, out_c, kernel_size=kernel_size, stride=stride, padding=padding, bias=False)
        self.bn1 = nn.BatchNorm2d(out_c)
        self.conv2 = nn.Conv2d(out_c, out_c, kernel_size=kernel_size, padding=padding, bias=False)
        self.bn2 = nn.BatchNorm2d(out_c)
        self.se = SEBlock(out_c)
        self.shortcut = nn.Sequential()
        if in_c != out_c or stride != (1, 1):
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_c, out_c, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_c)
            )

    def forward(self, x):
        res = self.shortcut(x)
        out = F.gelu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.se(out)
        out = F.gelu(out + res)
        return out


# =====================================================================
# Multi-Modal Underwater SpecNet Architecture
# =====================================================================

class UnderwaterSpecNet(nn.Module):
    def __init__(self, tab_dim: int = 86, hidden_dim: int = 128, dropout: float = 0.25):
        super().__init__()
        
        # 1. Spectrogram 2D Convolutional Backbone (input: B, 1, 15, 25)
        self.spec_stem = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=(3, 3), padding=(1, 1), bias=False),
            nn.BatchNorm2d(32),
            nn.GELU()
        )
        self.spec_block1 = ConvBlock2D(32, 64, kernel_size=(3, 3))
        self.spec_pool1 = nn.MaxPool2d(kernel_size=(2, 2), stride=(2, 2))  # -> (7, 12)
        self.spec_block2 = ConvBlock2D(64, 128, kernel_size=(3, 3))
        self.spec_pool2 = nn.AdaptiveAvgPool2d((1, 1))
        
        # 2. Temporal Sequence Bi-GRU (input: B, 15, 25)
        self.gru = nn.GRU(
            input_size=25,
            hidden_size=64,
            num_layers=2,
            batch_first=True,
            bidirectional=True,
            dropout=dropout
        )
        self.gru_fc = nn.Linear(128, 64)
        
        # 3. Tabular Acoustic Physics MLP Branch
        self.tab_mlp = nn.Sequential(
            nn.BatchNorm1d(tab_dim),
            nn.Linear(tab_dim, 128),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(128, 64),
            nn.GELU()
        )
        
        # 4. Multimodal Fusion Head
        # spec: 128 + gru: 64 + tab: 64 = 256
        fusion_dim = 128 + 64 + 64
        self.fusion = nn.Sequential(
            nn.Linear(fusion_dim, hidden_dim),
            nn.BatchNorm1d(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout)
        )
        
        # 5. Two-Stage Hurdle Multi-Task Heads
        # Head A: Detection Logit for vessel presence
        self.head_presence = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.GELU(),
            nn.Linear(64, 1)
        )
        
        # Head B: Conditional Vessel Energy Share S in [0, 1]
        self.head_share = nn.Sequential(
            nn.Linear(hidden_dim, 64),
            nn.GELU(),
            nn.Linear(64, 1),
            nn.Sigmoid()
        )

    def forward(self, spec_2d, tab_features):
        # spec_2d shape: (B, 1, 15, 25)
        b = spec_2d.size(0)
        
        # Branch 1: Spectrogram 2D Conv
        s = self.spec_stem(spec_2d)
        s = self.spec_block1(s)
        s = self.spec_pool1(s)
        s = self.spec_block2(s)
        s = self.spec_pool2(s).view(b, -1)  # (B, 128)
        
        # Branch 2: Temporal Bi-GRU across 15 minutes
        seq = spec_2d.squeeze(1)  # (B, 15, 25)
        gru_out, _ = self.gru(seq)  # (B, 15, 128)
        gru_pooled = torch.mean(gru_out, dim=1)  # (B, 128)
        gru_emb = F.gelu(self.gru_fc(gru_pooled))  # (B, 64)
        
        # Branch 3: Tabular MLP
        tab_emb = self.tab_mlp(tab_features)  # (B, 64)
        
        # Fusion
        fused = torch.cat([s, gru_emb, tab_emb], dim=1)  # (B, 256)
        rep = self.fusion(fused)  # (B, hidden_dim)
        
        logit_presence = self.head_presence(rep).squeeze(-1)  # (B,)
        prob = torch.sigmoid(logit_presence)  # (B,)
        cond_share = self.head_share(rep).squeeze(-1)  # (B,)
        
        # Hurdle Expected Value
        hurdle_share = prob * cond_share
        return logit_presence, prob, cond_share, hurdle_share


# =====================================================================
# PyTorch Dataset
# =====================================================================

class AcousticSpectrogramDataset(Dataset):
    def __init__(self, spec_array, tab_array, y_share=None, y_binary=None):
        # spec_array shape: (N, 15, 25)
        self.spec = torch.tensor(np.asarray(spec_array, dtype=np.float32)).unsqueeze(1)  # (N, 1, 15, 25)
        self.tab = torch.tensor(np.asarray(tab_array, dtype=np.float32))
        self.y_share = torch.tensor(np.asarray(y_share, dtype=np.float32)) if y_share is not None else None
        self.y_binary = torch.tensor(np.asarray(y_binary, dtype=np.float32)) if y_binary is not None else None

    def __len__(self):
        return len(self.spec)

    def __getitem__(self, idx):
        item = {
            "spec": self.spec[idx],
            "tab": self.tab[idx]
        }
        if self.y_share is not None:
            item["y_share"] = self.y_share[idx]
            item["y_binary"] = self.y_binary[idx]
        return item


# =====================================================================
# 5-Fold Cross-Validation Training Pipeline for Deep Learning
# =====================================================================

def train_specnet_cv(
    X_spec_train,
    X_tab_train,
    y_share,
    y_binary,
    X_spec_test,
    X_tab_test,
    n_splits: int = 5,
    epochs: int = 35,
    batch_size: int = 64,
    lr: float = 1e-3,
    seed: int = 42,
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
):
    print(f"\n========== Training Deep Learning SpecNet (5-Fold CV, Device: {device}, Seed: {seed}) ==========", flush=True)
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    
    oof_share = np.zeros(len(X_spec_train))
    oof_prob = np.zeros(len(X_spec_train))
    test_share = np.zeros(len(X_spec_test))
    test_prob = np.zeros(len(X_spec_test))
    
    test_dataset = AcousticSpectrogramDataset(X_spec_test, X_tab_test)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    
    tab_dim = X_tab_train.shape[1]
    
    for fold, (train_idx, val_idx) in enumerate(kf.split(X_spec_train, y_share)):
        # Deterministic per-fold seed
        torch.manual_seed(seed + fold * 100)
        
        # Split data
        spec_tr, tab_tr = X_spec_train[train_idx], X_tab_train[train_idx]
        y_sh_tr, y_bin_tr = y_share[train_idx], y_binary[train_idx]
        
        spec_va, tab_va = X_spec_train[val_idx], X_tab_train[val_idx]
        y_sh_va, y_bin_va = y_share[val_idx], y_binary[val_idx]
        
        train_ds = AcousticSpectrogramDataset(spec_tr, tab_tr, y_sh_tr, y_bin_tr)
        val_ds = AcousticSpectrogramDataset(spec_va, tab_va, y_sh_va, y_bin_va)
        
        train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True)
        val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)
        
        model = UnderwaterSpecNet(tab_dim=tab_dim).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-5)
        scaler = torch.amp.GradScaler('cuda') if device == "cuda" else None
        
        best_val_rmse = float("inf")
        best_va_preds = None
        best_va_probs = None
        best_model_state = None
        
        for epoch in range(epochs):
            model.train()
            train_loss_total = 0.0
            
            for batch in train_loader:
                spec = batch["spec"].to(device)
                tab = batch["tab"].to(device)
                y_sh = batch["y_share"].to(device)
                y_bin = batch["y_binary"].to(device)
                
                optimizer.zero_grad()
                
                if device == "cuda":
                    with torch.amp.autocast('cuda'):
                        logit_presence, prob, cond_share, hurdle_pred = model(spec, tab)
                        loss_bce = F.binary_cross_entropy_with_logits(logit_presence, y_bin)
                        loss_mse = F.mse_loss(hurdle_pred, y_sh)
                        loss = loss_bce + 5.0 * loss_mse
                    scaler.scale(loss).backward()
                    scaler.step(optimizer)
                    scaler.update()
                else:
                    logit_presence, prob, cond_share, hurdle_pred = model(spec, tab)
                    loss_bce = F.binary_cross_entropy_with_logits(logit_presence, y_bin)
                    loss_mse = F.mse_loss(hurdle_pred, y_sh)
                    loss = loss_bce + 5.0 * loss_mse
                    loss.backward()
                    optimizer.step()
                    
                train_loss_total += loss.item()
                
            scheduler.step()
            
            # Validation
            model.eval()
            va_preds_list = []
            va_probs_list = []
            
            with torch.no_grad():
                for batch in val_loader:
                    spec = batch["spec"].to(device)
                    tab = batch["tab"].to(device)
                    if device == "cuda":
                        with torch.amp.autocast('cuda'):
                            _, prob, cond, hurdle = model(spec, tab)
                    else:
                        _, prob, cond, hurdle = model(spec, tab)
                    va_preds_list.extend(hurdle.cpu().numpy())
                    va_probs_list.extend(prob.cpu().numpy())
                    
            va_preds_arr = np.clip(np.array(va_preds_list), 0.0, 1.0)
            va_probs_arr = np.clip(np.array(va_probs_list), 0.0, 1.0)
            
            val_rmse = float(np.sqrt(np.mean((y_sh_va - va_preds_arr) ** 2)))
            
            if val_rmse < best_val_rmse:
                best_val_rmse = val_rmse
                best_va_preds = va_preds_arr
                best_va_probs = va_probs_arr
                best_model_state = {k: v.cpu() for k, v in model.state_dict().items()}
                
        # Store best fold predictions
        oof_share[val_idx] = best_va_preds
        oof_prob[val_idx] = best_va_probs
        
        fold_metrics = evaluate_metrics(
            y_sh_va, best_va_preds,
            y_true_binary=y_bin_va, y_pred_score=best_va_probs
        )
        print(
            f"  Fold {fold+1}/{n_splits} | AUC: {fold_metrics['auc']:.5f} | "
            f"RMSE: {fold_metrics['rmse']:.5f} | Leaderboard Score (1-RMSE): {fold_metrics['leaderboard_score']:.5f}",
            flush=True
        )
        
        # Test predictions with best fold model
        model.load_state_dict({k: v.to(device) for k, v in best_model_state.items()})
        model.eval()
        fold_test_preds = []
        fold_test_probs = []
        
        with torch.no_grad():
            for batch in test_loader:
                spec = batch["spec"].to(device)
                tab = batch["tab"].to(device)
                if device == "cuda":
                    with torch.amp.autocast('cuda'):
                        _, prob, cond, hurdle = model(spec, tab)
                else:
                    _, prob, cond, hurdle = model(spec, tab)
                fold_test_preds.extend(hurdle.cpu().numpy())
                fold_test_probs.extend(prob.cpu().numpy())
                
        test_share += np.clip(np.array(fold_test_preds), 0.0, 1.0) / n_splits
        test_prob += np.clip(np.array(fold_test_probs), 0.0, 1.0) / n_splits
        
    overall_metrics = evaluate_metrics(
        y_share, oof_share,
        y_true_binary=y_binary, y_pred_score=oof_prob
    )
    print(
        f">> SpecNet Deep Learning Overall | AUC: {overall_metrics['auc']:.5f} | "
        f"OOF RMSE: {overall_metrics['rmse']:.5f} | Leaderboard Score (1-RMSE): {overall_metrics['leaderboard_score']:.5f} <<",
        flush=True
    )
    return oof_share, test_share, oof_prob, test_prob, overall_metrics
