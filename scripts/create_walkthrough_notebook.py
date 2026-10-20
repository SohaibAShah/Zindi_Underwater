import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

cells = [
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "# 🐋 Underwater Vessel Noise Challenge — End-to-End Solution Walkthrough\n",
            "### Sponsored by the French Embassy in South Africa, SAEON, SANBI & SA URN Consortium\n",
            "\n",
            "- **Competition**: [Underwater Vessel Noise Challenge](https://zindi.world/competitions/french-embassy-underwater-vessel-noise-challenge)\n",
            "- **Task**: Estimate the fraction of underwater acoustic energy contributed by vessel radiated noise (`share_added_vessel`) and vessel presence evidence (`score_added_vessel`).\n",
            "- **Primary Metric**: Leaderboard Score = $1.0 - \\text{RMSE}(\\text{share\\_added\\_vessel})$.\n",
            "- **Diagnostic Metric**: ROC-AUC on `score_added_vessel`.\n",
            "- **Winning Architecture**: **Two-Stage Hurdle Architecture**\n",
            "  - **Stage 1 (Binary Detection Classifier)**: 5-Fold LightGBM + XGBoost + CatBoost predicting $P(\\text{vessel added}) \\in [0, 1]$. Directly satisfies `score_added_vessel` and eliminates zero-window MSE penalties.\n",
            "  - **Stage 2 (Conditional Regressor)**: 5-Fold GBDTs predicting energy fraction $S \\in [0, 1]$ conditioned on vessel presence ($Y > 0$).\n",
            "  - **Hurdle Gating**: $\\widehat{\\text{share}} = P \\times S$. Windows with no vessel addition naturally receive $\\widehat{\\text{share}} \\to 0$.\n",
            "  - **Multi-GBDT Ensembling**: Optimal Nelder-Mead blending across LightGBM, XGBoost, and CatBoost."
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 1. Environment Setup & Imports"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "import os\n",
            "import sys\n",
            "from pathlib import Path\n",
            "import numpy as np\n",
            "import pandas as pd\n",
            "import matplotlib.pyplot as plt\n",
            "import seaborn as sns\n",
            "from scipy.optimize import minimize\n",
            "\n",
            "sys.path.insert(0, str(Path.cwd().parent if Path.cwd().name == 'notebooks' else Path.cwd()))\n",
            "from src.utils import seed_everything, evaluate_metrics, save_submission\n",
            "from src.features import prepare_datasets\n",
            "from src.models import train_hurdle_lgb_cv, train_hurdle_xgb_cv, train_hurdle_catboost_cv\n",
            "\n",
            "seed_everything(42)\n",
            "sns.set_theme(style='whitegrid')\n",
            "print('Environment and libraries ready!')"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 2. Load Datasets & Inspect Zero-Inflation Properties"
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "data_dir = Path('data/raw') if Path('data/raw').exists() else Path('../data/raw')\n",
            "train = pd.read_csv(data_dir / 'Train.csv')\n",
            "test = pd.read_csv(data_dir / 'Test.csv')\n",
            "\n",
            "print(f'Train shape: {train.shape}')\n",
            "print(f'Test shape : {test.shape}')\n",
            "zero_pct = (train['share_added_vessel'] == 0.0).mean() * 100\n",
            "print(f'Zero share ambient background windows: {zero_pct:.1f}%')\n",
            "print(f'Positive vessel addition windows      : {100 - zero_pct:.1f}%')\n",
            "print('\\nTarget share_added_vessel summary (positive windows):')\n",
            "print(train.loc[train['share_added_vessel'] > 0, 'share_added_vessel'].describe())"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 3. Acoustic Physics & 2D Spectrogram Visualization\n",
            "Each 375-element row corresponds to a 15-minute continuous observation window across 25 logarithmic Third-Octave Level (TOL) bands (31.6 Hz - 7943.3 Hz)."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "acoustic_cols = [c for c in test.columns if c != 'ID']\n",
            "sample_window = test[acoustic_cols].iloc[0].values.reshape(15, 25)\n",
            "\n",
            "fig, ax = plt.subplots(figsize=(10, 5))\n",
            "im = ax.imshow(sample_window.T, aspect='auto', origin='lower', cmap='viridis')\n",
            "ax.set_title('Acoustic Spectrogram: 15 Minutes x 25 TOL Frequency Bands')\n",
            "ax.set_xlabel('Time (Minutes: 0..14)')\n",
            "ax.set_ylabel('Third-Octave Frequency Band Index (0..24)')\n",
            "cbar = fig.colorbar(im, ax=ax)\n",
            "cbar.set_label('Sound Pressure Level (dB re 1 $\\mu$Pa$^2$)')\n",
            "plt.tight_layout()\n",
            "plt.show()"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 4. Acoustic Feature Engineering\n",
            "Extracting CPA envelope dynamics, linear power additions ($E = 10^{\\text{TOL}/10}$), excess energy over ambient floor, and subband spectral tilt."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "train_feat = prepare_datasets(train)\n",
            "test_feat = prepare_datasets(test, is_test=True)\n",
            "\n",
            "drop_cols = ['ID', 'share_added_vessel', 'score_added_vessel']\n",
            "feature_cols = [c for c in train_feat.columns if c not in drop_cols]\n",
            "\n",
            "X = train_feat[feature_cols].copy()\n",
            "X_test = test_feat[feature_cols].copy()\n",
            "y_share = train['share_added_vessel'].copy()\n",
            "y_binary = ((train['score_added_vessel'] > 0.5) | (y_share > 0.001)).astype(int)\n",
            "print(f'Engineered feature space: {X.shape[1]} features (from {len(feature_cols)} inputs)')"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 5. Two-Stage Hurdle Architecture Training (5-Fold CV)\n",
            "Training LightGBM, XGBoost, and CatBoost Two-Stage Hurdles with deterministic seeds."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "oof_share_lgb, test_share_lgb, oof_score_lgb, test_score_lgb, m_lgb = train_hurdle_lgb_cv(\n",
            "    X, y_binary, y_share, X_test, seed=42\n",
            ")\n",
            "oof_share_xgb, test_share_xgb, oof_score_xgb, test_score_xgb, m_xgb = train_hurdle_xgb_cv(\n",
            "    X, y_binary, y_share, X_test, seed=42\n",
            ")\n",
            "oof_share_cb, test_share_cb, oof_score_cb, test_score_cb, m_cb = train_hurdle_catboost_cv(\n",
            "    X, y_binary, y_share, X_test, seed=42\n",
            ")"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 6. Multi-Model Hurdle Ensembling & Optimization\n",
            "Optimizing blend weights via Nelder-Mead on OOF validation RMSE."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "def loss_fn(w):\n",
            "    weights = np.maximum(w, 0)\n",
            "    if weights.sum() == 0: return 999.0\n",
            "    weights /= weights.sum()\n",
            "    blend = weights[0]*oof_share_lgb + weights[1]*oof_share_xgb + weights[2]*oof_share_cb\n",
            "    return float(np.sqrt(np.mean((y_share.values - blend)**2)))\n",
            "\n",
            "res = minimize(loss_fn, [1/3, 1/3, 1/3], method='Nelder-Mead')\n",
            "opt_w = np.maximum(res.x, 0) / np.maximum(res.x, 0).sum()\n",
            "print(f'Optimal Hurdle Weights: LGB={opt_w[0]:.3f}, XGB={opt_w[1]:.3f}, CB={opt_w[2]:.3f}')\n",
            "\n",
            "oof_share_opt = opt_w[0]*oof_share_lgb + opt_w[1]*oof_share_xgb + opt_w[2]*oof_share_cb\n",
            "test_share_opt = opt_w[0]*test_share_lgb + opt_w[1]*test_share_xgb + opt_w[2]*test_share_cb\n",
            "oof_score_opt = opt_w[0]*oof_score_lgb + opt_w[1]*oof_score_xgb + opt_w[2]*oof_score_cb\n",
            "test_score_opt = opt_w[0]*test_score_lgb + opt_w[1]*test_score_xgb + opt_w[2]*test_score_cb\n",
            "\n",
            "final_metrics = evaluate_metrics(y_share.values, oof_share_opt, y_true_binary=y_binary.values, y_pred_score=oof_score_opt)\n",
            "print(f'Final Hurdle Ensemble OOF Score (1-RMSE): {final_metrics[\"leaderboard_score\"]:.5f}')\n",
            "print(f'Final Hurdle Ensemble OOF ROC-AUC       : {final_metrics[\"auc\"]:.5f}')"
        ]
    },
    {
        "cell_type": "markdown",
        "metadata": {},
        "source": [
            "## 7. Generate Validated Submission\n",
            "Adhering strictly to competition format: `ID`, `share_added_vessel`, `score_added_vessel`."
        ]
    },
    {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": [
            "out_sub = Path('submissions/sub_hurdle_ensemble_weighted.csv') if Path('submissions').exists() else Path('../submissions/sub_hurdle_ensemble_weighted.csv')\n",
            "save_submission(test['ID'], test_share_opt, test_score_opt, output_path=str(out_sub))\n",
            "print('Walkthrough complete! Validated submission generated.')"
        ]
    }
]

notebook = {
    "cells": cells,
    "metadata": {
        "kernelspec": {
            "display_name": "Python 3",
            "language": "python",
            "name": "python3"
        },
        "language_info": {
            "name": "python",
            "version": "3.11"
        }
    },
    "nbformat": 4,
    "nbformat_minor": 4
}

out_path = ROOT / "notebooks/Final_Solution_Walkthrough.ipynb"
with open(out_path, "w", encoding="utf-8") as f:
    json.dump(notebook, f, indent=2)

print(f"Generated walkthrough notebook at {out_path}")
