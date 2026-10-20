import os
import random
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error, roc_auc_score


def seed_everything(seed: int = 42):
    """
    Set random seed across Python, NumPy, OS hash seed, and machine learning frameworks
    for 100% strict leaderboard reproducibility.
    """
    random.seed(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass


def db_to_linear(db_array):
    """
    Convert acoustic Third-Octave Band Level (TOL in dB re 1 uPa^2) to linear acoustic energy/power.
    Linear energy P = 10^(dB / 10). Physical acoustic energy adds up linearly.
    """
    return np.power(10.0, np.asarray(db_array) / 10.0)


def linear_to_db(linear_array, eps: float = 1e-12):
    """Convert linear acoustic energy/power back to decibels (dB re 1 uPa^2)."""
    return 10.0 * np.log10(np.maximum(np.asarray(linear_array), eps))


def evaluate_metrics(y_true_share, y_pred_share, y_true_binary=None, y_pred_score=None):
    """
    Evaluates competition metrics:
    - Primary Metric: RMSE on share_added_vessel
    - Leaderboard Score: 1.0 - RMSE (Higher is better, perfect score = 1.0)
    - Diagnostic Metric (ROC-AUC): Evaluated on continuous detection evidence score_added_vessel
    """
    p_clipped = np.clip(y_pred_share, 0.0, 1.0)
    rmse = float(np.sqrt(mean_squared_error(y_true_share, p_clipped)))
    score = 1.0 - rmse
    
    metrics = {
        "rmse": rmse,
        "leaderboard_score": score,
        "auc": None
    }
    
    if y_true_binary is not None and y_pred_score is not None:
        try:
            score_clipped = np.clip(y_pred_score, 0.0, 1.0)
            metrics["auc"] = float(roc_auc_score(y_true_binary, score_clipped))
        except Exception:
            metrics["auc"] = None
            
    return metrics


def save_submission(
    test_ids,
    share_preds,
    score_preds=None,
    output_path: str = "submissions/sub_latest.csv",
    clip_range=(0.0, 1.0)
):
    """
    Saves predictions adhering to Zindi Underwater Vessel Noise Challenge format:
    - Expected columns: 'ID', 'share_added_vessel', 'score_added_vessel'
    - Values bounded between [0.0, 1.0]
    - If score_preds is not provided, defaults sensibly to share_preds or sigmoid-scaled evidence
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    share_clipped = np.clip(share_preds, clip_range[0], clip_range[1])
    
    if score_preds is None:
        # If score not separately trained, a monotonic non-linear mapping from share represents presence score
        # e.g., probability of addition present increases sharply once share > 0.01
        score_clipped = np.clip(np.where(share_clipped > 0.005, np.tanh(share_clipped * 5.0), 0.0), 0.0, 1.0)
    else:
        score_clipped = np.clip(score_preds, clip_range[0], clip_range[1])
        
    sub = pd.DataFrame({
        "ID": test_ids,
        "share_added_vessel": share_clipped,
        "score_added_vessel": score_clipped
    })
    
    # Assertions for integrity
    assert len(sub) == len(test_ids), f"Submission row mismatch: expected {len(test_ids)}, got {len(sub)}"
    assert not sub["share_added_vessel"].isnull().any(), "share_added_vessel contains NaN values!"
    assert not sub["score_added_vessel"].isnull().any(), "score_added_vessel contains NaN values!"
    assert sub["share_added_vessel"].min() >= 0.0 and sub["share_added_vessel"].max() <= 1.0, "share out of [0, 1]!"
    assert sub["score_added_vessel"].min() >= 0.0 and sub["score_added_vessel"].max() <= 1.0, "score out of [0, 1]!"
    
    sub.to_csv(output_path, index=False)
    print(f"Submission saved: {output_path}")
    print(f"  Shape: {sub.shape}")
    print(f"  share_added_vessel: min={sub['share_added_vessel'].min():.5f}, mean={sub['share_added_vessel'].mean():.5f}, max={sub['share_added_vessel'].max():.5f}")
    print(f"  score_added_vessel: min={sub['score_added_vessel'].min():.5f}, mean={sub['score_added_vessel'].mean():.5f}, max={sub['score_added_vessel'].max():.5f}")
    return sub
