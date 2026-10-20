"""
Feature Engineering for Underwater Vessel Noise Detection & Energy Fraction Estimation.

Domain Physics & Acoustical Invariance:
1. Hydrophone Third-Octave Level (TOL) bands represent acoustic sound pressure levels in dB re 1 uPa^2.
2. Acoustic energies add up linearly, not in dB: P_linear = 10^((TOL - 60) / 10).
3. Moving vessels produce elevated low-to-mid frequency radiated noise (20 Hz - 2 kHz).
4. Time-Invariant Passage Dynamics: Features are constructed to be completely invariant to the minute
   at which a vessel passes (whether at minute 1, 7, 14, or cruising continuously).
5. Physical ambient floor subtraction provides an unsupervised proxy for the true added vessel share.
6. Missing minute and band dropout handling via band medians and nan-safe aggregations.
7. Strict numerical stability: All kurtosis/skewness calculations are performed on normalized envelopes
   and all outputs are guaranteed finite without overflow.
"""

import numpy as np
import pandas as pd
from scipy.stats import skew, kurtosis


def extract_acoustic_matrix(row_values, n_time: int = 15, n_freq: int = 25):
    """Reshapes a 375-element 1D feature array into a 2D spectrogram matrix (n_time, n_freq)."""
    arr = np.asarray(row_values, dtype=np.float32)
    if len(arr) == n_time * n_freq:
        return arr.reshape(n_time, n_freq)
    return None


def extract_acoustic_features_from_window(db_matrix: np.ndarray) -> dict:
    """
    Computes domain-specific acoustic physics features from a (15, 25) dB spectrogram window.
    Strictly time-invariant, numerically robust, and guaranteed finite.
    """
    feats = {}
    eps = 1e-9
    
    # 0. Missingness diagnostics & imputation
    nan_mask = np.isnan(db_matrix)
    feats["nan_cell_count"] = int(np.sum(nan_mask))
    feats["has_missing_minute"] = int(np.any(np.all(nan_mask, axis=1)))
    
    db_clean = db_matrix.copy()
    if feats["nan_cell_count"] > 0:
        band_medians = np.nanmedian(db_clean, axis=0)
        overall_med = np.nanmedian(db_clean) if not np.all(nan_mask) else 60.0
        band_medians = np.where(np.isnan(band_medians), overall_med, band_medians)
        for col_idx in range(db_clean.shape[1]):
            nan_rows = nan_mask[:, col_idx]
            db_clean[nan_rows, col_idx] = band_medians[col_idx]
            
    # Scaled linear acoustic energy matrix (offset by 60 dB to prevent float overflow)
    lin_matrix = np.power(10.0, (np.clip(db_clean, 20.0, 160.0) - 60.0) / 10.0)
    
    # 1. Total Broadband Energy Profile over Time (15-min trajectory)
    broadband_lin_t = np.sum(lin_matrix, axis=1)  # shape (15,)
    broadband_db_t = 10.0 * np.log10(np.maximum(broadband_lin_t, eps)) + 60.0
    
    feats["bb_mean_lin"] = float(np.mean(broadband_lin_t))
    feats["bb_std_lin"] = float(np.std(broadband_lin_t))
    feats["bb_cv_lin"] = float(np.clip(feats["bb_std_lin"] / (feats["bb_mean_lin"] + eps), 0.0, 100.0))
    feats["bb_min_lin"] = float(np.min(broadband_lin_t))
    feats["bb_max_lin"] = float(np.max(broadband_lin_t))
    feats["bb_median_lin"] = float(np.median(broadband_lin_t))
    
    feats["bb_mean_db"] = float(np.mean(broadband_db_t))
    feats["bb_std_db"] = float(np.std(broadband_db_t))
    feats["bb_dynamic_range_db"] = float(np.clip(np.max(broadband_db_t) - np.min(broadband_db_t), 0.0, 140.0))
    
    # 2. Time-Invariant Passage & Peak Prominence (independent of which minute it peaks)
    feats["peak_to_min_ratio"] = float(np.clip(feats["bb_max_lin"] / (feats["bb_min_lin"] + eps), 0.0, 1e5))
    feats["peak_to_median_ratio"] = float(np.clip(feats["bb_max_lin"] / (feats["bb_median_lin"] + eps), 0.0, 1e5))
    feats["peak_to_mean_ratio"] = float(np.clip(feats["bb_max_lin"] / (feats["bb_mean_lin"] + eps), 0.0, 100.0))
    
    p10_lin = np.percentile(broadband_lin_t, 10)
    p90_lin = np.percentile(broadband_lin_t, 90)
    feats["p90_to_p10_ratio"] = float(np.clip((p90_lin + eps) / (p10_lin + eps), 0.0, 1e5))
    
    # Energy concentration in top minutes (order-independent)
    sorted_lin = np.sort(broadband_lin_t)[::-1]
    total_lin = np.sum(broadband_lin_t) + eps
    feats["top1_energy_share"] = float(np.clip(sorted_lin[0] / total_lin, 0.0, 1.0))
    feats["top3_energy_share"] = float(np.clip(np.sum(sorted_lin[:3]) / total_lin, 0.0, 1.0))
    feats["top5_energy_share"] = float(np.clip(np.sum(sorted_lin[:5]) / total_lin, 0.0, 1.0))
    
    # Max rolling 3-minute energy / total energy (anywhere in window)
    rolling_3 = np.convolve(broadband_lin_t, np.ones(3), mode='valid')
    feats["max_rolling_3min_share"] = float(np.clip(np.max(rolling_3) / total_lin, 0.0, 1.0))
    
    # Normalized temporal shape (prevents overflow in skew / kurtosis)
    bb_max = np.max(broadband_lin_t)
    if bb_max > eps:
        env_norm = broadband_lin_t / bb_max
        feats["temporal_skew"] = float(np.clip(skew(env_norm), -10.0, 10.0))
        feats["temporal_kurtosis"] = float(np.clip(kurtosis(env_norm), -10.0, 20.0))
    else:
        feats["temporal_skew"] = 0.0
        feats["temporal_kurtosis"] = 0.0
    
    # 3. Ambient Floor Subtraction & Excess Energy Physical Share
    ambient_floor_per_band = np.percentile(lin_matrix, 10, axis=0)  # shape (25,)
    total_window_energy = np.sum(lin_matrix)
    excess_matrix = np.maximum(0.0, lin_matrix - ambient_floor_per_band[np.newaxis, :])
    total_excess_energy = np.sum(excess_matrix)
    
    physical_share = total_excess_energy / (total_window_energy + eps)
    feats["phys_excess_energy_share"] = float(np.clip(physical_share, 0.0, 1.0))
    feats["phys_excess_energy_lin"] = float(total_excess_energy)
    feats["phys_ambient_floor_lin"] = float(np.sum(ambient_floor_per_band) * 15.0)
    
    # Excess energy in low bands (31.6 Hz - 250 Hz)
    low_excess = np.sum(excess_matrix[:, :8])
    total_low = np.sum(lin_matrix[:, :8]) + eps
    feats["phys_low_excess_share"] = float(np.clip(low_excess / total_low, 0.0, 1.0))
    
    # 4. Frequency Subband Distribution (Integrated over time)
    low_lin = np.sum(lin_matrix[:, :8])
    mid_lin = np.sum(lin_matrix[:, 8:16])
    high_lin = np.sum(lin_matrix[:, 16:])
    total_all = total_window_energy + eps
    
    feats["subband_low_share"] = float(np.clip(low_lin / total_all, 0.0, 1.0))
    feats["subband_mid_share"] = float(np.clip(mid_lin / total_all, 0.0, 1.0))
    feats["subband_high_share"] = float(np.clip(high_lin / total_all, 0.0, 1.0))
    feats["subband_low_to_high_ratio"] = float(np.clip(low_lin / (high_lin + eps), 0.0, 1e4))
    feats["subband_low_to_mid_ratio"] = float(np.clip(low_lin / (mid_lin + eps), 0.0, 1e4))
    feats["subband_mid_to_high_ratio"] = float(np.clip(mid_lin / (high_lin + eps), 0.0, 1e4))
    
    # 5. Spectral Centroid, Slope, and Roll-Off
    mean_spectrum_lin = np.mean(lin_matrix, axis=0)
    mean_spectrum_db = 10.0 * np.log10(np.maximum(mean_spectrum_lin, eps)) + 60.0
    band_indices = np.arange(25, dtype=np.float32)
    spec_sum = np.sum(mean_spectrum_lin) + eps
    
    feats["spectral_centroid"] = float(np.clip(np.sum(band_indices * mean_spectrum_lin) / spec_sum, 0.0, 24.0))
    cum_spec = np.cumsum(mean_spectrum_lin) / spec_sum
    feats["spectral_rolloff_85"] = float(np.searchsorted(cum_spec, 0.85))
    feats["spectral_rolloff_50"] = float(np.searchsorted(cum_spec, 0.50))
    
    cov_fb = np.cov(band_indices, mean_spectrum_db)
    feats["spectral_slope_db"] = float(np.clip(cov_fb[0, 1] / (np.var(band_indices) + eps), -20.0, 20.0))
    
    # 6. Per-Band Dynamic Range across Time (25 bands)
    band_max_lin = np.max(lin_matrix, axis=0)
    band_min_lin = np.min(lin_matrix, axis=0)
    band_dyn_range_ratio = np.clip((band_max_lin + eps) / (band_min_lin + eps), 1.0, 1e5)
    feats["mean_band_dyn_range"] = float(np.mean(band_dyn_range_ratio))
    feats["max_band_dyn_range"] = float(np.max(band_dyn_range_ratio))
    feats["low_bands_mean_dyn_range"] = float(np.mean(band_dyn_range_ratio[:8]))
    feats["mid_bands_mean_dyn_range"] = float(np.mean(band_dyn_range_ratio[8:16]))
    feats["high_bands_mean_dyn_range"] = float(np.mean(band_dyn_range_ratio[16:]))
    
    band_stds = np.std(lin_matrix, axis=0)
    feats["mean_band_std_lin"] = float(np.mean(band_stds))
    feats["max_band_std_lin"] = float(np.max(band_stds))
    feats["low_bands_mean_std"] = float(np.mean(band_stds[:8]))
    feats["mid_bands_mean_std"] = float(np.mean(band_stds[8:16]))
    feats["high_bands_mean_std"] = float(np.mean(band_stds[16:]))
    
    # 7. Time-Collapsed Spectral Band Summary (25 mean dB + 25 dynamic range dB)
    for b in range(25):
        feats[f"spec_band_{b:02d}_mean_db"] = float(np.clip(mean_spectrum_db[b], 0.0, 180.0))
        feats[f"spec_band_{b:02d}_dyn_db"] = float(np.clip(10.0 * np.log10(np.maximum(band_dyn_range_ratio[b], 1.0)), 0.0, 120.0))
        
    return feats


def prepare_datasets(df: pd.DataFrame, is_test: bool = False):
    """
    Transforms raw dataframe into domain-engineered features.
    Computes time-invariant physical acoustic features and concatenates cleanly.
    Guarantees zero infinities or overflow values.
    """
    id_col = "ID"
    target_cols = ["share_added_vessel", "score_added_vessel"]
    
    acoustic_cols = [c for c in df.columns if c != id_col and c not in target_cols]
    has_375 = (len(acoustic_cols) == 375)
    
    new_features_list = []
    for idx in range(len(df)):
        row_vals = df[acoustic_cols].iloc[idx].values
        if has_375:
            mat = row_vals.reshape(15, 25).astype(np.float32)
            feats = extract_acoustic_features_from_window(mat)
        else:
            feats = {
                "bb_mean": float(np.nanmean(row_vals)),
                "bb_std": float(np.nanstd(row_vals)),
                "bb_min": float(np.nanmin(row_vals)),
                "bb_max": float(np.nanmax(row_vals))
            }
        new_features_list.append(feats)
        
    feats_df = pd.DataFrame(new_features_list, index=df.index)
    # Robust finite guarantee
    feats_df = feats_df.replace([np.inf, -np.inf], np.nan).fillna(0.0)
    
    dfs_to_concat = []
    if id_col in df.columns:
        dfs_to_concat.append(df[[id_col]])
    dfs_to_concat.append(feats_df)
    # Include raw acoustic features
    dfs_to_concat.append(df[acoustic_cols])
    for t_col in target_cols:
        if t_col in df.columns:
            dfs_to_concat.append(df[[t_col]])
            
    combined = pd.concat(dfs_to_concat, axis=1)
    return combined
