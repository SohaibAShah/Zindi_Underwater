"""
Feature Engineering for Underwater Vessel Noise Detection & Energy Fraction Estimation.

Domain Physics:
1. Hydrophone Third-Octave Level (TOL) bands represent acoustic sound pressure levels in dB re 1 uPa^2.
2. Acoustic energies add up linearly, not in dB: P_linear = 10^((TOL - 60) / 10).
3. Moving vessels produce a characteristic Closest Point of Approach (CPA) energy profile:
   a unimodal rise and fall in acoustic energy over time.
4. Vessel radiated noise (propeller cavitation, diesel combustion, hull machinery) is concentrated
   in low-to-mid frequency bands (20 Hz - 1 kHz), distinct from high-frequency wind/wave ambient noise.
5. Baseline ambient floor subtraction enables physical proxy estimation of the added vessel energy share.
6. Robust handling of missing frequency bands (NaNs) caused by differences in hydrophone recorder coverage.
"""

import numpy as np
import pandas as pd
from scipy.stats import skew, kurtosis


def extract_acoustic_matrix(row_values, n_time: int = 15, n_freq: int = 25):
    """
    Reshapes a 375-element 1D feature array into a 2D spectrogram matrix (n_time, n_freq).
    Rows correspond to consecutive 1-minute time slices (0..14).
    Columns correspond to 25 Third-Octave frequency bands (0..24).
    """
    arr = np.asarray(row_values, dtype=np.float32)
    if len(arr) == n_time * n_freq:
        return arr.reshape(n_time, n_freq)
    else:
        return None


def extract_acoustic_features_from_window(db_matrix: np.ndarray) -> dict:
    """
    Computes domain-specific acoustic features from a (15, 25) dB spectrogram window.
    db_matrix shape: (15 minutes, 25 frequency bands). Handles NaNs gracefully.
    """
    feats = {}
    eps = 1e-9
    
    # Missingness diagnostics
    nan_mask = np.isnan(db_matrix)
    feats["nan_cell_count"] = int(np.sum(nan_mask))
    feats["has_missing_low_bands"] = int(np.any(nan_mask[:, :8]))
    feats["has_missing_high_bands"] = int(np.any(nan_mask[:, 16:]))
    
    # Impute missing cells along time axis using band median, then overall median, then safe floor (50 dB)
    db_clean = db_matrix.copy()
    if feats["nan_cell_count"] > 0:
        band_medians = np.nanmedian(db_clean, axis=0)
        overall_med = np.nanmedian(db_clean) if not np.all(nan_mask) else 60.0
        band_medians = np.where(np.isnan(band_medians), overall_med, band_medians)
        for col_idx in range(db_clean.shape[1]):
            nan_rows = nan_mask[:, col_idx]
            db_clean[nan_rows, col_idx] = band_medians[col_idx]
            
    # Scaled linear acoustic energy matrix (offset by 60 dB to prevent numerical overflow in float operations)
    lin_matrix = np.power(10.0, (np.clip(db_clean, 20.0, 160.0) - 60.0) / 10.0)
    
    # --- 1. Total Broadband Energy Profile over Time (15-min trajectory) ---
    broadband_lin_t = np.sum(lin_matrix, axis=1)  # shape (15,)
    broadband_db_t = 10.0 * np.log10(np.maximum(broadband_lin_t, eps)) + 60.0
    
    # Broadband summary statistics
    feats["bb_mean_lin"] = float(np.mean(broadband_lin_t))
    feats["bb_std_lin"] = float(np.std(broadband_lin_t))
    feats["bb_cv_lin"] = float(feats["bb_std_lin"] / (feats["bb_mean_lin"] + eps))
    feats["bb_min_lin"] = float(np.min(broadband_lin_t))
    feats["bb_max_lin"] = float(np.max(broadband_lin_t))
    feats["bb_median_lin"] = float(np.median(broadband_lin_t))
    
    feats["bb_mean_db"] = float(np.mean(broadband_db_t))
    feats["bb_std_db"] = float(np.std(broadband_db_t))
    feats["bb_dynamic_range_db"] = float(np.max(broadband_db_t) - np.min(broadband_db_t))
    
    # --- 2. CPA (Closest Point of Approach) & Vessel Passage Dynamics ---
    peak_minute = int(np.argmax(broadband_lin_t))
    feats["cpa_peak_minute"] = peak_minute
    feats["cpa_peak_rel_pos"] = float(peak_minute / 14.0)
    feats["cpa_peak_to_min_ratio"] = float(feats["bb_max_lin"] / (feats["bb_min_lin"] + eps))
    feats["cpa_peak_to_median_ratio"] = float(feats["bb_max_lin"] / (feats["bb_median_lin"] + eps))
    
    # Unimodality & Temporal Curvature (center vs edge ratio)
    edge_mean_lin = float((broadband_lin_t[0] + broadband_lin_t[-1]) / 2.0)
    center_mean_lin = float(np.mean(broadband_lin_t[5:10]))
    feats["cpa_center_to_edge_ratio"] = float(center_mean_lin / (edge_mean_lin + eps))
    
    # Temporal envelope autocorrelation and normalized shape
    max_lin_val = np.max(broadband_lin_t)
    if max_lin_val > eps:
        env_norm = broadband_lin_t / max_lin_val
        feats["temporal_skew"] = float(skew(env_norm))
        feats["temporal_kurtosis"] = float(kurtosis(env_norm))
        if feats["bb_std_lin"] > eps:
            norm_zero = (broadband_lin_t - feats["bb_mean_lin"]) / feats["bb_std_lin"]
            feats["temporal_autocorr_lag1"] = float(np.corrcoef(norm_zero[:-1], norm_zero[1:])[0, 1])
        else:
            feats["temporal_autocorr_lag1"] = 0.0
    else:
        feats["temporal_autocorr_lag1"] = 0.0
        feats["temporal_skew"] = 0.0
        feats["temporal_kurtosis"] = 0.0
        
    # --- 3. Ambient Floor Subtraction & Excess Energy Physical Share Estimation ---
    ambient_floor_per_band = np.percentile(lin_matrix, 10, axis=0)  # shape (25,)
    ambient_total_energy = np.sum(ambient_floor_per_band) * 15.0
    total_window_energy = np.sum(lin_matrix)
    
    # Excess energy above ambient floor
    excess_matrix = np.maximum(0.0, lin_matrix - ambient_floor_per_band[np.newaxis, :])
    total_excess_energy = np.sum(excess_matrix)
    
    # Physical proxy for share_added_vessel
    physical_share_est = total_excess_energy / (total_window_energy + eps)
    feats["phys_excess_energy_share"] = float(np.clip(physical_share_est, 0.0, 1.0))
    feats["phys_ambient_floor_lin"] = float(ambient_total_energy)
    feats["phys_excess_energy_lin"] = float(total_excess_energy)
    
    # --- 4. Frequency Subband Energy Distribution ---
    low_band_lin = np.sum(lin_matrix[:, :8], axis=1)
    mid_band_lin = np.sum(lin_matrix[:, 8:16], axis=1)
    high_band_lin = np.sum(lin_matrix[:, 16:], axis=1)
    
    total_low = np.sum(low_band_lin)
    total_mid = np.sum(mid_band_lin)
    total_high = np.sum(high_band_lin)
    total_all = total_window_energy + eps
    
    feats["subband_low_share"] = float(total_low / total_all)
    feats["subband_mid_share"] = float(total_mid / total_all)
    feats["subband_high_share"] = float(total_high / total_all)
    feats["subband_low_to_high_ratio"] = float(total_low / (total_high + eps))
    feats["subband_low_to_mid_ratio"] = float(total_low / (total_mid + eps))
    
    low_excess = np.sum(excess_matrix[:, :8])
    feats["phys_low_excess_share"] = float(low_excess / (total_low + eps))
    
    # --- 5. Spectral Centroid, Slope, and Roll-Off ---
    mean_spectrum_lin = np.mean(lin_matrix, axis=0)  # shape (25,)
    mean_spectrum_db = 10.0 * np.log10(np.maximum(mean_spectrum_lin, eps)) + 60.0
    
    band_indices = np.arange(25, dtype=np.float32)
    spec_sum = np.sum(mean_spectrum_lin) + eps
    feats["spectral_centroid"] = float(np.sum(band_indices * mean_spectrum_lin) / spec_sum)
    
    cum_spec = np.cumsum(mean_spectrum_lin) / spec_sum
    roll_off_idx = np.searchsorted(cum_spec, 0.85)
    feats["spectral_rolloff_85"] = float(roll_off_idx)
    
    cov_fb = np.cov(band_indices, mean_spectrum_db)
    feats["spectral_slope_db"] = float(cov_fb[0, 1] / (np.var(band_indices) + eps))
    
    # --- 6. Per-Band Temporal Volatility ---
    band_stds = np.std(lin_matrix, axis=0)
    feats["mean_band_std_lin"] = float(np.mean(band_stds))
    feats["max_band_std_lin"] = float(np.max(band_stds))
    feats["low_bands_mean_std"] = float(np.mean(band_stds[:8]))
    feats["high_bands_mean_std"] = float(np.mean(band_stds[16:]))
    
    # --- 7. Key Band Level Benchmarks (dB) ---
    feats["band0_mean_db"] = float(mean_spectrum_db[0])
    feats["band4_mean_db"] = float(mean_spectrum_db[4])
    feats["band8_mean_db"] = float(mean_spectrum_db[8])
    feats["band16_mean_db"] = float(mean_spectrum_db[16])
    feats["band24_mean_db"] = float(mean_spectrum_db[24])
    
    return feats


def prepare_datasets(df: pd.DataFrame, is_test: bool = False):
    """
    Transforms raw dataframe containing 375 acoustic columns into domain-engineered features.
    Retains original acoustic columns and adds physical acoustic features without dataframe fragmentation.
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
    
    # Build complete dataframe in a single clean concat operation
    dfs_to_concat = []
    if id_col in df.columns:
        dfs_to_concat.append(df[[id_col]])
    dfs_to_concat.append(df[acoustic_cols])
    dfs_to_concat.append(feats_df)
    for t_col in target_cols:
        if t_col in df.columns:
            dfs_to_concat.append(df[[t_col]])
            
    combined = pd.concat(dfs_to_concat, axis=1)
    return combined
