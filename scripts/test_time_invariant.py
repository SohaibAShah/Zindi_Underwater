import numpy as np
import pandas as pd
from scipy.stats import skew, kurtosis

def extract_time_invariant_features(db_matrix: np.ndarray) -> dict:
    """
    Computes time-invariant acoustic physics features from a (15, 25) dB spectrogram window.
    Completely independent of when in the 15-minute window a vessel passage occurs.
    """
    feats = {}
    eps = 1e-9
    
    # Missingness diagnostics
    nan_mask = np.isnan(db_matrix)
    feats["nan_cell_count"] = int(np.sum(nan_mask))
    
    # Impute missing cells along time axis using band median, then overall median, then safe floor (50 dB)
    db_clean = db_matrix.copy()
    if feats["nan_cell_count"] > 0:
        band_medians = np.nanmedian(db_clean, axis=0)
        overall_med = np.nanmedian(db_clean) if not np.all(nan_mask) else 60.0
        band_medians = np.where(np.isnan(band_medians), overall_med, band_medians)
        for col_idx in range(db_clean.shape[1]):
            nan_rows = nan_mask[:, col_idx]
            db_clean[nan_rows, col_idx] = band_medians[col_idx]
            
    # Scaled linear acoustic energy matrix (offset by 60 dB to prevent numerical overflow)
    lin_matrix = np.power(10.0, (np.clip(db_clean, 20.0, 160.0) - 60.0) / 10.0)
    
    # 1. Total Broadband Energy Profile over Time (15-min trajectory)
    broadband_lin_t = np.sum(lin_matrix, axis=1)  # shape (15,)
    broadband_db_t = 10.0 * np.log10(np.maximum(broadband_lin_t, eps)) + 60.0
    
    # Broadband summary statistics (Time-invariant)
    feats["bb_mean_lin"] = float(np.mean(broadband_lin_t))
    feats["bb_std_lin"] = float(np.std(broadband_lin_t))
    feats["bb_cv_lin"] = float(feats["bb_std_lin"] / (feats["bb_mean_lin"] + eps))
    feats["bb_min_lin"] = float(np.min(broadband_lin_t))
    feats["bb_max_lin"] = float(np.max(broadband_lin_t))
    feats["bb_median_lin"] = float(np.median(broadband_lin_t))
    
    feats["bb_mean_db"] = float(np.mean(broadband_db_t))
    feats["bb_std_db"] = float(np.std(broadband_db_t))
    feats["bb_dynamic_range_db"] = float(np.max(broadband_db_t) - np.min(broadband_db_t))
    
    # 2. Time-Invariant Passage & Peak Prominence
    feats["peak_to_min_ratio"] = float(feats["bb_max_lin"] / (feats["bb_min_lin"] + eps))
    feats["peak_to_median_ratio"] = float(feats["bb_max_lin"] / (feats["bb_median_lin"] + eps))
    feats["peak_to_mean_ratio"] = float(feats["bb_max_lin"] / (feats["bb_mean_lin"] + eps))
    
    # Peak prominence above baseline
    p10_lin = np.percentile(broadband_lin_t, 10)
    p90_lin = np.percentile(broadband_lin_t, 90)
    feats["p90_to_p10_ratio"] = float((p90_lin + eps) / (p10_lin + eps))
    
    # Energy concentration in top minutes (independent of position)
    sorted_lin = np.sort(broadband_lin_t)[::-1]
    total_lin = np.sum(broadband_lin_t) + eps
    feats["top1_energy_share"] = float(sorted_lin[0] / total_lin)
    feats["top3_energy_share"] = float(np.sum(sorted_lin[:3]) / total_lin)
    feats["top5_energy_share"] = float(np.sum(sorted_lin[:5]) / total_lin)
    
    # Max rolling 3-minute energy / total energy (anywhere in window)
    rolling_3 = np.convolve(broadband_lin_t, np.ones(3), mode='valid')
    feats["max_rolling_3min_share"] = float(np.max(rolling_3) / total_lin)
    
    # Distribution shape
    feats["temporal_skew"] = float(skew(broadband_lin_t))
    feats["temporal_kurtosis"] = float(kurtosis(broadband_lin_t))
    
    # 3. Ambient Floor Subtraction & Excess Energy Physical Share
    ambient_floor_per_band = np.percentile(lin_matrix, 10, axis=0)  # shape (25,)
    total_window_energy = np.sum(lin_matrix)
    excess_matrix = np.maximum(0.0, lin_matrix - ambient_floor_per_band[np.newaxis, :])
    total_excess_energy = np.sum(excess_matrix)
    
    feats["phys_excess_energy_share"] = float(np.clip(total_excess_energy / (total_window_energy + eps), 0.0, 1.0))
    feats["phys_excess_energy_lin"] = float(total_excess_energy)
    feats["phys_ambient_floor_lin"] = float(np.sum(ambient_floor_per_band) * 15.0)
    
    # Excess energy in low bands (31.6 Hz - 250 Hz)
    low_excess = np.sum(excess_matrix[:, :8])
    total_low = np.sum(lin_matrix[:, :8]) + eps
    feats["phys_low_excess_share"] = float(low_excess / total_low)
    
    # 4. Frequency Subband Distribution (Integrated over time)
    low_lin = np.sum(lin_matrix[:, :8])
    mid_lin = np.sum(lin_matrix[:, 8:16])
    high_lin = np.sum(lin_matrix[:, 16:])
    total_all = total_window_energy + eps
    
    feats["subband_low_share"] = float(low_lin / total_all)
    feats["subband_mid_share"] = float(mid_lin / total_all)
    feats["subband_high_share"] = float(high_lin / total_all)
    feats["subband_low_to_high_ratio"] = float(low_lin / (high_lin + eps))
    feats["subband_low_to_mid_ratio"] = float(low_lin / (mid_lin + eps))
    feats["subband_mid_to_high_ratio"] = float(mid_lin / (high_lin + eps))
    
    # 5. Spectral Centroid, Slope, and Roll-Off
    mean_spectrum_lin = np.mean(lin_matrix, axis=0)
    mean_spectrum_db = 10.0 * np.log10(np.maximum(mean_spectrum_lin, eps)) + 60.0
    band_indices = np.arange(25, dtype=np.float32)
    spec_sum = np.sum(mean_spectrum_lin) + eps
    
    feats["spectral_centroid"] = float(np.sum(band_indices * mean_spectrum_lin) / spec_sum)
    cum_spec = np.cumsum(mean_spectrum_lin) / spec_sum
    feats["spectral_rolloff_85"] = float(np.searchsorted(cum_spec, 0.85))
    feats["spectral_rolloff_50"] = float(np.searchsorted(cum_spec, 0.50))
    
    cov_fb = np.cov(band_indices, mean_spectrum_db)
    feats["spectral_slope_db"] = float(cov_fb[0, 1] / (np.var(band_indices) + eps))
    
    # 6. Per-Band Dynamic Range across Time (25 bands)
    band_max_lin = np.max(lin_matrix, axis=0)
    band_min_lin = np.min(lin_matrix, axis=0)
    band_dyn_range_ratio = (band_max_lin + eps) / (band_min_lin + eps)
    feats["mean_band_dyn_range"] = float(np.mean(band_dyn_range_ratio))
    feats["max_band_dyn_range"] = float(np.max(band_dyn_range_ratio))
    feats["low_bands_mean_dyn_range"] = float(np.mean(band_dyn_range_ratio[:8]))
    feats["mid_bands_mean_dyn_range"] = float(np.mean(band_dyn_range_ratio[8:16]))
    feats["high_bands_mean_dyn_range"] = float(np.mean(band_dyn_range_ratio[16:]))
    
    # Per-band temporal variance
    band_stds = np.std(lin_matrix, axis=0)
    feats["mean_band_std_lin"] = float(np.mean(band_stds))
    feats["max_band_std_lin"] = float(np.max(band_stds))
    feats["low_bands_mean_std"] = float(np.mean(band_stds[:8]))
    feats["mid_bands_mean_std"] = float(np.mean(band_stds[8:16]))
    feats["high_bands_mean_std"] = float(np.mean(band_stds[16:]))
    
    # 7. Summary Spectrum across 25 Bands (Time-collapsed)
    for b in range(25):
        feats[f"spec_band_{b:02d}_mean_db"] = float(mean_spectrum_db[b])
        feats[f"spec_band_{b:02d}_dyn_db"] = float(10.0 * np.log10(np.maximum(band_dyn_range_ratio[b], 1.0)))
        
    return feats

print("Time-invariant acoustic feature extractor defined successfully!")
