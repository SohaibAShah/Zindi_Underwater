"""Vectorized window features for the VTUAD-synthesized training set (and, at inference, the test set).

Input X: (N, 15, 25) dB with whole missing minutes as NaN. Features are relative (each band against
its own 15-minute floor/median), so they transfer across stations with different absolute levels.
Per-window fixed transformations only.
"""
import numpy as np
import pandas as pd

LOW, MID, HIGH = slice(0, 10), slice(10, 19), slice(19, 25)  # 31.6-251 Hz, 316-2000 Hz, 2.5-7.9 kHz


def _q(a, q, axis):
    """nanquantile along the minute axis (1) of (N, 15, 25); exact and much faster when, as here,
    missing data are whole minutes (same present count for every band of a window)."""
    assert axis == 1
    s = np.sort(np.where(np.isnan(a), np.inf, a), axis=1)
    k = np.isfinite(a).all(2).sum(1)                       # present minutes per window
    pos = q * (k - 1)
    lo = np.floor(pos).astype(int)
    hi = np.minimum(lo + 1, k - 1)
    w = (pos - lo)[:, None]
    take = lambda i: np.take_along_axis(s, i[:, None, None].repeat(a.shape[2], 2), 1)[:, 0, :]
    return take(lo) * (1 - w) + take(hi) * w


def window_features(X):
    X = X.astype(np.float64)
    E = 10 ** (X / 10)                                  # linear energy, NaN minutes stay NaN
    present = np.isfinite(X).all(2)                    # (N, 15)
    f = {}
    f["n_present"] = present.sum(1)
    f["first_missing"] = (~present[:, 0]).astype(int)
    f["last_missing"] = (~present[:, 14]).astype(int)

    tot = np.nansum(E, axis=(1, 2))
    # Excess energy above per-band floors: direct physical estimates of the added share.
    for name, q in [("min", 0.0), ("p10", 0.1), ("p25", 0.25), ("med", 0.5)]:
        floor = _q(E, q, axis=1)[:, None, :]           # (N, 1, 25)
        ex = np.clip(E - floor, 0, None)
        f[f"excess_share_{name}"] = np.nansum(ex, axis=(1, 2)) / tot
        for bn, sl in [("low", LOW), ("mid", MID), ("high", HIGH)]:
            f[f"excess_share_{name}_{bn}"] = np.nansum(ex[:, :, sl], axis=(1, 2)) / np.nansum(E[:, :, sl], axis=(1, 2))

    # Spectral shape of the excess above the 10th-percentile floor (where an added passage's
    # channel signature would show) and how concentrated in time that excess is.
    ex = np.clip(E - _q(E, 0.1, axis=1)[:, None, :], 0, None)
    ex_b = np.nansum(ex, axis=1) + 1e-30                 # (N, 25)
    ex_shape = 10 * np.log10(ex_b / ex_b.sum(1, keepdims=True))
    for b in range(25):
        f[f"exspec_b{b:02d}"] = ex_shape[:, b]
    ex_t = np.nansum(ex, axis=2)                          # (N, 15)
    ex_t = ex_t / (ex_t.sum(1, keepdims=True) + 1e-30)
    f["ex_time_max_frac"] = ex_t.max(1)
    f["ex_time_entropy"] = -(ex_t * np.log(ex_t + 1e-12)).sum(1)
    f["ex_spec_entropy"] = -((p := ex_b / ex_b.sum(1, keepdims=True)) * np.log(p + 1e-12)).sum(1)

    # Temporal envelope of total energy (dB), its shape and contrast.
    env = 10 * np.log10(np.nansum(E, axis=2) + 1e-30)
    env[~present] = np.nan
    f["env_range"] = np.nanmax(env, 1) - np.nanmin(env, 1)
    f["env_std"] = np.nanstd(env, 1)
    f["env_peak_minus_med"] = np.nanmax(env, 1) - np.nanmedian(env, 1)
    f["env_peak_pos"] = np.nanargmax(np.where(np.isfinite(env), env, -np.inf), 1)
    d1 = np.diff(env, axis=1)
    f["env_abs_diff_mean"] = np.nanmean(np.abs(d1), 1)
    srt = -np.sort(-np.where(np.isfinite(env), env, -np.inf), 1)  # descending, time-invariant
    med = np.nanmedian(env, 1)
    for k in (0, 1, 2, 4, 7):
        f[f"env_sorted{k}_rel"] = np.where(np.isfinite(srt[:, k]), srt[:, k] - med, np.nan)
    for bn, sl in [("low", LOW), ("mid", MID), ("high", HIGH)]:
        e = 10 * np.log10(np.nansum(E[:, :, sl], axis=2) + 1e-30)
        e[~present] = np.nan
        f[f"env_{bn}_range"] = np.nanmax(e, 1) - np.nanmin(e, 1)
        f[f"env_{bn}_std"] = np.nanstd(e, 1)

    # Per-band dynamics (dB): range and peak-over-median, plus the mean spectrum's shape.
    rng_b = np.nanmax(X, 1) - np.nanmin(X, 1)
    pk_b = np.nanmax(X, 1) - np.nanmedian(X, 1)
    spec = 10 * np.log10(np.nanmean(E, 1))
    spec_rel = spec - spec.mean(1, keepdims=True)
    for b in range(25):
        f[f"range_b{b:02d}"] = rng_b[:, b]
        f[f"peak_b{b:02d}"] = pk_b[:, b]
        f[f"spec_b{b:02d}"] = spec_rel[:, b]
    # Co-movement of bands with the low-band envelope (a passage lifts many bands together).
    Xc = X - np.nanmedian(X, 1, keepdims=True)
    lowenv = np.nanmean(Xc[:, :, LOW], 2, keepdims=True)
    num = np.nansum(Xc * lowenv, 1)
    den = np.sqrt(np.nansum(Xc ** 2, 1) * np.nansum(lowenv ** 2, 1) + 1e-12)
    corr = num / den
    f["band_corr_mean"] = corr.mean(1)
    f["band_corr_mid"] = corr[:, MID].mean(1)
    f["band_corr_high"] = corr[:, HIGH].mean(1)
    return pd.DataFrame(f).astype(np.float32)
