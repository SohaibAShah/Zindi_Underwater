"""VTUAD WAV clips -> 10-second third-octave band energy (the challenge's 25-band grid).

Same estimator as the starter notebook's minute_band_power (2 s Hann segments, mean removed,
one-sided PSD, integrated per band), averaged over 5 segments per 10 s block instead of 30 per
minute, so the synthesizer can shift/stretch passages before aggregating to minutes.
Linear units (digital full scale, uncalibrated); absolute gain is irrelevant downstream.

Output: data/processed/vtuad_tol/<clip_uid>.npy (n_blocks, 25) float64 and index.csv.

  .venv/bin/python -I scripts/vtuad_to_tol.py
"""
import io
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import wavfile
from scipy.signal import periodogram

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data/external/vtuad"
OUT = ROOT / "data/processed/vtuad_tol"
CENTRES = 10.0 ** (1.5 + 0.1 * np.arange(25))
SEG_S, BLOCK_SEGS = 2, 5


def band_blocks(x, fs):
    """1-D samples -> (n_blocks, 25) mean-square band power per 10 s block."""
    seg = int(SEG_S * fs)
    n_blocks = x.size // (seg * BLOCK_SEGS)
    out = np.full((n_blocks, 25), np.nan)
    freq = None
    for b0 in range(0, n_blocks, 30):  # 5 min of audio at a time keeps memory bounded
        b1 = min(n_blocks, b0 + 30)
        segs = x[b0 * seg * BLOCK_SEGS:b1 * seg * BLOCK_SEGS].reshape(-1, seg)
        freq, psd = periodogram(segs, fs=fs, window="hann", detrend="constant",
                                return_onesided=True, scaling="density", axis=1)
        df = freq[1] - freq[0]
        power = np.full((len(segs), 25), np.nan)
        for k, c in enumerate(CENTRES):
            lo, hi = c / 10 ** 0.05, c * 10 ** 0.05
            bins = (freq >= lo) & (freq < hi)
            if hi <= fs / 2 and bins.any():
                power[:, k] = psd[:, bins].sum(axis=1) * df
        out[b0:b1] = power.reshape(-1, BLOCK_SEGS, 25).mean(axis=1)
    return out


def to_float(x):
    if x.dtype.kind == "i":
        return x.astype(np.float64) / np.iinfo(x.dtype).max
    if x.dtype.kind == "u":
        return (x.astype(np.float64) - 128) / 128
    return x.astype(np.float64)


STRICT = "strict_interval_wav/inclusion_4000_exclusion_6000/"


def main():
    """Convert every clip in the strict-interval archives; labels and hull ids from registry_anonymized.csv."""
    OUT.mkdir(parents=True, exist_ok=True)
    reg = pd.read_csv(SRC / "registry_anonymized.csv")
    reg["member"] = STRICT + reg["path"].str.removeprefix("./")
    reg = reg.set_index("member")
    idx_path = OUT / "index.csv"
    rows = pd.read_csv(idx_path).to_dict("records") if idx_path.exists() else []
    seen = {r["member"] for r in rows}
    vessel_zip = SRC / "vtuad_strict_wav_vessel.zip"
    if not vessel_zip.exists():  # byte-split upload: concatenate the parts in order
        with open(vessel_zip, "wb") as out:
            for k in (1, 2, 3):
                out.write((SRC / f"vtuad_strict_wav_vessel.zip.part{k:02d}").read_bytes())
    for zp in (SRC / "vtuad_strict_wav_background.zip", vessel_zip):
        with zipfile.ZipFile(zp) as z:
            for name in [n for n in z.namelist() if n.lower().endswith(".wav") and n not in seen]:
                fs, x = wavfile.read(io.BytesIO(z.read(name)))
                if x.ndim > 1:
                    x = x[:, 0]
                blocks = band_blocks(to_float(x), fs)
                r = reg.loc[name]
                np.save(OUT / f"{r.clip_uid}.npy", blocks)
                rows.append(dict(member=name, uid=r.clip_uid, label=r.label, hull_id=r.hull_id, fs=fs,
                                 seconds=x.size / fs, n_blocks=len(blocks)))
                if len(rows) % 50 == 0:
                    pd.DataFrame(rows).to_csv(idx_path, index=False)
                    print(f"{len(rows)} clips", flush=True)
    pd.DataFrame(rows).to_csv(idx_path, index=False)
    print(f"done: {len(rows)} clips", flush=True)


if __name__ == "__main__":
    main()
