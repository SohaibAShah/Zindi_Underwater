"""Training-window synthesizer: real VTUAD vessel passages added to contiguous real SA backgrounds.

Mirrors the organisers' published recipe (starter notebook): passage components from VTUAD converted
to minute band energy, absolute gain discarded, time trajectory / relative channel / energy varied,
then added in linear energy to measured South African backgrounds. Target, as defined:

    share = sum(added energy) / sum(mixture energy) over the window's present minute-band cells

Nothing here reads Test.csv. Missing first/last minutes are applied at broad augmentation rates.

Backgrounds: 15 consecutive one-minute records (55-65 s steps, same recorder, dur >= 55, all 25
bands finite). Each window keeps its station and VTUAD hull ids for group-held-out validation.

  .venv/bin/python -I scripts/synth_vtuad.py --n 200000 --seed 0
Output: data/processed/synth/synth_s<seed>.npz  (X dB (N,15,25) with NaN minutes, y, station, hull, ...)
"""
import argparse
import io
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
BANDS = ['TOL_31.6', 'TOL_39.8', 'TOL_50.1', 'TOL_63.1', 'TOL_79.4', 'TOL_100', 'TOL_125.9', 'TOL_158.5',
         'TOL_199.5', 'TOL_251.2', 'TOL_316.2', 'TOL_398.1', 'TOL_501.2', 'TOL_631', 'TOL_794.3', 'TOL_1000',
         'TOL_1258.9', 'TOL_1584.9', 'TOL_1995.3', 'TOL_2511.9', 'TOL_3162.3', 'TOL_3981.1', 'TOL_5011.9',
         'TOL_6309.6', 'TOL_7943.3']
CENTRES = 10.0 ** (1.5 + 0.1 * np.arange(25))
LOG2F = np.log2(CENTRES / 500.0)

# Generative priors (broad on purpose; none read from the test set or leaderboard).
P_ZERO = 0.30                  # windows with nothing added
SHARE_RANGE = (0.005, 0.95)    # log-uniform share for additions
STRETCH = (0.5, 2.0)           # log-uniform time-stretch of the passage trajectory
TILT_DB_PER_OCT = 3.0          # channel: uniform spectral tilt in +-this
P_HP = 0.0                     # channel: probability of a low-frequency cut on the passage
HP_FC = (40.0, 1500.0)         # low-cut corner (Hz), log-uniform
HP_SLOPE = (6.0, 24.0)         # low-cut slope below the corner (dB/octave), uniform
BUMP_DB = 4.0                  # channel: up to two smooth spectral bumps of +-this
P_DROP_FIRST, P_DROP_LAST = 0.5, 0.15
P_BG_MIX = 0.4                 # zero-labelled background + second same-station background
BG_MIX_DB = (-15.0, 3.0)       # level of the second background relative to the first
P_BG_MOD = 0.0                 # zero-labelled smooth transient on the background (natural ship/weather stand-in)
BG_MOD_DB = 12.0               # peak gain of that transient, uniform in [0, this]
P_BUSY = 0.0                   # backgrounds drawn from 'busy' windows (natural passages = hard negatives)
BUSY_STD_DB = 3.0              # busy: temporal std of broadband level over the 15 minutes >= this


def load_backgrounds():
    """Per station: (minute array (n, 25) dB, valid 15-minute window start rows)."""
    out = {}
    with zipfile.ZipFile(ROOT / "data/raw/South_African_Real_Acoustics.zip") as z:
        for f in sorted(n for n in z.namelist() if n.endswith(".parquet")):
            t = pq.read_table(io.BytesIO(z.read(f)), columns=["recorder", "t", "dur"] + BANDS).to_pandas()
            t["t"] = pd.to_datetime(t["t"])
            t = t.sort_values(["recorder", "t"]).reset_index(drop=True)
            ok = (t["dur"] >= 55) & np.isfinite(t[BANDS]).all(axis=1)
            step = t["t"].diff().dt.total_seconds().between(55, 65) & (t["recorder"] == t["recorder"].shift())
            # Window at row s: rows s..s+14 all ok, and the 14 steps into rows s+1..s+14 all one minute.
            ok_all = ok.astype(int).rolling(15).sum().to_numpy() == 15     # indexed by the window's last row
            step_all = step.astype(int).rolling(14).sum().to_numpy() == 14
            starts = np.flatnonzero(ok_all & step_all) - 14
            A = t[BANDS].to_numpy(np.float32)
            bb = pd.Series(10 * np.log10((10 ** (A.astype(np.float64) / 10)).sum(1)))
            tstd = bb.rolling(15).std().to_numpy()[starts + 14]           # per-start temporal variability
            busy = starts[tstd >= BUSY_STD_DB]
            out[Path(f).stem] = (A, starts, busy)                          # every valid start (overlapping)
            print(f"    busy starts: {len(busy)}", flush=True)
            print(f"  {Path(f).stem}: {len(starts)} window starts", flush=True)
    return out


def load_passages():
    ix = pd.read_csv(ROOT / "data/processed/vtuad_tol/index.csv")
    ix = ix[ix["label"] != "background"].reset_index(drop=True)
    clips = [np.load(ROOT / f"data/processed/vtuad_tol/{u}.npy") for u in ix["uid"]]
    keep = [i for i, c in enumerate(clips) if len(c) >= 6 and np.isfinite(c).all()]
    return ix.iloc[keep].reset_index(drop=True), [clips[i] for i in keep]


def place_passage(blocks, rng):
    """10 s band energy of one clip -> (15, 25) minute energy inside a 15-minute window (unit-free)."""
    k = np.exp(rng.uniform(*np.log(STRETCH)))
    n_out = max(2, int(round(len(blocks) * k)))
    src = np.linspace(0, len(blocks) - 1, n_out)
    lo = np.floor(src).astype(int); w = (src - lo)[:, None]
    traj = blocks[lo] * (1 - w) + blocks[np.minimum(lo + 1, len(blocks) - 1)] * w
    if rng.random() < 0.5:
        traj = traj[::-1]  # approaching vs receding order
    slots = np.zeros((90, 25))
    start = rng.integers(-n_out + 12, 90 - 12)  # at least ~2 minutes of overlap with the window
    a, b = max(0, start), min(90, start + n_out)
    slots[a:b] = traj[a - start:b - start]
    tilt = rng.uniform(-TILT_DB_PER_OCT, TILT_DB_PER_OCT) * LOG2F
    bumps = sum(rng.uniform(-BUMP_DB, BUMP_DB) * np.exp(-0.5 * ((np.arange(25) - rng.uniform(0, 24)) / rng.uniform(1.5, 5)) ** 2)
                for _ in range(rng.integers(0, 3)))
    hp = 0.0
    if rng.random() < P_HP:
        fc = np.exp(rng.uniform(*np.log(HP_FC)))
        hp = -rng.uniform(*HP_SLOPE) * np.clip(np.log2(fc / CENTRES), 0, None)
    return slots.reshape(15, 6, 25).mean(1) * 10 ** ((tilt + bumps + hp) / 10)


def background_transient(rng):
    """(15, 25) dB gain: one or two smooth time bumps with a random smooth spectral weighting."""
    t, f = np.arange(15)[:, None], np.arange(25)[None, :]
    g = np.zeros((15, 25))
    for _ in range(rng.integers(1, 3)):
        time_bump = np.exp(-0.5 * ((t - rng.uniform(-2, 16)) / rng.uniform(0.7, 5)) ** 2)
        spec = np.exp(-0.5 * ((f - rng.uniform(0, 24)) / rng.uniform(2, 12)) ** 2)
        g += rng.uniform(0, BG_MOD_DB) * time_bump * spec
    return g


def synthesize(n, seed):
    rng = np.random.default_rng(seed)
    bgs = load_backgrounds()
    stations = [s for s in bgs if len(bgs[s][1])]
    def window(s):
        A, starts, busy = bgs[s]
        pool = busy if (len(busy) and rng.random() < P_BUSY) else starts
        s0 = pool[rng.integers(len(pool))]
        return A[s0:s0 + 15].astype(np.float64)
    ix, clips = load_passages()
    print(f"{sum(len(bgs[s][1]) for s in stations)} background window starts, {len(clips)} passages", flush=True)
    X = np.empty((n, 15, 25), np.float32)
    y = np.zeros(n, np.float32)
    st = np.empty(n, object); hull = np.full(n, "", object); clip = np.full(n, "", object); tgt = np.zeros(n)
    for i in range(n):
        s = stations[rng.integers(len(stations))]  # station-balanced
        bg = window(s)
        present = np.ones(15, bool)
        present[0] = rng.random() >= P_DROP_FIRST
        present[14] = rng.random() >= P_DROP_LAST
        e_bg = 10 ** (bg / 10)
        if rng.random() < P_BG_MIX:  # still a real-sound background: label unaffected
            e_bg = e_bg + 10 ** (window(s) / 10) * 10 ** (rng.uniform(*BG_MIX_DB) / 10)
        if rng.random() < P_BG_MOD:  # part of the background, so the label is unaffected
            e_bg = e_bg * 10 ** (background_transient(rng) / 10)
        mix = e_bg.copy()
        if rng.random() >= P_ZERO:
            j = rng.integers(len(clips))
            v = place_passage(clips[j], rng)
            if v[present].sum() > 0:
                share = np.exp(rng.uniform(*np.log(SHARE_RANGE)))
                v *= share / (1 - share) * e_bg[present].sum() / v[present].sum()
                mix = e_bg + v
                y[i] = v[present].sum() / mix[present].sum()
                tgt[i] = share
                hull[i], clip[i] = str(ix.at[j, "hull_id"]), ix.at[j, "uid"]
        out = 10 * np.log10(mix)
        out[~present] = np.nan
        X[i] = out
        st[i] = s
    return dict(X=X, y=y, station=st.astype(str), hull=hull.astype(str), clip=clip.astype(str), share_drawn=tgt)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--p_bg_mod", type=float, default=P_BG_MOD)
    ap.add_argument("--p_busy", type=float, default=P_BUSY)
    ap.add_argument("--tilt", type=float, default=TILT_DB_PER_OCT)
    ap.add_argument("--p_hp", type=float, default=P_HP)
    ap.add_argument("--stretch_max", type=float, default=STRETCH[1])
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    P_BG_MOD = a.p_bg_mod
    P_BUSY = a.p_busy
    TILT_DB_PER_OCT = a.tilt
    P_HP = a.p_hp
    STRETCH = (STRETCH[0], a.stretch_max)
    d = synthesize(a.n, a.seed)
    out = ROOT / f"data/processed/synth/synth{a.tag}_s{a.seed}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **d)
    y = d["y"]
    print(f"saved {out}: n={len(y)} zeros={np.mean(y == 0):.3f} mean={y.mean():.4f} "
          f"pos-median={np.median(y[y > 0]):.4f}", flush=True)
