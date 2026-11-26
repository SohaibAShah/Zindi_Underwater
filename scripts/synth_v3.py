"""Compliant training-window generator v3: VTUAD passages (counted) + uncounted real-world sound sources.

Compliance (organiser rulings, forum threads 35368 / 36407): every prior below is fixed a priori from the
organisers' published description or from declared external data. Nothing here reads Test.csv or leaderboard
feedback.

Organiser description (starter notebook / data page) -> design:
  * "passage components from VTUAD ... time trajectories, relative acoustic channel and energy were varied, then
    combined with measured South African backgrounds"  -> counted addition = VTUAD vessel clip, broad
    time-stretch (0.5-6x; clips are 2-6 min, windows 15 min), spectral tilt +-6 dB/oct, optional low cut,
    log-uniform share.
  * "A zero target ... does not mean the original background is vessel-free" -> uncounted natural vessels:
    HearMyShip v1.0.0 third-octave source spectra (CC0) as straight-line passes (random CPA, recorded speed,
    spherical spreading), mixed at a broad relative level.
  * "A passage reference may include ambient sound from its original recording" -> uncounted VTUAD
    background-class recordings (ONC ambient without a qualified vessel passage).
  * All ten released stations; duty-cycled stations (12 min on / 48 off) use windows that span one gap.

Target, as defined: share = sum(counted added energy) / sum(mixture energy) over present minute-band cells.

  .venv/bin/python -I scripts/synth_v3.py --n 150000 --seed 10 --clips train
Output: data/processed/synth/synthv3_<clips>_s<seed>.npz
"""
import argparse
import hashlib
import io
import json
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import synth_vtuad as sv  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
HMS_KEYS = ['31.5', '40', '50', '63', '80', '100', '125', '160', '200', '250', '315', '400', '500', '630', '800',
            '1000', '1250', '1600', '2000', '2500', '3150', '4000', '5000', '6300', '8000']

# A-priori priors (see docstring).
P_ZERO = 0.35
SHARE_RANGE = (0.005, 0.95)
P_HMS = 0.5                    # windows with an uncounted natural small-craft pass
HMS_PEAK_SNR_DB = (-10.0, 20.0)   # its peak-minute broadband level relative to the background median minute
HMS_CPA_M = (20.0, 2000.0)
P_VBG = 0.35                   # windows with uncounted VTUAD background-class ambient
VBG_REL_DB = (-15.0, 5.0)      # its mean broadband level relative to the background mean
P_DROP_FIRST, P_DROP_LAST = 0.5, 0.15
VAL_HULL_MOD = 5               # hulls with hash % 5 == 0 are validation-only
HMS_MAX_PASSES = 1            # v4: up to this many independent small-craft passes (uniform count 1..max)
P_BGMIX = 0.0                  # v4: uncounted second same-station background (different time)
BGMIX_DB = (-15.0, 3.0)
USE_CONTAINER = False
P_SECOND = 0.0                 # v4: probability of a second counted passage ("count" is not scored)


def hull_is_val(h):
    return int(hashlib.md5(str(h).encode()).hexdigest(), 16) % VAL_HULL_MOD == 0


def load_backgrounds():
    out = {}
    with zipfile.ZipFile(ROOT / "data/raw/South_African_Real_Acoustics.zip") as z:
        for f in sorted(n for n in z.namelist() if n.endswith(".parquet")):
            t = pq.read_table(io.BytesIO(z.read(f)), columns=["recorder", "t", "dur"] + sv.BANDS).to_pandas()
            t["t"] = pd.to_datetime(t["t"])
            t = t.sort_values(["recorder", "t"]).reset_index(drop=True)
            ok = (t["dur"] >= 55) & np.isfinite(t[sv.BANDS]).all(axis=1)
            dt = t["t"].diff().dt.total_seconds()
            same = t["recorder"] == t["recorder"].shift()
            ok_all = ok.astype(int).rolling(15).sum().to_numpy() == 15
            starts = np.array([], int)
            for max_gap, max_gaps in ((65, 0), (3600, 1)):   # contiguous first; else allow one duty-cycle gap
                step = dt.between(55, max_gap) & same
                gap = dt.between(65, max_gap, inclusive="neither") & same
                step_all = step.astype(int).rolling(14).sum().to_numpy() == 14
                gap_ok = gap.astype(int).rolling(14).sum().to_numpy() <= max_gaps
                starts = np.flatnonzero(ok_all & step_all & gap_ok) - 14
                if len(starts):
                    break
            out[Path(f).stem] = (t[sv.BANDS].to_numpy(np.float32), starts)
            print(f"  {Path(f).stem}: {len(starts)} window starts", flush=True)
    return out


def load_hms():
    d = json.load(open(ROOT / "data/external/hearmyship/vessels.json"))
    rows = [v for v in d if v.get("thirdOctaveData") and all(v["thirdOctaveData"].get(k) is not None for k in HMS_KEYS)]
    sl = np.array([[v["thirdOctaveData"][k] for k in HMS_KEYS] for v in rows], float)
    speed = np.array([v["speed"] if v.get("speed") else 4.0 for v in rows], float)
    return sl, np.clip(speed, 1.0, 15.0)


def hms_pass(sl_db, speed, rng):
    """(15, 25) linear received energy of one straight-line pass, unit-free (scaled later)."""
    cpa = np.exp(rng.uniform(*np.log(HMS_CPA_M)))
    t0 = rng.uniform(-3, 18) * 60.0                                     # CPA time (s); may fall outside window
    ts = (np.arange(90) + 0.5) * 10.0                                   # 10 s sub-steps
    r = np.sqrt(cpa ** 2 + (speed * (ts - t0)) ** 2)
    e = 10 ** ((sl_db[None, :] - 20 * np.log10(r)[:, None]) / 10)
    tilt = rng.uniform(-3, 3) * sv.LOG2F
    return e.reshape(15, 6, 25).mean(1) * 10 ** (tilt / 10)


def vtuad_ambient(clips_bg, rng):
    c = clips_bg[rng.integers(len(clips_bg))]
    reps = int(np.ceil(90 / len(c)))
    seq = np.concatenate([c[::(-1) ** k] for k in range(reps)])          # mirror-tile short clips
    s0 = rng.integers(0, len(seq) - 90 + 1)
    tilt = rng.uniform(-3, 3) * sv.LOG2F
    return seq[s0:s0 + 90].reshape(15, 6, 25).mean(1) * 10 ** (tilt / 10)


def synthesize(n, seed, clip_split):
    rng = np.random.default_rng(seed)
    bgs = load_backgrounds()
    stations = [s for s in bgs if len(bgs[s][1])]
    ix, clips = sv.load_passages()
    if USE_CONTAINER:                     # counted reference = full released container (includes its ambient)
        cdir = ROOT / "data/processed/vtuad_tol_container"
        n_swap = 0
        for k, u in enumerate(ix["uid"]):
            f = cdir / f"{u}.npy"
            if f.exists():
                c = np.load(f)
                if np.isfinite(c).all() and len(c) >= 6:
                    clips[k] = c; n_swap += 1
        print(f"container references: {n_swap} of {len(clips)} clips", flush=True)
    if clip_split != "all":
        keep = [i for i, h in enumerate(ix["hull_id"]) if hull_is_val(h) == (clip_split == "val")]
        ix, clips = ix.iloc[keep].reset_index(drop=True), [clips[i] for i in keep]
    allix = pd.read_csv(ROOT / "data/processed/vtuad_tol/index.csv")
    clips_bg = [np.load(ROOT / f"data/processed/vtuad_tol/{u}.npy") for u in allix.loc[allix.label == "background", "uid"]]
    clips_bg = [c for c in clips_bg if np.isfinite(c).all() and len(c) >= 6]
    hms_sl, hms_speed = load_hms()
    print(f"{len(stations)} stations, {len(clips)} passages ({clip_split}), {len(clips_bg)} VTUAD ambient, "
          f"{len(hms_sl)} HearMyShip vessels", flush=True)

    X = np.empty((n, 15, 25), np.float32)
    y = np.zeros(n, np.float32)
    st = np.empty(n, object); hull = np.full(n, "", object); flags = np.zeros((n, 2), np.int8)
    for i in range(n):
        s = stations[rng.integers(len(stations))]
        A, starts = bgs[s]
        s0 = starts[rng.integers(len(starts))]
        e_bg = 10 ** (A[s0:s0 + 15].astype(np.float64) / 10)
        present = np.ones(15, bool)
        present[0] = rng.random() >= P_DROP_FIRST
        present[14] = rng.random() >= P_DROP_LAST
        ref = np.median(e_bg.sum(1))
        if rng.random() < P_BGMIX:                                        # uncounted second real background
            s1 = starts[rng.integers(len(starts))]
            e_bg = e_bg + 10 ** (A[s1:s1 + 15].astype(np.float64) / 10) * 10 ** (rng.uniform(*BGMIX_DB) / 10)
        if rng.random() < P_HMS:                                          # uncounted natural vessel(s)
            for _ in range(rng.integers(1, HMS_MAX_PASSES + 1)):
                k = rng.integers(len(hms_sl))
                v = hms_pass(hms_sl[k], hms_speed[k], rng)
                v *= ref * 10 ** (rng.uniform(*HMS_PEAK_SNR_DB) / 10) / v.sum(1).max()
                e_bg = e_bg + v
            flags[i, 0] = 1
        if rng.random() < P_VBG:                                          # uncounted ONC ambient
            a = vtuad_ambient(clips_bg, rng)
            a *= e_bg.sum(1).mean() * 10 ** (rng.uniform(*VBG_REL_DB) / 10) / a.sum(1).mean()
            e_bg = e_bg + a; flags[i, 1] = 1
        mix = e_bg
        if rng.random() >= P_ZERO:
            j = rng.integers(len(clips))
            v = sv.place_passage(clips[j], rng)
            if rng.random() < P_SECOND:
                v = v * rng.uniform(0.1, 1.0) + sv.place_passage(clips[rng.integers(len(clips))], rng) * rng.uniform(0.1, 1.0)
            if v[present].sum() > 0:
                share = np.exp(rng.uniform(*np.log(SHARE_RANGE)))
                v *= share / (1 - share) * e_bg[present].sum() / v[present].sum()
                mix = e_bg + v
                y[i] = v[present].sum() / mix[present].sum()
                hull[i] = str(ix.at[j, "hull_id"])
        out = np.round(10 * np.log10(mix), 1)                             # released data are 0.1 dB
        out[~present] = np.nan
        X[i] = out
        st[i] = s
    return dict(X=X, y=y, station=st.astype(str), hull=hull.astype(str), uncounted=flags)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=150000)
    ap.add_argument("--seed", type=int, default=10)
    ap.add_argument("--clips", choices=["train", "val", "all"], default="train")
    ap.add_argument("--v4", action="store_true", help="richer uncounted sound + multi-passage priors")
    ap.add_argument("--container", action="store_true", help="counted passages use full VTUAD containers")
    ap.add_argument("--tag", default="")
    a = ap.parse_args()
    # Counted-passage channel/time priors (a priori, applied inside synth_vtuad.place_passage).
    sv.STRETCH, sv.TILT_DB_PER_OCT, sv.P_HP = (0.5, 6.0), 6.0, 0.3
    if a.v4:
        HMS_MAX_PASSES, HMS_PEAK_SNR_DB, P_BGMIX, P_SECOND = 3, (-10.0, 25.0), 0.3, 0.25
    USE_CONTAINER = a.container
    d = synthesize(a.n, a.seed, a.clips)
    out = ROOT / f"data/processed/synth/synth{'v4' if a.v4 else 'v3'}{a.tag}_{a.clips}_s{a.seed}.npz"
    np.savez_compressed(out, **d)
    y = d["y"]
    print(f"saved {out}: n={len(y)} zeros={np.mean(y == 0):.3f} mean={y.mean():.4f} "
          f"uncounted hms={d['uncounted'][:, 0].mean():.2f} vbg={d['uncounted'][:, 1].mean():.2f}", flush=True)
