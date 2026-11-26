"""Average the station-held-out v4 CNNs and choose one global shrink factor on our own validation.

Compliance (forum thread 36407): the scale is chosen ONLY on synthetic validation built from held-out VTUAD hulls,
scored on stations each model never trained on. No leaderboard or Test.csv statistic is used.

  .venv/bin/python -I scripts/ensemble_v4.py runs/cnn_v4_m1_* runs/cnn_v4_m2_* runs/cnn_v4_m3_*
Writes submissions/sub_cnn_v4_ens.csv and runs/ens_v4_<timestamp>/record.json
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--out", default="sub_cnn_v4_ens.csv")
    a = ap.parse_args()
    runs = [Path(r) for r in a.runs]
    recs = [json.loads((r / "record.json").read_text()) for r in runs]
    val = recs[0]["args"]["val"]
    assert all(r["args"]["val"] == val and r["args"]["val_n"] == recs[0]["args"]["val_n"] for r in recs)
    d = np.load(ROOT / "data/processed/synth" / f"{val}.npz")
    rv = np.random.default_rng(0).permutation(len(d["y"]))[:recs[0]["args"]["val_n"]]   # same as train_grid_cnn
    y, st = d["y"][rv], d["station"][rv]
    P = np.stack([np.load(r / "val_pred.npy") for r in runs])
    held = [set(r["args"]["holdout_station"].split(",")) for r in recs]

    # Station-held-out prediction for each row: mean of models that never saw its station.
    oof = np.full(len(y), np.nan)
    for s in np.unique(st):
        ms = [k for k, h in enumerate(held) if s in h]
        if ms:
            oof[st == s] = P[ms][:, st == s].mean(0)
    m = np.isfinite(oof)
    rm = lambda p, t: float(np.sqrt(np.mean((p - t) ** 2)))
    print(f"held-out-station rows {m.sum()} ({sorted(set(st[m]))})")
    print(f"  raw RMSE {rm(oof[m], y[m]):.4f}   all-model mean on all rows {rm(P.mean(0), y):.4f}")
    grid = np.round(np.arange(0.50, 1.201, 0.01), 2)
    scores = [rm(np.clip(oof[m] * g, 0, 1), y[m]) for g in grid]
    g = float(grid[int(np.argmin(scores))])
    print(f"  best shrink {g:.2f} -> RMSE {min(scores):.4f}")

    ids = pd.read_csv(ROOT / "data/raw/Test.csv", usecols=["ID"])["ID"]
    pt = np.clip(np.mean([np.load(r / "test.npy") for r in runs], 0) * g, 0, 1)
    pd.DataFrame({"ID": ids, "share_added_vessel": pt, "score_added_vessel": pt}).to_csv(
        ROOT / "submissions" / a.out, index=False)
    out = ROOT / "runs" / f"ens_v4_{time.strftime('%Y%m%d_%H%M%S')}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "record.json").write_text(json.dumps(dict(
        runs=[str(r) for r in runs], val=val, shrink=g, heldout_rmse_raw=rm(oof[m], y[m]),
        heldout_rmse_shrunk=min(scores), per_station={s: rm(oof[st == s] * g, y[st == s]) for s in sorted(set(st[m]))}),
        indent=2))
    print(f"wrote submissions/{a.out} and {out}")


if __name__ == "__main__":
    main()
