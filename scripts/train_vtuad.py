"""LightGBM on VTUAD-synthesized windows; leave-one-station-out CV (unseen backgrounds).

Reports per-held-out-station RMSE and overall OOF score (1 - RMSE), and writes a test prediction
averaged over fold models plus a provenance record. Never fits or calibrates on Test.csv.

  .venv/bin/python -I scripts/train_vtuad.py --synth data/processed/synth/synth_s0.npz
"""
import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.feats_vtuad import window_features  # noqa: E402

sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
PARAMS = dict(objective="regression", learning_rate=0.05, num_leaves=63, min_child_samples=100,
              feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1, num_threads=4)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synth", default="data/processed/synth/synth_s0.npz")
    ap.add_argument("--rounds", type=int, default=2000)
    ap.add_argument("--tag", default="v1")
    ap.add_argument("--hurdle", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    d = np.load(ROOT / a.synth, allow_pickle=False)
    F, y, st = window_features(d["X"]), d["y"].astype(float), d["station"]
    test = pd.read_csv(ROOT / "data/raw/Test.csv", dtype={"ID": str})
    Ft = window_features(test.drop(columns="ID").to_numpy(float).reshape(-1, 15, 25))
    print(f"features {F.shape} in {time.time() - t0:.0f}s", flush=True)

    oof, pt, rows = np.zeros(len(y)), np.zeros(len(Ft)), []
    stations = sorted(set(st))
    for s in stations:
        va = st == s
        # Early stopping on a random 10% of the training stations, not on the held-out station.
        tr_idx = np.flatnonzero(~va)
        rng = np.random.default_rng(0)
        es = rng.random(len(tr_idx)) < 0.1
        es_mask = np.zeros(len(y), bool)
        es_mask[tr_idx[es]] = True
        fit = lambda prm, idx, target: lgb.train(
            prm, lgb.Dataset(F.iloc[idx[~es_mask[idx]]], target[idx[~es_mask[idx]]]), a.rounds,
            valid_sets=[lgb.Dataset(F.iloc[idx[es_mask[idx]]], target[idx[es_mask[idx]]])],
            callbacks=[lgb.early_stopping(100, verbose=False)])
        if a.hurdle:
            # P(something added) x E[share | added]: ambiguous windows shrink toward the conditional mean.
            clf = fit(dict(PARAMS, objective="binary"), tr_idx, (y > 0).astype(float))
            pos = tr_idx[y[tr_idx] > 0]
            reg = fit(PARAMS, pos, y)
            pred = lambda X: clf.predict(X) * np.clip(reg.predict(X), 0, 1)
            iters = (clf.best_iteration, reg.best_iteration)
        else:
            m = fit(PARAMS, tr_idx, y)
            pred, iters = m.predict, m.best_iteration
        oof[va] = np.clip(pred(F[va]), 0, 1)
        pt += np.clip(pred(Ft), 0, 1) / len(stations)
        r = float(np.sqrt(np.mean((oof[va] - y[va]) ** 2)))
        z = float(oof[va & (y == 0)].mean())
        rows.append(dict(station=s, n=int(va.sum()), rmse=r, zero_window_mean_pred=z, iters=str(iters)))
        print(f"  held-out {s:17s} n={va.sum():6d} RMSE {r:.4f} mean pred on empty windows {z:.3f} iters {iters}",
              flush=True)
    rmse = float(np.sqrt(np.mean((oof - y) ** 2)))
    print(f"leave-station-out OOF RMSE {rmse:.4f}  score {1 - rmse:.4f}  "
          f"(constant-mean RMSE {np.std(y):.4f})", flush=True)

    out = ROOT / f"submissions/sub_vtuad_lgb_{a.tag}.csv"
    pd.DataFrame({"ID": test["ID"], "share_added_vessel": pt,
                  "score_added_vessel": pt}).to_csv(out, index=False)  # AUC-only diagnostic: monotone score
    np.save(ROOT / f"oof/oof_vtuad_lgb_{a.tag}.npy", oof); np.save(ROOT / f"oof/test_vtuad_lgb_{a.tag}.npy", pt)
    rec = dict(created=time.strftime("%Y-%m-%dT%H:%M:%S"), script_sha256=sha(__file__),
               features_sha256=sha(ROOT / "src/feats_vtuad.py"), synth_sha256=sha(ROOT / a.synth),
               synth_script_sha256=sha(ROOT / "scripts/synth_vtuad.py"), params=PARAMS, hurdle=a.hurdle, per_station=rows,
               oof_rmse=rmse, test_pred_mean=float(pt.mean()), test_pred_std=float(pt.std()),
               file_sha256=sha(out), seconds=time.time() - t0)
    Path(str(out) + ".json").write_text(json.dumps(rec, indent=2))
    print(f"wrote {out.name}; test pred mean {pt.mean():.4f} std {pt.std():.4f}", flush=True)


if __name__ == "__main__":
    main()
