"""Grid CNN on the full 15-minute x 25-band window, trained on VTUAD-passage mixtures (scripts/synth_vtuad.py).

Why: the organisers' starter notebook states the test's added passages derive from VTUAD (ONC) clips. A model that
sees the whole time-frequency grid can learn those passage signatures; the earlier LightGBM used ~140 summary
features and hull-grouped validation, which hides exactly that.

Validation: train on synth files --train, evaluate on synth file --val (different background draws,
same clip pool). --holdout_station drops that station's backgrounds from training so its val RMSE is
station-held-out. Nothing here fits on Test.csv; test inputs are only passed through the trained model.

  .venv/bin/python -I scripts/train_grid_cnn.py --name cnn_v1 --holdout_station 07_St_Francis
Output: runs/<name>_<timestamp>/{record.json, val_pred.npy, test.npy, model.pt}
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from cv_harness import git_state, sha  # noqa: E402

SYNTH = ROOT / "data/processed/synth"


def featurize(X):
    """(N,15,25) dB with NaN -> (N,3,15,25) float32: level re window median, excess over band floor, mask."""
    m = np.isfinite(X)
    ref = np.nanmedian(X.reshape(len(X), -1), axis=1)[:, None, None]
    floor = np.nanmin(X, axis=1, keepdims=True)
    a = np.where(m, (X - ref) / 10.0, 0.0)
    b = np.where(m, (X - floor) / 10.0, 0.0)
    return np.stack([a, b, m.astype(np.float32)], 1).astype(np.float32)


class Net(nn.Module):
    def __init__(self, w=64):
        super().__init__()
        def blk(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.GELU())
        self.body = nn.Sequential(blk(3, w), blk(w, w), blk(w, 2 * w), blk(2 * w, 2 * w),
                                  nn.MaxPool2d((1, 2)), blk(2 * w, 4 * w), blk(4 * w, 4 * w))
        self.head = nn.Sequential(nn.Linear(8 * w, 256), nn.GELU(), nn.Dropout(0.1), nn.Linear(256, 1))

    def forward(self, x):
        h = self.body(x)
        h = torch.cat([h.mean((2, 3)), h.amax((2, 3))], 1)
        return torch.sigmoid(self.head(h)).squeeze(1)


def predict(model, F, dev, bs=4096):
    model.eval()
    out = []
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
        for i in range(0, len(F), bs):
            out.append(model(torch.from_numpy(F[i:i + bs]).to(dev)).float().cpu().numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--train", default="synth_s1,synth_s2", help="comma list of data/processed/synth/<name>.npz")
    ap.add_argument("--val", default="synth_s0")
    ap.add_argument("--val_n", type=int, default=60000)
    ap.add_argument("--holdout_station", default="")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--bs", type=int, default=512)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    torch.manual_seed(a.seed)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()

    Xs, ys = [], []
    for s in a.train.split(","):
        d = np.load(SYNTH / f"{s}.npz")
        keep = ~np.isin(d["station"], a.holdout_station.split(","))
        Xs.append(d["X"][keep]); ys.append(d["y"][keep])
    Xtr, ytr = featurize(np.concatenate(Xs)), np.concatenate(ys).astype(np.float32)
    del Xs
    dv = np.load(SYNTH / f"{a.val}.npz")
    rv = np.random.default_rng(0).permutation(len(dv["y"]))[:a.val_n]
    Xva, yva, sva = featurize(dv["X"][rv]), dv["y"][rv], dv["station"][rv]
    test = pd.read_csv(ROOT / "data/raw/Test.csv")
    Xte = featurize(test.drop(columns="ID").to_numpy(np.float32).reshape(-1, 15, 25))
    print(f"train {len(ytr)} val {len(yva)} test {len(Xte)}  load {time.time() - t0:.0f}s", flush=True)

    model = Net(a.width).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = a.epochs * (len(ytr) // a.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.1)
    Xt, yt = torch.from_numpy(Xtr), torch.from_numpy(ytr)
    hist = []
    for ep in range(a.epochs):
        model.train()
        perm = torch.randperm(len(yt))
        tl = 0.0
        for i in range(len(yt) // a.bs):
            idx = perm[i * a.bs:(i + 1) * a.bs]
            xb, yb = Xt[idx].to(dev, non_blocking=True), yt[idx].to(dev)
            if torch.rand(1).item() < 0.5:  # passages are added in either time direction
                xb = xb.flip(2)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
                loss = ((model(xb).float() - yb) ** 2).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step(); sched.step()
            tl += loss.item()
        pv = predict(model, Xva, dev)
        rmse = float(np.sqrt(np.mean((pv - yva) ** 2)))
        hist.append(dict(epoch=ep, train_rmse=float(np.sqrt(tl / (len(yt) // a.bs))), val_rmse=rmse))
        print(f"ep {ep:2d} train {hist[-1]['train_rmse']:.4f} val {rmse:.4f}  {time.time() - t0:.0f}s", flush=True)

    pv = predict(model, Xva, dev)
    pte = predict(model, Xte, dev)
    per_station = {s: float(np.sqrt(np.mean((pv[sva == s] - yva[sva == s]) ** 2))) for s in np.unique(sva)}
    for s, r in per_station.items():
        print(f"  val {s:20s} RMSE {r:.4f}{'  (held out)' if s in a.holdout_station.split(',') else ''}")
    zero = yva == 0
    print(f"val RMSE {np.sqrt(np.mean((pv - yva) ** 2)):.4f}  mean pred on empty {pv[zero].mean():.4f}  "
          f"test mean {pte.mean():.4f} std {pte.std():.4f} frac<0.01 {np.mean(pte < 0.01):.3f}", flush=True)

    out = ROOT / "runs" / f"{a.name}_{time.strftime('%Y%m%d_%H%M%S')}"
    out.mkdir(parents=True, exist_ok=True)
    np.save(out / "val_pred.npy", pv); np.save(out / "test.npy", pte)
    torch.save(model.state_dict(), out / "model.pt")
    commit, dirty = git_state()
    rec = dict(name=a.name, args=vars(a), git_commit=commit, git_dirty=dirty, script_sha=sha(__file__),
               data_sha={s: sha(SYNTH / f"{s}.npz") for s in a.train.split(",") + [a.val]},
               val_rmse=float(np.sqrt(np.mean((pv - yva) ** 2))), val_rmse_per_station=per_station,
               history=hist, test_mean=float(pte.mean()), test_std=float(pte.std()), seconds=time.time() - t0)
    (out / "record.json").write_text(json.dumps(rec, indent=2))
    print(f"wrote {out}", flush=True)


if __name__ == "__main__":
    main()
