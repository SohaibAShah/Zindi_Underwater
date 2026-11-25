"""Score a saved grid-CNN run (scripts/train_grid_cnn.py) on any synthetic set, and summarise its test predictions.

  .venv/bin/python -I scripts/eval_grid_cnn.py runs/<run_dir> synthbusy50_s4 [more sets...]
Appends results to <run_dir>/evals.json.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from train_grid_cnn import Net, featurize, predict  # noqa: E402


def main():
    run = Path(sys.argv[1])
    rec = json.loads((run / "record.json").read_text())
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = Net(rec["args"]["width"]).to(dev)
    model.load_state_dict(torch.load(run / "model.pt", map_location=dev))
    evals = json.loads((run / "evals.json").read_text()) if (run / "evals.json").exists() else {}
    for name in sys.argv[2:]:
        d = np.load(ROOT / "data/processed/synth" / f"{name}.npz")
        y, st = d["y"], d["station"]
        p = predict(model, featurize(d["X"]), dev)
        z = y == 0
        r = dict(rmse=float(np.sqrt(np.mean((p - y) ** 2))), rmse_zero=float(np.sqrt(np.mean(p[z] ** 2))),
                 rmse_pos=float(np.sqrt(np.mean((p[~z] - y[~z]) ** 2))), mean_pred_zero=float(p[z].mean()),
                 per_station={s: float(np.sqrt(np.mean((p[st == s] - y[st == s]) ** 2))) for s in np.unique(st)})
        evals[name] = r
        print(f"{name}: RMSE {r['rmse']:.4f}  zeros {r['rmse_zero']:.4f} (mean pred {r['mean_pred_zero']:.4f})  "
              f"positives {r['rmse_pos']:.4f}", flush=True)
    pte = np.load(run / "test.npy")
    print(f"test pred: mean {pte.mean():.4f} std {pte.std():.4f} pct {np.round(np.percentile(pte, [10, 25, 50, 75, 90]), 3)}")
    (run / "evals.json").write_text(json.dumps(evals, indent=2))


if __name__ == "__main__":
    main()
