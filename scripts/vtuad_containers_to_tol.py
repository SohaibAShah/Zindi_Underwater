"""VTUAD per-class container WAVs (vtuad_wav_<class>.zip, archive-aligned, v1.3.2) -> 10 s band energy.

Containers are the originally released clips: 184 of 525 are exactly 300 s longer than the AIS-qualified interval,
and for 167 of those the tail re-reads ambient from before the interval (VTUAD wrap-around README). The organisers
note a passage reference "may include ambient sound from its original recording", so this view is a documented
alternative to the strict-interval cuts. Same estimator as scripts/vtuad_to_tol.py.

clip_uid = first 16 hex of SHA-256 of the container WAV bytes (VTUAD metadata convention).

  .venv/bin/python -I scripts/vtuad_containers_to_tol.py
Output: data/processed/vtuad_tol_container/<clip_uid>.npy and index.csv
"""
import hashlib
import io
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.io import wavfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from vtuad_to_tol import band_blocks, to_float  # noqa: E402

SRC = ROOT / "data/external/vtuad"
OUT = ROOT / "data/processed/vtuad_tol_container"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    meta = pd.read_csv(SRC / "metadata.csv").set_index("clip_uid")
    reg = pd.read_csv(SRC / "registry_anonymized.csv").set_index("clip_uid")
    idx_path = OUT / "index.csv"
    rows = pd.read_csv(idx_path).to_dict("records") if idx_path.exists() else []
    seen = {(r["zip"], r["member"]) for r in rows}
    for zp in sorted(SRC.glob("vtuad_wav_*.zip")):
        with zipfile.ZipFile(zp) as z:
            for name in [n for n in z.namelist() if n.lower().endswith(".wav") and (zp.name, n) not in seen]:
                b = z.read(name)
                uid = hashlib.sha256(b).hexdigest()[:16]
                if uid not in meta.index:
                    print(f"  unmatched {zp.name}:{name}", flush=True)
                    continue
                fs, x = wavfile.read(io.BytesIO(b))
                if x.ndim > 1:
                    x = x[:, 0]
                blocks = band_blocks(to_float(x), fs)
                np.save(OUT / f"{uid}.npy", blocks)
                rows.append(dict(zip=zp.name, member=name, uid=uid, label=meta.at[uid, "label"],
                                 hull_id=reg.at[uid, "hull_id"] if uid in reg.index else "",
                                 fs=fs, seconds=x.size / fs, n_blocks=len(blocks),
                                 meta_duration_sec=float(meta.at[uid, "duration_sec"])))
                if len(rows) % 25 == 0:
                    pd.DataFrame(rows).to_csv(idx_path, index=False)
                    print(f"{len(rows)} clips", flush=True)
        pd.DataFrame(rows).to_csv(idx_path, index=False)
        print(f"done {zp.name}: total {len(rows)}", flush=True)


if __name__ == "__main__":
    main()
