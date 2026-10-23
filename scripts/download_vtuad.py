"""Download VTUAD v1.3.2 (Zenodo 23037895, CC BY 4.0) into data/external/vtuad/, resumable, MD5-checked.

Fetches the strict-interval WAV archives (509 vessel clips cut to the AIS-qualified interval, 3 parts,
plus 16 background clips) and the small metadata files, 4 transfers in parallel (Zenodo throttles
per connection). Skips the log-mel feature store and the larger per-class archive-aligned WAVs.

  python -I scripts/download_vtuad.py
"""
import hashlib
import json
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "data/external/vtuad"
UA = "Mozilla/5.0 (X11; Linux x86_64)"
SKIP = ("vtuad_features_", "vtuad_wav_", "_test_probs.npz")


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    files = json.loads((DEST / "record.json").read_text())["files"]
    files = [f for f in files if not any(s in f["key"] for s in SKIP)]
    files.sort(key=lambda f: f["size"])  # small metadata first
    total = sum(f["size"] for f in files)
    print(f"{len(files)} files, {total / 1e9:.1f} GB", flush=True)
    with ThreadPoolExecutor(4) as ex:
        bad = [k for k in ex.map(fetch, files) if k]
    if bad:
        sys.exit(f"checksum mismatch, deleted, rerun to retry: {bad}")


def fetch(f):
    out = DEST / f["key"]
    want = f["checksum"].split(":", 1)[1]
    if out.exists() and out.stat().st_size == f["size"] and md5(out) == want:
        print(f"ok      {f['key']}", flush=True)
        return None
    url = f["links"]["self"]
    for attempt in range(5):
        r = subprocess.run(["curl", "-sS", "-L", "-A", UA, "-C", "-", "--retry", "5", "--retry-delay", "10",
                            "-o", str(out), url])
        if out.exists() and out.stat().st_size >= f["size"]:
            break
        print(f"retry   {f['key']} (curl exit {r.returncode})", flush=True)
    got = md5(out)
    status = "ok" if got == want else "BADMD5"
    print(f"{status:7s} {f['key']} {f['size'] / 1e6:.0f} MB", flush=True)
    if got != want:
        out.unlink()
        return f["key"]
    return None


if __name__ == "__main__":
    main()
