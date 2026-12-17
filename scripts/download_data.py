"""Download the "Default of Credit Card Clients" data into ./data/.

Source: Kaggle dataset ``uciml/default-of-credit-card-clients-dataset``
(https://www.kaggle.com/datasets/uciml/default-of-credit-card-clients-dataset),
licence CC0: Public Domain. It re-hosts the UCI Machine Learning Repository
dataset #350 (Yeh & Lien, 2009) as a single CSV, ``UCI_Credit_Card.csv``.

The script tries, in order:
1. the Kaggle CLI, if installed and configured (``~/.kaggle/kaggle.json``);
2. Kaggle's public download endpoint (works without an account for this
   CC0 dataset at the time of writing);
and then verifies the SHA-256 of the CSV so everyone trains on identical bytes.

Usage:
    python scripts/download_data.py
"""

from __future__ import annotations

import hashlib
import io
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
TARGET = DATA_DIR / "UCI_Credit_Card.csv"
EXPECTED_SHA256 = "a0f0ab49d6326671d6cd83be5c88dcf18007025fe9a53ecd699119c871176ca1"
KAGGLE_REF = "uciml/default-of-credit-card-clients-dataset"
KAGGLE_URL = f"https://www.kaggle.com/api/v1/datasets/download/{KAGGLE_REF}"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def via_cli() -> bool:
    if shutil.which("kaggle") is None:
        return False
    cmd = ["kaggle", "datasets", "download", "-d", KAGGLE_REF, "-p", str(DATA_DIR), "--unzip"]
    return subprocess.run(cmd).returncode == 0 and TARGET.exists()


def via_http() -> bool:
    print(f"Downloading {KAGGLE_URL}")
    req = urllib.request.Request(KAGGLE_URL, headers={"User-Agent": "python-urllib"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            payload = r.read()
    except OSError as exc:  # network error, 401/403, ...
        print(f"HTTP download failed: {exc}")
        return False
    with zipfile.ZipFile(io.BytesIO(payload)) as zf:
        TARGET.write_bytes(zf.read(TARGET.name))
    return True


def main() -> int:
    DATA_DIR.mkdir(exist_ok=True)
    if TARGET.exists() and sha256(TARGET) == EXPECTED_SHA256:
        print(f"Already present: {TARGET}")
        return 0
    if not (via_cli() or via_http()):
        print(
            "Could not download automatically. Download the dataset manually from\n"
            f"  https://www.kaggle.com/datasets/{KAGGLE_REF}\n"
            f"and place UCI_Credit_Card.csv in {DATA_DIR}/",
            file=sys.stderr,
        )
        return 1
    digest = sha256(TARGET)
    if digest != EXPECTED_SHA256:
        print(f"Checksum mismatch: {digest} (expected {EXPECTED_SHA256})", file=sys.stderr)
        return 1
    print(f"OK: {TARGET} (sha256 verified)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
