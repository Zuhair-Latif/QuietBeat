"""Download the 44 non-paced MIT-BIH Arrhythmia Database records from PhysioNet
into data/mitdb/ and verify each file against PhysioNet's published SHA-256.

    python scripts/download_data.py

About 85 MB. Already-downloaded files that pass the checksum are skipped.
"""
import hashlib
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEST = ROOT / "data" / "mitdb"
SUMS = ROOT / "data" / "SHA256SUMS.txt"
BASE = "https://physionet.org/files/mitdb/1.0.0/"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    entries = [line.split() for line in SUMS.read_text().splitlines() if line.strip()]
    bad = []
    for i, (digest, name) in enumerate(entries, 1):
        f = DEST / name
        if f.exists() and sha256(f) == digest:
            continue
        print(f"[{i}/{len(entries)}] {name}", flush=True)
        try:
            urllib.request.urlretrieve(BASE + name, f)
        except Exception as e:  # network errors, proxies, etc.
            print(f"   download failed: {e}")
            bad.append(name)
            continue
        if sha256(f) != digest:
            print("   checksum mismatch")
            bad.append(name)
    if bad:
        print(f"\n{len(bad)} files failed: {bad[:8]}")
        print("Retry, or download the ZIP from https://physionet.org/content/mitdb/1.0.0/ "
              "and copy the 100.dat/100.hea/100.atr ... files into data/mitdb/.")
        sys.exit(1)
    print(f"\nAll {len(entries)} files present and verified in {DEST}")


if __name__ == "__main__":
    main()
