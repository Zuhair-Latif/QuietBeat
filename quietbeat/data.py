"""Loading MIT-BIH records and mapping beat labels to AAMI EC57 classes."""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import wfdb

# AAMI EC57 beat classes. Non-beat annotations (rhythm changes, noise
# markers, etc.) are not in this map and are dropped.
AAMI = {
    "N": "N", "L": "N", "R": "N", "e": "N", "j": "N",
    "A": "S", "a": "S", "J": "S", "S": "S",
    "V": "V", "E": "V",
    "F": "F",
    "/": "Q", "f": "Q", "Q": "Q",
}
CLASSES = ["N", "S", "V"]          # classes the model predicts
CLASS_INDEX = {c: i for i, c in enumerate(CLASSES)}


@dataclass
class Record:
    name: str
    fs: float
    signal: np.ndarray       # the chosen lead, in mV
    ann_samples: np.ndarray  # reference beat locations (samples)
    ann_classes: np.ndarray  # AAMI class letter per reference beat

    @property
    def hours(self) -> float:
        return len(self.signal) / self.fs / 3600.0


def load_record(data_dir: str | Path, name: int | str, lead: str = "MLII") -> Record:
    path = str(Path(data_dir) / str(name))
    rec = wfdb.rdrecord(path)
    if lead not in rec.sig_name:
        raise ValueError(f"record {name} has no {lead} lead: {rec.sig_name}")
    sig = rec.p_signal[:, rec.sig_name.index(lead)].astype(np.float64)
    ann = wfdb.rdann(path, "atr")
    keep = [i for i, s in enumerate(ann.symbol) if s in AAMI]
    samples = np.asarray(ann.sample)[keep]
    classes = np.asarray([AAMI[ann.symbol[i]] for i in keep])
    return Record(str(name), float(rec.fs), sig, samples, classes)


def verify_checksums(data_dir: str | Path, sums_file: str | Path) -> list[str]:
    """Return the files whose SHA-256 does not match PhysioNet's published list."""
    bad = []
    for line in Path(sums_file).read_text().splitlines():
        if not line.strip():
            continue
        digest, fname = line.split()
        f = Path(data_dir) / fname
        if not f.exists() or hashlib.sha256(f.read_bytes()).hexdigest() != digest:
            bad.append(fname)
    return bad
