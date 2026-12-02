"""Write the compact files the static web demo (docs/) reads. Only held-out
test records are exported, so everything the demo shows is on unseen patients."""
from __future__ import annotations

import base64
import json
from pathlib import Path

import numpy as np

DEMO_FS = 120      # display rate: the cleaned ECG is already low-passed at 40 Hz
SCALE = 200        # int16 units per mV


def _b64(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a).tobytes()).decode()


def export(dest: Path, test, probas, results):
    dest.mkdir(parents=True, exist_ok=True)
    gb = results["models"]["gbm"]
    recs = []
    for r, p in zip(test, probas):
        step = int(round(r["fs"] / DEMO_FS))
        sig = np.clip(np.round(r["clean"][::step] * SCALE), -32767, 32767).astype("<i2")
        (dest / f"rec_{r['name']}.json").write_text(json.dumps({
            "name": r["name"], "fs": DEMO_FS, "scale": SCALE, "sig": _b64(sig)}))
        recs.append({
            "name": r["name"], "fs": r["fs"], "hours": r["hours"],
            "det": _b64(r["det"].astype("<i4")), "lab": "".join(r["det_lab"]),
            "pv": _b64(np.round(p[:, 2] * 65535).astype("<u2")),
            "ps": _b64(np.round(p[:, 1] * 65535).astype("<u2")),
            "missed": _b64(r["missed_s"].astype("<i4")), "missed_lab": "".join(r["missed_lab"]),
        })
    summary = {
        "thresholds": gb["thresholds"],
        "merge_seconds": results["config"]["alerts"]["merge_seconds"],
        "metrics": {k: {c: {kk: vv for kk, vv in v[c].items() if kk != "ci95"} | {"ci95": v[c]["ci95"]}
                        for c in ("V", "S")} for k, v in results["models"].items()},
        "qrs": results["qrs_detector_test"],
        "test_hours": results["test_hours"],
        "curves": results["veb_curves"],
        "records": recs,
    }
    (dest / "summary.json").write_text(json.dumps(summary, default=float))
