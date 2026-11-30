"""Predict labels for new 10-second 12-lead ECGs with a trained run.

    python -m src.predict --run runs/<run> data/ptb-xl/records100/21000/21837_lr
    python -m src.predict --run runs/<run> ecg.npy            # (1000, 12) at 100 Hz
    python -m src.predict --run runs/<run> ecg500.npy --fs 500  # (5000, 12), resampled

Inputs:
  * a WFDB record (path with or without .hea/.dat). Sampling rate, units and
    lead names are read from the header; leads are reordered to PTB-XL order.
  * a .npy array of shape (T, 12) in mV, leads in PTB-XL order
    (I, II, III, aVR, aVL, aVF, V1-V6), sampled at --fs (default 100).
Anything not at 100 Hz is resampled to 100 Hz with a polyphase anti-aliasing
filter (scipy.signal.resample_poly). After resampling the record must be
exactly 10 s (1000 samples), as in training.

Steps match training/evaluation exactly: the run's per-lead scaler, sliding
2.5 s windows aggregated by max, and the per-class thresholds in
thresholds.json (fit on fold 9).

Outputs, per input, in --out/<name>/: prediction.json and ecg.png.
Research model trained on PTB-XL; not a medical device.
"""
from __future__ import annotations

import argparse
import json
from fractions import Fraction
from pathlib import Path

import numpy as np

from .engine import get_device, load_run, predict
from .plotting import plot_12lead

PTBXL_LEADS = ["I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6"]
TARGET_FS, TARGET_LEN = 100, 1000


def load_input(path: str, fs_npy: float) -> tuple[np.ndarray, float, str]:
    """Return (signal (T, 12) in mV in PTB-XL lead order, fs, display name)."""
    p = Path(path)
    if p.suffix == ".npy":
        sig = np.load(p, allow_pickle=False).astype(np.float64)
        if sig.ndim != 2 or sig.shape[1] != 12:
            raise ValueError(f"{p}: expected shape (T, 12) with leads in PTB-XL order, got {sig.shape}")
        return sig, fs_npy, p.stem

    import wfdb

    rec = p.with_suffix("") if p.suffix in (".hea", ".dat") else p
    sig, meta = wfdb.rdsamp(str(rec))
    names = [n.upper() for n in meta["sig_name"]]
    missing = [l for l in PTBXL_LEADS if l not in names]
    if missing:
        raise ValueError(f"{rec}: leads {missing} not found in header (has {meta['sig_name']})")
    sig = sig[:, [names.index(l) for l in PTBXL_LEADS]]
    units = {u.lower() for u in meta["units"]}
    if units == {"uv"}:
        sig = sig / 1000.0
    elif units != {"mv"}:
        raise ValueError(f"{rec}: unsupported units {meta['units']} (expected mV)")
    return sig, float(meta["fs"]), rec.name


def to_100hz(sig: np.ndarray, fs: float) -> np.ndarray:
    if fs == TARGET_FS:
        return sig
    from scipy.signal import resample_poly

    if fs == 500:
        # PTB-XL's records100 sit one 500 Hz sample (2 ms) later than a plain
        # polyphase downsample of records500: across 20 fold-9 records, advancing
        # by one sample halved the RMS difference every time. Match that.
        sig = np.concatenate([sig[1:], sig[-1:]], axis=0)
    ratio = Fraction(TARGET_FS / fs).limit_denominator(1000)
    return resample_poly(sig, ratio.numerator, ratio.denominator, axis=0)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("inputs", nargs="+", help="WFDB record paths and/or .npy files")
    ap.add_argument("--run", required=True)
    ap.add_argument("--checkpoint", default="best.pt")
    ap.add_argument("--fs", type=float, default=100.0, help="sampling rate of .npy inputs (default 100)")
    ap.add_argument("--out", default=None, help="output dir (default: <run>/predictions)")
    args = ap.parse_args()

    run = Path(args.run)
    thr_path = run / "thresholds.json"
    if not thr_path.exists():
        raise SystemExit(f"{thr_path} missing: run `python -m src.evaluate --run {run}` to fit it on fold 9")
    thresholds = json.load(open(thr_path))["thresholds"]
    device = get_device("auto")
    cfg, model, info, scaler = load_run(run, device, args.checkpoint)
    classes = info["classes"]
    out_root = Path(args.out) if args.out else run / "predictions"

    for path in args.inputs:
        raw, fs, name = load_input(path, args.fs)
        sig = to_100hz(raw, fs)
        if sig.shape[0] != TARGET_LEN:
            raise ValueError(f"{path}: {raw.shape[0]} samples at {fs:g} Hz -> {sig.shape[0]} at 100 Hz; "
                             f"the model expects exactly 10 s ({TARGET_LEN} samples)")
        if not np.isfinite(sig).all():
            raise ValueError(f"{path}: non-finite values in signal")

        x = scaler.transform(sig[None]).transpose(0, 2, 1)  # (1, 12, 1000)
        probs = predict(model, x, device, cfg.get("crop_len", 250), cfg.get("eval_stride"),
                        cfg.get("eval_agg", "max"))[0]

        rows = [{"label": c, "probability": float(p), "threshold": thresholds[c]["threshold"],
                 "positive": bool(p >= thresholds[c]["threshold"])} for c, p in zip(classes, probs)]
        positives = sorted((r for r in rows if r["positive"]), key=lambda r: -r["probability"])
        result = {"input": str(path), "input_fs": fs, "resampled_to_100hz": fs != TARGET_FS,
                  "run": str(run), "checkpoint": args.checkpoint,
                  "labels_above_threshold": [{"label": r["label"], "probability": r["probability"]}
                                             for r in positives],
                  "all_classes": rows,
                  "note": "research model trained on PTB-XL; not for clinical use"}

        out_dir = out_root / name
        out_dir.mkdir(parents=True, exist_ok=True)
        json.dump(result, open(out_dir / "prediction.json", "w"), indent=2)
        summary = ", ".join(f"{r['label']} {r['probability']:.2f}" for r in positives) or "none above threshold"
        plot_12lead(sig, ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"], TARGET_FS,
                    f"{name}  |  predicted: {summary}"
                    + (f"  |  resampled {fs:g} -> 100 Hz" if fs != TARGET_FS else "  |  100 Hz"),
                    out_dir / "ecg.png")

        print(f"\n{name} ({fs:g} Hz{' -> 100 Hz' if fs != TARGET_FS else ''})")
        print(f"  {'class':<22}{'prob':>7}{'thr':>8}")
        for r in rows:
            print(f"  {r['label']:<22}{r['probability']:>7.3f}{r['threshold']:>8.3f}{'  <-- positive' if r['positive'] else ''}")
        print(f"  above threshold: {summary}")
        print(f"  saved {out_dir / 'prediction.json'}, {out_dir / 'ecg.png'}")


if __name__ == "__main__":
    main()
