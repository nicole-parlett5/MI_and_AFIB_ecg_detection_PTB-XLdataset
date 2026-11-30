"""Evaluate a finished run.

    python -m src.evaluate --run runs/<run>                # fold 9 (validation)
    python -m src.evaluate --run runs/<run> --split test   # fold 10, final report only
    python -m src.evaluate --run runs/<run> --split test --n-bootstrap 1000

Reports:
  * macro AUC and Fmax (benchmark definitions, Fmax threshold picked on the
    evaluated split itself, as in the paper), overall and per label group;
  * per-class sensitivity / specificity / F1 at the per-class thresholds in
    thresholds.json, which are fit on fold 9 only;
  * optional bootstrap 95% CIs for macro AUC and Fmax (overall, per group) and
    each class's AUC.

Run the test split once, after every modelling decision has been made on fold 9.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from .data import prepare
from .engine import get_device, load_run, predict
from .metrics import bootstrap_cis, evaluate_groups, fit_thresholds, threshold_metrics


def _fmt(v):
    return "  n/a" if v is None else f"{v:.3f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--checkpoint", default="best.pt")
    ap.add_argument("--n-bootstrap", type=int, default=0, help="bootstrap resamples for 95%% CIs")
    args = ap.parse_args()

    run = Path(args.run)
    device = get_device("auto")
    cfg, model, info, saved_scaler = load_run(run, device, args.checkpoint)
    splits, labels, scaler = prepare(cfg)
    assert np.allclose(saved_scaler.mean, scaler.mean) and np.allclose(saved_scaler.std, scaler.std), "scaler mismatch"
    assert info["classes"] == labels.classes, "class list mismatch with training run"
    win = dict(crop_len=cfg.get("crop_len", 250), stride=cfg.get("eval_stride"), agg=cfg.get("eval_agg", "max"))

    # Thresholds: always from fold 9. Older runs without thresholds.json get them fit here.
    thr_path = run / "thresholds.json"
    if thr_path.exists():
        thresholds = json.load(open(thr_path))["thresholds"]
    else:
        va = splits["val"]
        thresholds = fit_thresholds(va.y, predict(model, va.x, device, **win), labels.classes,
                                    labels.group_of_class, va.has_group)
        json.dump({"fit_on": "fold 9 (validation)", "checkpoint": args.checkpoint, "rule": "prob >= threshold",
                   "thresholds": thresholds}, open(thr_path, "w"), indent=2)
        print(f"thresholds.json was missing: fit on fold 9 and saved to {thr_path}")

    s = splits[args.split]
    p = predict(model, s.x, device, **win)
    m = evaluate_groups(s.y, p, labels.classes, labels.group_of_class, s.has_group)
    m["per_class_at_thresholds"] = threshold_metrics(s.y, p, labels.classes, labels.group_of_class,
                                                     s.has_group, thresholds)
    if args.n_bootstrap:
        m["bootstrap"] = bootstrap_cis(s.y, p, labels.classes, labels.group_of_class, s.has_group,
                                       args.n_bootstrap)

    tag = f"{args.split}_{Path(args.checkpoint).stem}"
    np.save(run / f"preds_{tag}.npy", p)
    np.save(run / f"ecg_ids_{args.split}.npy", s.ecg_ids)
    json.dump(m, open(run / f"metrics_{tag}.json", "w"), indent=2)

    boot = m.get("bootstrap", {})
    fold = "fold 10 (test)" if args.split == "test" else "fold 9 (val)"
    print(f"\n{fold}, checkpoint {args.checkpoint}")
    for g, v in m.items():
        if g in ("per_class_auc", "per_class_at_thresholds", "bootstrap"):
            continue
        line = f"[{g}] n={v['n']}  macro AUC {v['macro_auc']:.4f}"
        if g in boot:
            line += f" (95% CI {boot[g]['macro_auc_ci95'][0]:.4f}-{boot[g]['macro_auc_ci95'][1]:.4f})"
        line += f"  Fmax {v['fmax']:.4f}"
        if g in boot:
            line += f" (95% CI {boot[g]['fmax_ci95'][0]:.4f}-{boot[g]['fmax_ci95'][1]:.4f})"
        print(line)
    if boot:
        print(f"bootstrap: {boot['n_bootstrap']} resamples kept of {boot['n_draws']} drawn")

    note = "" if args.split == "test" else "  [optimistic: thresholds were fit on this fold]"
    print(f"\nper class at fold-9 thresholds{note}")
    print(f"{'class':<22}{'AUC':>7}{'AUC 95% CI':>17}{'thr':>8}{'sens':>7}{'spec':>7}{'F1':>7}{'pos':>6}{'n':>6}")
    for c in labels.classes:
        auc = m["per_class_auc"][c]
        ci = boot.get("per_class_auc_ci95", {}).get(c)
        t = m["per_class_at_thresholds"][c]
        print(f"{c:<22}{_fmt(auc):>7}{(f'{ci[0]:.3f}-{ci[1]:.3f}' if ci else ''):>17}{t['threshold']:>8.3f}"
              f"{_fmt(t['sensitivity']):>7}{_fmt(t['specificity']):>7}{_fmt(t['f1']):>7}{t['n_pos']:>6}{t['n']:>6}")
    print(f"\nsaved {run / f'metrics_{tag}.json'}")


if __name__ == "__main__":
    main()
