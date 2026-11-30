"""Train on folds 1-8, select on fold 9. Fold 10 is never loaded into the model here.

    python -m src.train --config configs/superdiagnostic_xresnet1d101.yaml
"""
from __future__ import annotations

import argparse
import sys
import json
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn

from .data import prepare
from .engine import get_device, predict, random_crops, seed_everything
from .metrics import evaluate_groups, fit_thresholds
from .models import build_model


class _Tee:
    """Mirror writes to the terminal and to the run's train.log (line-buffered)."""
    def __init__(self, stream, log):
        self.stream, self.log = stream, log

    def write(self, s):
        self.stream.write(s)
        self.log.write(s)
        self.log.flush()

    def flush(self):
        self.stream.flush()
        self.log.flush()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--epochs", type=int, default=None, help="override config (e.g. for a smoke test)")
    ap.add_argument("--subset", type=float, default=None, metavar="FRACTION",
                    help="train on a random fraction of the training records (val/test stay full)")
    args = ap.parse_args()

    cfg = yaml.safe_load(open(args.config))
    if args.epochs is not None:
        cfg["epochs"] = args.epochs
    if args.subset is not None:
        if not 0 < args.subset <= 1:
            ap.error("--subset must be in (0, 1]")
        cfg["train_subset"] = args.subset
    seed_everything(cfg.get("seed", 42))
    device = get_device(cfg.get("device", "auto"))

    run_name = args.run_name or f"{Path(args.config).stem}_{time.strftime('%Y%m%d-%H%M%S')}"
    run_dir = Path(cfg.get("runs_dir", "runs")) / run_name
    run_dir.mkdir(parents=True, exist_ok=False)
    log = open(run_dir / "train.log", "a", buffering=1)
    sys.stdout, sys.stderr = _Tee(sys.stdout, log), _Tee(sys.stderr, log)
    print(f"run {run_name} | {time.strftime('%Y-%m-%d %H:%M:%S')} | python -m src.train {' '.join(sys.argv[1:])}")
    # effective config, including command-line overrides; evaluate.py/predict.py read this
    yaml.safe_dump({**cfg, "source_config": str(args.config)}, open(run_dir / "config.yaml", "w"), sort_keys=False)

    print("loading data ...")
    splits, labels, scaler = prepare(cfg)
    del splits["test"]  # never used during training or model selection
    scaler.save(run_dir / "scaler.npz")
    json.dump({"classes": labels.classes, "group_of_class": labels.group_of_class},
              open(run_dir / "classes.json", "w"), indent=2)
    tr, va = splits["train"], splits["val"]
    if cfg.get("train_subset", 1.0) < 1.0:
        n_full = len(tr.y)
        n_keep = max(1, round(cfg["train_subset"] * n_full))
        keep = np.sort(np.random.default_rng(cfg.get("seed", 42)).choice(n_full, n_keep, replace=False))
        tr = tr.subset(keep)
        np.save(run_dir / "train_subset_ecg_ids.npy", tr.ecg_ids)
        print(f"--subset {cfg['train_subset']}: training on {n_keep}/{n_full} records "
              f"(scaler still fit on all training folds)")
    print(f"train {len(tr.y)} | val {len(va.y)} | {len(labels.classes)} classes | device {device}")

    model = build_model(cfg["model"], len(labels.classes), **cfg.get("model_kwargs", {})).to(device)
    print(f"{cfg['model']}: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M params")

    bs, epochs = cfg.get("batch_size", 128), cfg["epochs"]
    steps_per_epoch = int(np.ceil(len(tr.y) / bs))
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.get("lr", 1e-2), weight_decay=cfg.get("weight_decay", 1e-2),
                            betas=(0.9, 0.99))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.get("lr", 1e-2), epochs=epochs,
                                                steps_per_epoch=steps_per_epoch, pct_start=cfg.get("pct_start", 0.3))
    loss_fn = nn.BCEWithLogitsLoss()  # multi-label: independent sigmoids, never softmax

    crop_len, stride = cfg.get("crop_len", 250), cfg.get("eval_stride", None)
    x_tr, y_tr = torch.from_numpy(tr.x), torch.from_numpy(tr.y)
    gen = torch.Generator().manual_seed(cfg.get("seed", 42))
    best_auc, history = -1.0, []

    for epoch in range(1, epochs + 1):
        model.train()
        t0, total = time.time(), 0.0
        perm = torch.randperm(len(y_tr), generator=gen)
        for i in range(steps_per_epoch):
            idx = perm[i * bs:(i + 1) * bs]
            xb = random_crops(x_tr[idx], crop_len, gen).to(device)
            yb = y_tr[idx].to(device)
            loss = loss_fn(model(xb), yb)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            total += loss.item() * len(idx)

        p_va = predict(model, va.x, device, crop_len, stride, cfg.get("eval_agg", "max"))
        m = evaluate_groups(va.y, p_va, labels.classes, labels.group_of_class, va.has_group)
        row = {"epoch": epoch, "train_loss": total / len(y_tr),
               **{f"val_{g}_{k}": v[k] for g, v in m.items() if g != "per_class_auc" for k in ("macro_auc", "fmax")},
               "sec": time.time() - t0}
        history.append(row)
        extra = " ".join(f"{g}={m[g]['macro_auc']:.4f}" for g in m if g not in ("all", "per_class_auc"))
        print(f"ep {epoch:3d} loss {row['train_loss']:.4f} "
              f"val_auc {m['all']['macro_auc']:.4f} val_fmax {m['all']['fmax']:.4f} {extra} ({row['sec']:.0f}s)")

        if m["all"]["macro_auc"] > best_auc:
            best_auc = m["all"]["macro_auc"]
            torch.save(model.state_dict(), run_dir / "best.pt")
            json.dump({"epoch": epoch, **m}, open(run_dir / "val_metrics_best.json", "w"), indent=2)
        json.dump(history, open(run_dir / "history.json", "w"), indent=2)

    torch.save(model.state_dict(), run_dir / "last.pt")

    # Per-class decision thresholds: maximize F1 on fold 9 with the selected checkpoint.
    model.load_state_dict(torch.load(run_dir / "best.pt", map_location=device))
    p_va = predict(model, va.x, device, crop_len, stride, cfg.get("eval_agg", "max"))
    thr = fit_thresholds(va.y, p_va, labels.classes, labels.group_of_class, va.has_group)
    json.dump({"fit_on": "fold 9 (validation)", "checkpoint": "best.pt", "rule": "prob >= threshold",
               "thresholds": thr}, open(run_dir / "thresholds.json", "w"), indent=2)
    print("per-class thresholds (max F1 on fold 9): "
          + ", ".join(f"{c}={v['threshold']:.3f}" for c, v in thr.items()))
    print(f"done. best val macro AUC {best_auc:.4f} -> {run_dir}")
    print(f"when model selection is final: python -m src.evaluate --run {run_dir} --split test")


if __name__ == "__main__":
    main()
