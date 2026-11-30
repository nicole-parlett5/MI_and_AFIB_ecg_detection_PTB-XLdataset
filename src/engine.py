"""Training/inference helpers shared by train.py and evaluate.py."""
from __future__ import annotations

import random

import numpy as np
import torch


def get_device(pref: str = "auto") -> torch.device:
    if pref != "auto":
        return torch.device(pref)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def random_crops(x: torch.Tensor, crop_len: int | None, gen: torch.Generator) -> torch.Tensor:
    """One random window of `crop_len` samples per record. x: (B, 12, T)."""
    if crop_len is None or crop_len >= x.shape[-1]:
        return x
    starts = torch.randint(0, x.shape[-1] - crop_len + 1, (x.shape[0],), generator=gen)
    idx = starts[:, None] + torch.arange(crop_len)[None, :]
    return torch.gather(x, 2, idx[:, None, :].expand(-1, x.shape[1], -1))


def window_starts(T: int, crop_len: int | None, stride: int | None) -> list[int]:
    if crop_len is None or crop_len >= T:
        return [0]
    stride = stride or crop_len // 2
    starts = list(range(0, T - crop_len + 1, stride))
    if starts[-1] != T - crop_len:
        starts.append(T - crop_len)
    return starts


@torch.no_grad()
def predict(model, x: np.ndarray, device, crop_len=None, stride=None, agg="max", batch_size=256) -> np.ndarray:
    """Sigmoid probabilities per record; sliding windows aggregated by max/mean
    (the benchmark aggregates window predictions with max)."""
    model.eval()
    starts = window_starts(x.shape[-1], crop_len, stride)
    L = x.shape[-1] if len(starts) == 1 else crop_len
    out = []
    for i in range(0, len(x), batch_size):
        xb = torch.from_numpy(np.ascontiguousarray(x[i:i + batch_size])).to(device)
        probs = torch.stack([torch.sigmoid(model(xb[..., s:s + L])) for s in starts], 0)
        out.append((probs.amax(0) if agg == "max" else probs.mean(0)).float().cpu().numpy())
    return np.concatenate(out)


def load_run(run_dir, device, checkpoint: str = "best.pt"):
    """Load a finished run: (cfg, model in eval mode, class info, scaler)."""
    import json
    from pathlib import Path

    import yaml

    from .data import LeadScaler
    from .models import build_model

    run = Path(run_dir)
    cfg = yaml.safe_load(open(run / "config.yaml"))
    info = json.load(open(run / "classes.json"))
    model = build_model(cfg["model"], len(info["classes"]), **cfg.get("model_kwargs", {})).to(device)
    model.load_state_dict(torch.load(run / checkpoint, map_location=device))
    model.eval()
    return cfg, model, info, LeadScaler.load(run / "scaler.npz")
