"""PTB-XL loading, label aggregation, official split and per-lead standardization.

Follows Strodthoff et al. 2020 (ecg_ptbxl_benchmarking):
  * 100 Hz records (records100/), 1000 samples x 12 leads.
  * Labels come from the keys of `scp_codes`; likelihood values are ignored,
    as in the benchmark code.
  * Records with no label in the task's label set are dropped.
  * strat_fold 1-8 = train, 9 = validation, 10 = test.
"""
from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

TRAIN_FOLDS = tuple(range(1, 9))
VAL_FOLD = 9
TEST_FOLD = 10

# Label groups that can be combined into one multi-label task, e.g.
# ["superdiagnostic", "rhythm"] -> 5 + 12 = 17 outputs.
LABEL_GROUPS = ("superdiagnostic", "subdiagnostic", "diagnostic", "form", "rhythm")


def load_metadata(data_root: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    root = Path(data_root)
    db = pd.read_csv(root / "ptbxl_database.csv", index_col="ecg_id")
    db["scp_codes"] = db["scp_codes"].apply(ast.literal_eval)
    scp = pd.read_csv(root / "scp_statements.csv", index_col=0)
    return db, scp


def _codes_for_group(codes: dict, scp: pd.DataFrame, group: str) -> list[str]:
    keys = [k for k in codes if k in scp.index]
    if group == "diagnostic":
        return sorted({k for k in keys if scp.at[k, "diagnostic"] == 1})
    if group == "subdiagnostic":
        return sorted({str(scp.at[k, "diagnostic_subclass"]) for k in keys
                       if scp.at[k, "diagnostic"] == 1 and pd.notna(scp.at[k, "diagnostic_subclass"])})
    if group == "superdiagnostic":
        return sorted({str(scp.at[k, "diagnostic_class"]) for k in keys
                       if scp.at[k, "diagnostic"] == 1 and pd.notna(scp.at[k, "diagnostic_class"])})
    if group == "form":
        return sorted({k for k in keys if scp.at[k, "form"] == 1})
    if group == "rhythm":
        return sorted({k for k in keys if scp.at[k, "rhythm"] == 1})
    raise ValueError(f"unknown label group {group!r}; choose from {LABEL_GROUPS}")


@dataclass
class TaskLabels:
    ecg_ids: np.ndarray          # (N,) ecg_id of each kept record
    y: np.ndarray                # (N, C) float32 multi-hot
    classes: list[str]           # C class names, prefixed "group:" when >1 group
    group_of_class: list[str]    # C group names
    folds: np.ndarray            # (N,) strat_fold
    has_group: dict[str, np.ndarray]  # group -> (N,) bool, record has >=1 label in group


def build_labels(db: pd.DataFrame, scp: pd.DataFrame, groups: list[str]) -> TaskLabels:
    per_group = {g: db["scp_codes"].apply(lambda c, g=g: _codes_for_group(c, scp, g)) for g in groups}
    multi = len(groups) > 1

    classes, group_of_class = [], []
    for g in groups:
        gc = sorted({c for lst in per_group[g] for c in lst})
        classes += [f"{g}:{c}" if multi else c for c in gc]
        group_of_class += [g] * len(gc)
    col = {c: i for i, c in enumerate(classes)}

    has_group = {g: per_group[g].apply(len).to_numpy() > 0 for g in groups}
    keep = np.logical_or.reduce([has_group[g] for g in groups])

    y = np.zeros((len(db), len(classes)), dtype=np.float32)
    for g in groups:
        for row, lst in enumerate(per_group[g]):
            for c in lst:
                y[row, col[f"{g}:{c}" if multi else c]] = 1.0

    return TaskLabels(
        ecg_ids=db.index.to_numpy()[keep],
        y=y[keep],
        classes=classes,
        group_of_class=group_of_class,
        folds=db["strat_fold"].to_numpy()[keep],
        has_group={g: m[keep] for g, m in has_group.items()},
    )


def load_signals(db: pd.DataFrame, data_root: str | Path, cache_dir: str | Path) -> np.ndarray:
    """Return raw 100 Hz signals for every row of `db`, shape (N, 1000, 12) float32.

    Raw signals only: no filtering, no baseline-wander removal. Cached as .npy.
    """
    import wfdb  # imported lazily so metadata-only use doesn't need it

    cache = Path(cache_dir) / "ptbxl_records100_raw.npy"
    ids_cache = cache.with_suffix(".ids.npy")
    if cache.exists() and ids_cache.exists():
        ids = np.load(ids_cache)
        if np.array_equal(ids, db.index.to_numpy()):
            return np.load(cache, mmap_mode="r")

    root = Path(data_root)
    out = np.empty((len(db), 1000, 12), dtype=np.float32)
    for i, fname in enumerate(db["filename_lr"]):
        sig, meta = wfdb.rdsamp(str(root / fname))
        if sig.shape != (1000, 12) or meta["fs"] != 100:
            raise ValueError(f"{fname}: expected 1000x12 at 100 Hz, got {sig.shape} at {meta['fs']} Hz")
        out[i] = sig
        if (i + 1) % 2000 == 0:
            print(f"  loaded {i + 1}/{len(db)} records")
    if not np.isfinite(out).all():
        raise ValueError("non-finite values in raw signals")

    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, out)
    np.save(ids_cache, db.index.to_numpy())
    return out


@dataclass
class LeadScaler:
    """Per-lead standardization, statistics fit on training folds only."""
    mean: np.ndarray  # (12,)
    std: np.ndarray   # (12,)

    @classmethod
    def fit(cls, x_train: np.ndarray) -> "LeadScaler":
        # x_train: (N, T, 12). Accumulate in float64 to avoid precision loss.
        flat = np.asarray(x_train, dtype=np.float64).reshape(-1, x_train.shape[-1])
        return cls(mean=flat.mean(0).astype(np.float32), std=flat.std(0).astype(np.float32))

    def transform(self, x: np.ndarray) -> np.ndarray:
        return ((np.asarray(x, dtype=np.float32) - self.mean) / self.std).astype(np.float32)

    def save(self, path: str | Path) -> None:
        np.savez(path, mean=self.mean, std=self.std)

    @classmethod
    def load(cls, path: str | Path) -> "LeadScaler":
        d = np.load(path)
        return cls(mean=d["mean"], std=d["std"])


@dataclass
class SplitData:
    x: np.ndarray            # (N, 12, T) standardized, channels-first
    y: np.ndarray            # (N, C)
    has_group: dict[str, np.ndarray]
    ecg_ids: np.ndarray      # (N,)

    def subset(self, idx: np.ndarray) -> "SplitData":
        return SplitData(x=self.x[idx], y=self.y[idx],
                         has_group={g: v[idx] for g, v in self.has_group.items()}, ecg_ids=self.ecg_ids[idx])


def check_patient_overlap(db: pd.DataFrame, ecg_ids_by_split: dict[str, np.ndarray]) -> None:
    """Assert that no patient_id appears in more than one split, and print the result."""
    patients = {s: set(db.loc[ids, "patient_id"]) for s, ids in ecg_ids_by_split.items()}
    names = list(patients)
    overlaps = {f"{a}/{b}": len(patients[a] & patients[b])
                for i, a in enumerate(names) for b in names[i + 1:]}
    counts = ", ".join(f"{s} {len(p)}" for s, p in patients.items())
    print(f"patient overlap check: {counts} patients; shared: "
          + ", ".join(f"{k} {v}" for k, v in overlaps.items()))
    assert not any(overlaps.values()), f"patients shared between splits: {overlaps}"


def prepare(cfg: dict) -> tuple[dict[str, SplitData], TaskLabels, LeadScaler]:
    """Load everything for a task and return train/val/test splits.

    The scaler is fit on folds 1-8 only. The test split is returned so that
    evaluate.py can use it; train.py never touches it.
    """
    groups = cfg["task"] if isinstance(cfg["task"], list) else [cfg["task"]]
    db, scp = load_metadata(cfg["data_root"])
    labels = build_labels(db, scp, groups)
    raw_all = load_signals(db, cfg["data_root"], cfg.get("cache_dir", "data/cache"))
    row_of = {eid: i for i, eid in enumerate(db.index.to_numpy())}
    rows = np.array([row_of[e] for e in labels.ecg_ids])

    masks = {
        "train": np.isin(labels.folds, TRAIN_FOLDS),
        "val": labels.folds == VAL_FOLD,
        "test": labels.folds == TEST_FOLD,
    }
    check_patient_overlap(db, {name: labels.ecg_ids[m] for name, m in masks.items()})
    scaler = LeadScaler.fit(raw_all[rows[masks["train"]]])

    splits = {}
    for name, m in masks.items():
        x = scaler.transform(raw_all[rows[m]]).transpose(0, 2, 1).copy()  # (N, 12, T)
        splits[name] = SplitData(x=x, y=labels.y[m], has_group={g: v[m] for g, v in labels.has_group.items()},
                                 ecg_ids=labels.ecg_ids[m])
    return splits, labels, scaler
