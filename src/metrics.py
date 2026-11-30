"""Macro ROC AUC and sample-centric Fmax, as used in Strodthoff et al. 2020."""
from __future__ import annotations

import warnings

import numpy as np
from sklearn.metrics import roc_auc_score


def macro_auc(y_true: np.ndarray, y_prob: np.ndarray) -> tuple[float, np.ndarray]:
    """Unweighted mean ROC AUC over classes.

    Classes with only one label value in `y_true` have undefined AUC; they are
    reported as NaN and excluded from the mean, with a warning.
    """
    per_class = np.full(y_true.shape[1], np.nan)
    for c in range(y_true.shape[1]):
        if 0 < y_true[:, c].sum() < len(y_true):
            per_class[c] = roc_auc_score(y_true[:, c], y_prob[:, c])
    n_missing = int(np.isnan(per_class).sum())
    if n_missing:
        warnings.warn(f"{n_missing} class(es) have no positives or no negatives; excluded from macro AUC")
    return float(np.nanmean(per_class)), per_class


def fmax(y_true: np.ndarray, y_prob: np.ndarray, thresholds: np.ndarray | None = None) -> tuple[float, float]:
    """Sample-centric Fmax (CAFA style), as in the PTB-XL benchmark.

    For each threshold t: precision is averaged over samples with at least one
    prediction >= t, recall is averaged over all samples. Returns (Fmax, t*).
    """
    if thresholds is None:
        thresholds = np.linspace(0.0, 1.0, 101)
    y_true = y_true.astype(bool)
    n_pos = y_true.sum(1)
    best_f, best_t = 0.0, 0.0
    for t in thresholds:
        pred = y_prob >= t
        tp = (pred & y_true).sum(1)
        n_pred = pred.sum(1)
        covered = n_pred > 0
        if not covered.any():
            continue
        prec = (tp[covered] / n_pred[covered]).mean()
        rec = np.divide(tp, n_pos, out=np.zeros(len(tp), dtype=float), where=n_pos > 0).mean()
        if prec + rec > 0:
            f = 2 * prec * rec / (prec + rec)
            if f > best_f:
                best_f, best_t = float(f), float(t)
    return best_f, best_t


def evaluate_groups(y_true, y_prob, classes, group_of_class, has_group) -> dict:
    """Overall metrics plus per-group metrics.

    Per-group metrics are computed only on records with >=1 label in that
    group, which reproduces the benchmark's sample set for that task even when
    one model is trained on several groups at once.
    """
    out = {}
    auc, per_class = macro_auc(y_true, y_prob)
    f, t = fmax(y_true, y_prob)
    out["all"] = {"macro_auc": auc, "fmax": f, "fmax_threshold": t, "n": int(len(y_true))}
    out["per_class_auc"] = {c: (None if np.isnan(a) else float(a)) for c, a in zip(classes, per_class)}

    groups = list(dict.fromkeys(group_of_class))
    if len(groups) > 1:
        for g in groups:
            cols = np.array([gc == g for gc in group_of_class])
            rows = has_group[g]
            yt, yp = y_true[rows][:, cols], y_prob[rows][:, cols]
            auc, _ = macro_auc(yt, yp)
            f, t = fmax(yt, yp)
            out[g] = {"macro_auc": auc, "fmax": f, "fmax_threshold": t, "n": int(rows.sum())}
    return out


# ------------------------------------------------------------ per-class thresholds
def _class_rows(c: int, group_of_class, has_group) -> np.ndarray:
    """Rows on which class c is evaluated: records with >=1 label in its group
    (records without any label in a group are unlabelled for it, not negative)."""
    return has_group[group_of_class[c]]


def fit_thresholds(y_true, y_prob, classes, group_of_class, has_group) -> dict:
    """Per-class threshold maximizing F1 (decision rule: prob >= threshold).

    Meant to be fit on fold 9 only. Classes without positives fall back to 0.5.
    """
    from sklearn.metrics import precision_recall_curve

    out = {}
    for c, name in enumerate(classes):
        rows = _class_rows(c, group_of_class, has_group)
        yt, yp = y_true[rows, c], y_prob[rows, c]
        n_pos = int(yt.sum())
        if n_pos == 0:
            out[name] = {"threshold": 0.5, "fit_f1": None, "fit_n_pos": 0, "note": "no positives; default 0.5"}
            continue
        prec, rec, thr = precision_recall_curve(yt, yp)
        f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros_like(prec), where=(prec + rec) > 0)[:-1]
        i = int(np.argmax(f1))
        out[name] = {"threshold": float(thr[i]), "fit_f1": float(f1[i]), "fit_n_pos": n_pos}
    return out


def threshold_metrics(y_true, y_prob, classes, group_of_class, has_group, thresholds: dict) -> dict:
    """Per-class sensitivity, specificity, F1 at fixed thresholds."""
    out = {}
    for c, name in enumerate(classes):
        rows = _class_rows(c, group_of_class, has_group)
        yt = y_true[rows, c].astype(bool)
        pred = y_prob[rows, c] >= thresholds[name]["threshold"]
        tp, fp = int((pred & yt).sum()), int((pred & ~yt).sum())
        fn, tn = int((~pred & yt).sum()), int((~pred & ~yt).sum())
        sens = tp / (tp + fn) if tp + fn else None
        spec = tn / (tn + fp) if tn + fp else None
        f1 = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None
        out[name] = {"threshold": thresholds[name]["threshold"], "sensitivity": sens, "specificity": spec,
                     "f1": f1, "tp": tp, "fp": fp, "fn": fn, "tn": tn, "n_pos": tp + fn, "n": int(rows.sum())}
    return out


# ------------------------------------------------------------ bootstrap
def bootstrap_cis(y_true, y_prob, classes, group_of_class, has_group, n_boot: int, seed: int = 0) -> dict:
    """95% percentile bootstrap CIs for macro AUC and Fmax (overall and per
    group) and for each class's AUC. As in the benchmark, resamples where some
    class has no positives are discarded and redrawn up to `n_boot` kept samples
    (with a cap on attempts)."""
    rng = np.random.default_rng(seed)
    n, kept, tries = len(y_true), [], 0
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        while len(kept) < n_boot and tries < 20 * n_boot:
            tries += 1
            idx = rng.integers(0, n, n)
            if (y_true[idx].sum(0) == 0).any():
                continue
            kept.append(evaluate_groups(y_true[idx], y_prob[idx], classes, group_of_class,
                                        {g: v[idx] for g, v in has_group.items()}))

    def ci(vals):
        vals = [v for v in vals if v is not None and not np.isnan(v)]
        return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))] if vals else None

    groups = [k for k in kept[0] if k != "per_class_auc"] if kept else []
    return {
        "n_bootstrap": len(kept), "n_draws": tries,
        **{g: {"macro_auc_ci95": ci([k[g]["macro_auc"] for k in kept]),
               "fmax_ci95": ci([k[g]["fmax"] for k in kept])} for g in groups},
        "per_class_auc_ci95": {c: ci([k["per_class_auc"][c] for k in kept]) for c in classes},
    }
