"""Quick look at PTB-XL labels and signals.

    python -m src.explore [--data-root data/ptb-xl] [--out runs/explore]

Label counts use every statement in scp_codes regardless of its likelihood
value, which is how the benchmark (and src/data.py) builds labels.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import wfdb

from .data import load_metadata  # ptbxl_database.csv (index ecg_id) + ast.literal_eval of scp_codes
from .plotting import plot_12lead

SUPERCLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]


def section(title: str) -> None:
    print(f"\n=== {title} ===")


def plot_record(db: pd.DataFrame, root: Path, ecg_id: int, title: str, out: Path) -> None:
    sig, meta = wfdb.rdsamp(str(root / db.at[ecg_id, "filename_lr"]))
    plot_12lead(sig, meta["sig_name"], meta["fs"],
                f"{title}  |  ecg_id {ecg_id}  |  {db.at[ecg_id, 'scp_codes']}  |  {meta['fs']} Hz, raw (unfiltered)",
                out, units=meta["units"][0])
    print(f"saved {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", default="data/ptb-xl")
    ap.add_argument("--out", default="runs/explore")
    args = ap.parse_args()
    root, out = Path(args.data_root), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    db, scp = load_metadata(root)
    section("Dataset")
    print(f"{len(db)} ECGs from {db['patient_id'].nunique()} patients")

    section("scp_statements.csv")
    print(f"{len(scp)} statements")
    for kind in ("diagnostic", "form", "rhythm"):
        print(f"  {kind:<10} {int((scp[kind] == 1).sum()):3d}")
    both = int(((scp["diagnostic"] == 1) & (scp["form"] == 1)).sum())
    print(f"  ({both} statements are both diagnostic and form, so the counts overlap)")

    # one row per (ecg_id, statement)
    pairs = db["scp_codes"].apply(list).explode().dropna().rename("code").to_frame()
    pairs = pairs[pairs["code"].isin(scp.index)]
    pairs = pairs.join(scp[["diagnostic", "rhythm", "diagnostic_class"]], on="code")

    section("ECGs per diagnostic superclass (ECG counted once per class)")
    diag = pairs[pairs["diagnostic"] == 1]
    per_ecg_classes = diag.groupby(level=0)["diagnostic_class"].apply(lambda s: set(s.dropna()))
    for c in SUPERCLASSES:
        n = int(per_ecg_classes.apply(lambda s, c=c: c in s).sum())
        print(f"  {c:<5} {n:6d}  ({100 * n / len(db):5.1f}%)")
    n_none = len(db) - int((per_ecg_classes.apply(len) > 0).sum())
    print(f"  no diagnostic superclass: {n_none}")

    section("ECGs per rhythm statement")
    rhythm = pairs[pairs["rhythm"] == 1]
    counts = rhythm.groupby("code").apply(lambda g: g.index.nunique()).sort_values(ascending=False)
    for code, n in counts.items():
        print(f"  {code:<6} {n:6d}  {scp.at[code, 'description']}")
    print(f"  no rhythm statement: {len(db) - rhythm.index.nunique()}")

    section("Labels per ECG (multi-label check)")
    n_super = per_ecg_classes.apply(len).reindex(db.index, fill_value=0)
    n_codes = db["scp_codes"].apply(len)
    n_super_rhythm = n_super + rhythm.groupby(level=0)["code"].nunique().reindex(db.index, fill_value=0)
    hist = pd.DataFrame({
        "superclasses": n_super.value_counts(),
        "superclasses+rhythm": n_super_rhythm.value_counts(),
        "all scp_codes": n_codes.value_counts(),
    }).fillna(0).astype(int).sort_index()
    hist.index.name = "n labels"
    print(hist.to_string())
    print(f"  {100 * (n_super > 1).mean():.1f}% of ECGs have >1 superclass; "
          f"{100 * (n_super_rhythm > 1).mean():.1f}% have >1 superclass-or-rhythm label")

    section("Example plots")
    # MI: an MI statement with likelihood 100. Rhythm statements almost always
    # carry likelihood 0, so for AFIB require it to be the only rhythm statement
    # (otherwise e.g. ecg_id 17, primarily atrial flutter, would be picked).
    mi_codes = set(scp.index[scp["diagnostic_class"] == "MI"])
    rhythm_codes = set(scp.index[scp["rhythm"] == 1])
    mi_id = next(i for i, c in db["scp_codes"].items() if any(c.get(k, 0) == 100 for k in mi_codes))
    afib_id = next(i for i, c in db["scp_codes"].items() if rhythm_codes & set(c) == {"AFIB"})
    plot_record(db, root, mi_id, "Myocardial infarction (MI)", out / f"mi_ecg{mi_id}.png")
    plot_record(db, root, afib_id, "Atrial fibrillation (AFIB)", out / f"afib_ecg{afib_id}.png")


if __name__ == "__main__":
    main()
