"""12-lead ECG plot shared by explore.py and predict.py."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def plot_12lead(sig: np.ndarray, lead_names: list[str], fs: float, title: str, out: str | Path,
                units: str = "mV") -> None:
    """sig: (T, 12). Leads laid out column-major: I..aVF left, V1..V6 right."""
    t = np.arange(sig.shape[0]) / fs
    fig, axes = plt.subplots(6, 2, figsize=(14, 12), sharex=True)
    for i, ax in enumerate(axes.T.flat):
        ax.plot(t, sig[:, i], lw=0.8, color="black")
        ax.set_ylabel(f"{lead_names[i]} ({units})", rotation=0, ha="right", va="center")
        ax.grid(alpha=0.3)
    for ax in axes[-1]:
        ax.set_xlabel("time (s)")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(out, dpi=110)
    plt.close(fig)
