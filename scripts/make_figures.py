"""Regenerate the README figures from the saved forecasts in data/.

Run from the repository root:  python scripts/make_figures.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.calibration import coverage_by_horizon, inside, band  # noqa: E402

DATA, OUT = ROOT / "data", ROOT / "figures"
OUT.mkdir(exist_ok=True)
TEAL, RED, GOLD, INK, MUTE = "#0F766E", "#C2484B", "#9C8452", "#16212B", "#56626C"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 11, "axes.edgecolor": MUTE, "axes.labelcolor": INK,
    "xtick.color": MUTE, "ytick.color": MUTE, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": "#E4E0D6", "grid.linewidth": 0.8, "figure.dpi": 150,
})

sets = {
    "Sensex": (np.load(DATA / "forecasts.npy"), np.load(DATA / "actuals.npy"), np.load(DATA / "sensex_regime_labels.npy"), TEAL),
    "Nifty 50": (np.load(DATA / "nifty_forecasts.npy"), np.load(DATA / "nifty_actuals.npy"), np.load(DATA / "nifty_regime_labels.npy"), RED),
}
days = np.arange(1, 31)

fig, ax = plt.subplots(figsize=(8, 4.2))
ax.axhline(80, color=GOLD, ls="--", lw=1.5)
ax.text(30.4, 80, "promised 80%", color=GOLD, va="center", fontsize=10)
for name, (f, y, _, c) in sets.items():
    cov = 100 * coverage_by_horizon(f, y)
    ax.plot(days, cov, color=c, lw=2, label=f"{name} ({f.shape[0]} windows)")
ax.set_xlim(1, 30)
ax.set_ylim(60, 90)
ax.set_xlabel("forecast horizon (trading days ahead)")
ax.set_ylabel("empirical coverage of the 80% band (%)")
ax.set_title("Chronos-2's 80% band covers less than 80% after day 1", loc="left", fontsize=12.5, color=INK)
ax.legend(frameon=False, loc="lower left")
fig.tight_layout()
fig.savefig(OUT / "coverage_by_horizon.png", bbox_inches="tight")
plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 4.2))
ax.axhline(0, color=MUTE, lw=1)
for name, (f, y, r, c) in sets.items():
    gaps = []
    for d in range(30):
        hit = inside(y[:, d], *band(f, d))
        gaps.append(100 * (hit[r == "low_vol"].mean() - hit[r == "high_vol"].mean()))
    ax.plot(days, gaps, color=c, lw=2, label=name)
ax.set_xlim(1, 30)
ax.set_xlabel("forecast horizon (trading days ahead)")
ax.set_ylabel("coverage gap, low-vol minus high-vol (pts)")
ax.set_title("The regime gap flips sign as the horizon grows", loc="left", fontsize=12.5, color=INK)
ax.text(1.5, ax.get_ylim()[1] * 0.85, "calm-market forecasts cover more", color=MUTE, fontsize=9.5)
ax.text(1.5, ax.get_ylim()[0] * 0.85, "volatile-market forecasts cover more", color=MUTE, fontsize=9.5)
ax.legend(frameon=False, loc="upper right")
fig.tight_layout()
fig.savefig(OUT / "regime_gap.png", bbox_inches="tight")
plt.close(fig)
print("saved", sorted(p.name for p in OUT.glob("*.png")))
