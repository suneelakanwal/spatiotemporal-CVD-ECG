"""One canvas for every figure in the paper: 8 x 6 inches, EPS.

Text is large on this canvas because a journal column shrinks it to about 3.5 inches wide,
where 18 pt becomes about 8 pt. Do not save with bbox_inches="tight": it changes the size.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SIZE = (8, 6)
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#0b0b0b", "#52514e", "#e1e0d9"
plt.rcParams.update({
    "figure.figsize": SIZE, "font.family": "DejaVu Sans", "font.size": 18, "axes.labelsize": 18,
    "xtick.labelsize": 16, "ytick.labelsize": 16, "text.color": INK, "axes.labelcolor": INK,
    "xtick.color": MUTED, "ytick.color": INK, "axes.edgecolor": MUTED, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": False, "grid.color": GRID, "axes.axisbelow": True,
    "ps.fonttype": 42, "figure.constrained_layout.use": True,
})


def save(fig, folder, name):
    """EPS for the paper and a PNG preview of the same canvas."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    fig.savefig(folder / f"{name}.eps")
    fig.savefig(folder / f"{name}.png", dpi=150)
    plt.close(fig)
