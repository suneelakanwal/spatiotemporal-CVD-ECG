"""Draw the design diagrams (8 x 6 in EPS).   python scripts/framingham_diagrams.py --out docs/figures"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cvd.figures import BLUE, INK, MUTED, plt, save  # noqa: E402

PLAIN, TINT = "#ffffff", "#dbe9fa"


def canvas():
    fig = plt.figure()
    fig.set_layout_engine("none")
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 8), ylim=(0, 6))
    ax.axis("off")
    return fig, ax


def box(ax, x, y, w, h, text, fill=PLAIN, size=15, edge=MUTED):
    ax.add_patch(plt.Rectangle((x, y), w, h, fc=fill, ec=edge, lw=1.5))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=size, color=INK, linespacing=1.25)


def arrow(ax, a, b, color=MUTED):
    ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="-|>", color=color, lw=1.8, shrinkA=0, shrinkB=0,
                                                    mutation_scale=16))


def architecture(out):
    fig, ax = canvas()
    box(ax, 0.2, 4.95, 3.5, 0.85, "k similar training\npatients: 15 predictors")
    box(ax, 4.3, 4.95, 3.5, 0.85, "This patient\n15 predictors")
    box(ax, 0.2, 3.35, 3.5, 0.95, "Graph encoder\nGAT, 2 layers", TINT)
    box(ax, 4.3, 3.35, 3.5, 0.95, "Feature encoder\nMLP, 2 layers", TINT)
    box(ax, 1.0, 1.75, 6.0, 0.95, "Scalar gate: one weight a per patient\nz = a g + (1 - a) x", TINT, edge=BLUE)
    box(ax, 0.2, 0.3, 3.5, 0.85, "Linear classifier")
    box(ax, 4.3, 0.3, 3.5, 0.85, "Calibrated\n10-year CHD risk")
    arrow(ax, (1.95, 4.95), (1.95, 4.3))
    arrow(ax, (6.05, 4.95), (6.05, 4.3))
    arrow(ax, (4.5, 4.95), (3.4, 4.3))
    arrow(ax, (1.95, 3.35), (1.95, 2.7))
    arrow(ax, (6.05, 3.35), (6.05, 2.7))
    ax.text(2.1, 3.02, "g", fontsize=16, va="center", style="italic")
    ax.text(6.2, 3.02, "x", fontsize=16, va="center", style="italic")
    arrow(ax, (1.95, 1.75), (1.95, 1.15))
    arrow(ax, (3.7, 0.72), (4.3, 0.72))
    save(fig, out, "architecture")


def evaluation(out):
    fig, ax = canvas()
    ax.text(0.2, 5.62, "Outer 5 folds, repeated 5 times", fontsize=17, weight="bold", va="center")
    for i in range(5):
        test = i == 4
        box(ax, 0.2 + i * 1.52, 4.6, 1.52, 0.7, "Test" if test else "Train", BLUE if test else PLAIN)
        if test:
            ax.texts[-1].set_color("white")
    ax.text(0.2, 3.62, "Inner 5 folds, outer-training patients only", fontsize=17, weight="bold", va="center")
    for i in range(5):
        box(ax, 0.2 + i * 1.216, 2.6, 1.216, 0.7, "Valid." if i == 1 else "Train", TINT if i == 1 else PLAIN)
    arrow(ax, (3.24, 4.6), (3.24, 3.87))
    box(ax, 0.2, 0.3, 3.7, 1.55, "Choose and FREEZE\nsettings, epochs,\ncalibration, thresholds")
    box(ax, 4.5, 0.3, 3.3, 1.55, "Refit on all outer\ntraining patients,\nscore test once")
    arrow(ax, (2.05, 2.6), (2.05, 1.85))
    arrow(ax, (3.9, 1.07), (4.5, 1.07))
    arrow(ax, (7.04, 4.6), (7.04, 1.85), BLUE)
    save(fig, out, "nested_evaluation")


def graph(out):
    fig, ax = canvas()
    train = {"A": (1.3, 4.6), "B": (3.6, 5.1), "C": (2.6, 3.3), "D": (0.9, 2.2), "E": (3.9, 1.7)}
    # (sender, receiver): every patient receives from exactly two training patients
    links = [("B", "A"), ("C", "A"), ("A", "B"), ("C", "B"), ("A", "C"), ("E", "C"), ("C", "D"), ("E", "D"),
             ("C", "E"), ("D", "E")]
    held = {"P": (6.8, 4.5), "Q": (6.8, 2.0)}
    pos = {**train, **held}

    def link(a, b, color):
        (x0, y0), (x1, y1) = pos[a], pos[b]
        d = ((x1 - x0) ** 2 + (y1 - y0) ** 2) ** 0.5
        ux, uy = (x1 - x0) / d, (y1 - y0) / d
        px, py = -uy * 0.08, ux * 0.08   # separates the two directions of a pair
        arrow(ax, (x0 + 0.36 * ux + px, y0 + 0.36 * uy + py), (x1 - 0.36 * ux + px, y1 - 0.36 * uy + py), color)

    for a, b in links:
        link(a, b, MUTED)
    for a, b in [("B", "P"), ("C", "P"), ("C", "Q"), ("E", "Q")]:
        link(a, b, BLUE)
    for n, (x, y) in pos.items():
        ax.add_patch(plt.Circle((x, y), 0.34, fc=BLUE if n in held else TINT, ec=MUTED, lw=1.5, zorder=3))
        ax.text(x, y, n, ha="center", va="center", fontsize=17, zorder=4, color="white" if n in held else INK)
    ax.plot([5.4, 5.4], [1.1, 5.75], color=MUTED, lw=1.3, ls="--")
    ax.text(2.6, 5.75, "Training patients", ha="center", fontsize=17, weight="bold", va="center")
    ax.text(6.75, 5.75, "Held-out", ha="center", fontsize=17, weight="bold", va="center")
    ax.text(4, 0.6, "Arrows show who sends information (k = 2 shown).\nHeld-out patients only receive; P and Q never connect.",
            ha="center", va="center", fontsize=15.5, linespacing=1.4)
    save(fig, out, "graph_inference")


ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
a = ap.parse_args()
for draw in (architecture, evaluation, graph):
    draw(a.out)
