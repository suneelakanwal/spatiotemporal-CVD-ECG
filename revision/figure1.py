"""Figure 1 (architecture) as vector EPS/PDF, same layout and aspect ratio as the submitted figure.
Corrected: block D holds the output layer only (no extra Bi-LSTM); block C shows the scalars and the two FC layers."""
import sys, logging
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Ellipse, Rectangle
plt.rcParams.update({"font.family": "DejaVu Sans", "font.weight": "bold", "ps.fonttype": 42, "pdf.fonttype": 42, "mathtext.default": "regular"})
W, H = 1414, 1623
fig = plt.figure(figsize=(7, 7 * H / W)); ax = fig.add_axes([0, 0, 1, 1]); ax.set(xlim=(0, W), ylim=(H, 0)); ax.axis("off")


def box(x0, y0, x1, y1, txt="", fc="white", ec="black", fs=11, lw=1.6, rot=0, round_=0):
    p = FancyBboxPatch((x0, y0), x1 - x0, y1 - y0, boxstyle=f"round,pad=0,rounding_size={round_}" if round_ else "square,pad=0", fc=fc, ec=ec, lw=lw); ax.add_patch(p)
    if txt: ax.text((x0 + x1) / 2, (y0 + y1) / 2, txt, ha="center", va="center", fontsize=fs * .86, rotation=rot, linespacing=1.35)
    return p


def T(x, y, s, fs=10, **k): ax.text(x, y, s, ha="center", va="center", fontsize=fs * .9, **k)
def A(a, b, lw=2.4, st="-|>", c="black", cs="arc3", ls="-", ms=16): ax.annotate("", b, a, arrowprops=dict(arrowstyle=st, lw=lw, color=c, connectionstyle=cs, ls=ls, mutation_scale=ms, shrinkA=0, shrinkB=0))
def panel(x0, y0, x1, y1): ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, lw=3, ls=(0, (1.2, 1.2))))


for s, x, y in (("A", 430, 178), ("B", 1055, 40), ("C", 374, 1062), ("D", 1090, 1068)): T(x, y, s, 14)
# A
panel(204, 221, 641, 764); box(232, 262, 612, 327, "Data Preprocessing", "#5B9DFF", fs=12.5)
box(236, 369, 606, 570, "Missing-Data Handling\nClass Balancing\nSignal Filtering\nSegmentation\nNormalization", "#99D9FF", "#1E7FFF", 10)
for i in range(3):
    for j in range(2): box(366 + 45 * i, 590 + 49 * j, 400 + 45 * i, 628 + 49 * j, fc="#C2E7FF", ec="#1E7FFF", lw=1)
T(430, 712, "Sliding Window", 10); T(52, 462, "Input", 11.5); A((104, 463), (200, 463)); A((643, 471), (737, 471))
# B
panel(741, 83, 1371, 908); ax.plot([741, 1371], [534, 534], c="k", lw=1.6)
box(785, 121, 1330, 187, "Graph Learning + GAT Layers", "#BDEBAA", "#4CAF27", 12); box(785, 238, 985, 283, "GAT Layers", "#4FA82A", "#2B6B12", 10.5)
box(766, 327, 868, 383, "GAT$_1$", "#E3FFC4", "#2B6B12", 11); box(888, 327, 990, 383, "GAT$_2$", "#E3FFC4", "#2B6B12", 11)
A((885, 284), (818, 325), 1.1, "->", ms=10); A((885, 284), (939, 325), 1.1, "->", ms=10)
T(817, 410, "4 × 64", 9); T(939, 410, "1 × 16", 9); T(873, 470, "ELU, LeakyReLU", 9.5); A((991, 355), (1046, 355), 1.1, "->", ls=":", ms=10); T(1198, 238, "GAT attention", 10.5)
box(1047, 267, 1348, 507)
N = [(1156, 303, "#1E7FFF"), (1263, 318, "#BDEBAA"), (1312, 363, "#FFBE94"), (1203, 363, "white"), (1263, 400, "#EBC8F7"), (1087, 375, "#99D9FF"), (1145, 428, "#FFDD55"), (1213, 472, "#C3CCFF")]
for a, b in ((0, 1), (0, 3), (1, 2), (2, 4), (3, 4), (3, 5), (5, 6), (6, 7)): ax.plot([N[a][0], N[b][0]], [N[a][1], N[b][1]], c="k", lw=1.1, zorder=1)
for x, y, c in N: ax.add_patch(Ellipse((x, y), 33, 29, fc=c, ec="k", lw=1.1, zorder=2))
T(1187, 398, "$h_i$", 10.5); T(1065, 345, "$h_j$", 10.5); A((1098, 353), (1178, 343), 1.3, "->", "#D00000", ms=10); T(1140, 330, r"$\alpha_{ij}$", 10.5, color="#D00000")
box(800, 562, 1315, 631, "Temporal Attention + Bi-LSTM", "#FFBE78", "#5A2006", 12)
box(905, 676, 1205, 730, "Temporal Attention", "#D9D9D9", "#555555", 10.5); T(1288, 772, "Dropout 0.3", 9)
for i, x in enumerate((901, 1055, 1209)):
    box(x - 67, 803, x + 67, 852, f"Bi-LSTM$_{i + 1}$", "#D9D9D9", "#555555", 9.5)
    if i < 2: A((x + 67, 828), (x + 87, 828), 1.1, "->", ms=8)
ax.plot([1209, 1209, 1055], [803, 770, 770], c="k", lw=1.1); A((1055, 770), (1055, 731), 1.1, "->", ms=10)
ax.plot([1056, 1056], [912, 970], c="k", lw=2.4); ax.plot([480, 1016], [1011, 1011], c="k", lw=2.4)
ax.add_patch(matplotlib.patches.Arc((1016, 970), 80, 82, theta1=0, theta2=90, lw=2.4)); ax.add_patch(matplotlib.patches.Arc((480, 1052), 80, 82, theta1=180, theta2=270, lw=2.4)); A((440, 1050), (440, 1109))
# C
panel(37, 1113, 688, 1573); box(182, 1147, 518, 1219, "Feature Fusion", "#FFDD55", fs=12.5)
box(75, 1264, 305, 1366, "Spatial\nvector $z$", "#D3FF93", fs=10.5, round_=48); box(75, 1411, 305, 1513, "Temporal\nvector $c$", "#EBC8F7", fs=10.5, round_=48)
T(352, 1294, r"$\gamma$", 14); T(352, 1484, r"$\delta$", 14); A((306, 1315), (411, 1374), 1.3, "->", ms=11); A((306, 1462), (411, 1404), 1.3, "->", ms=11)
ax.add_patch(Ellipse((538, 1389), 250, 170, fc="#FFD699", ec="k", lw=1.6)); T(538, 1389, "[$\\gamma z\\,\\Vert\\,\\delta c$]\nFC 128\nFC 64, ReLU", 10.5, linespacing=1.4); A((690, 1351), (780, 1351))
# D
panel(785, 1125, 1371, 1564); box(909, 1162, 1245, 1234, "Classification", "#C5FBE8", fs=12.5)
box(812, 1360, 892, 1440, "$F$", "#C5FBE8", "#5B9DFF", 12); box(1010, 1315, 1075, 1485, "Linear", "#5B9DFF", fs=11, rot=90, round_=8); box(1262, 1360, 1342, 1440, r"$\hat{y}$", "#C5FBE8", "#5B9DFF", 12)
T(852, 1310, "fused\nfeatures", 9.5); T(1302, 1322, "output", 9.5); ax.plot([892, 1010], [1400, 1400], c="k", lw=1.2); A((1075, 1400), (1260, 1400), 1.2, "->", ms=11); T(1165, 1362, "Sigmoid /\nSoftmax", 9)
for e in ("eps", "pdf"): fig.savefig(f"{sys.argv[1]}/architecture.{e}")
fig.savefig("/tmp/architecture.png", dpi=110)
