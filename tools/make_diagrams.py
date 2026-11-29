"""Architecture diagrams (rubric: Models/Methods) + a Sun->Earth schematic for the Introduction. No data needed.  python tools/make_diagrams.py
Writes figures/arch_{mlp,lstm,tcn,physics,coupled}.png and figures/sun_earth.png. Dimensions are read from the code constants (L=96, H=12, stride 2)."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Circle, FancyArrowPatch, Wedge

FIG = Path(__file__).resolve().parents[1] / "figures"; FIG.mkdir(exist_ok=True)
COL = dict(inp="#dbe9ff", net="#e6f4ea", phys="#fff1d6", out="#fde2e2", ctl="#ece6f7")


def box(ax, x, y, w, h, text, c, fs=8.5):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.08", fc=c, ec="#333", lw=1))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fs, wrap=True)
    return (x, y, w, h)


def arrow(ax, a, b, side="r", text=None):
    (x1, y1, w1, h1), (x2, y2, w2, h2) = a, b
    p1, p2 = ((x1 + w1, y1 + h1 / 2), (x2, y2 + h2 / 2)) if side == "r" else (((x1 + w1 / 2, y1), (x2 + w2 / 2, y2 + h2)) if side == "d" else ((x1 + w1 / 2, y1 + h1), (x2 + w2 / 2, y2)))
    ax.add_patch(FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=12, lw=1.2, color="#333"))
    if text:
        ax.text((p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2 + 0.12, text, ha="center", fontsize=7, color="#555")


def chain(name, title, items, note=None, w=1.9, h=1.0, gap=0.55):
    n = len(items)
    fig, ax = plt.subplots(figsize=(max(8, n * (w + gap) * 0.62), 3.2))
    ax.set_xlim(-0.2, n * (w + gap)); ax.set_ylim(-0.9, 1.9); ax.axis("off")
    prev = None
    for k, (t, c) in enumerate(items):
        b = box(ax, k * (w + gap), 0.3, w, h, t, COL[c])
        if prev:
            arrow(ax, prev, b)
        prev = b
    ax.text(0, 1.65, title, fontsize=11, weight="bold")
    if note:
        ax.text(0, -0.2, note, fontsize=8, color="#444", va="top")
    fig.tight_layout(); fig.savefig(FIG / f"arch_{name}.png", dpi=200); plt.close(fig)


chain("mlp", "MLP baseline", [("Input window\n96 h x 10 features\n(9 drivers + missing flag)\nflattened", "inp"), ("Linear 960 -> 512\nGELU, dropout 0.1", "net"), ("Linear 512 -> 256\nGELU, dropout 0.1", "net"), ("Linear 256 -> 12", "net"), ("Forecast Dst(i+1..i+12)\n= Dst(i) + 50 x output", "out")],
      note="Black box: no physics. Predicts the change from the latest Dst, so it starts from persistence.")
chain("lstm", "LSTM (gates written from the equations)", [("Input window\n96 h, every 2nd hour\n= 48 steps", "inp"), ("Input projection\nW_x x_t (all steps)", "net"), ("Recurrent cell x 48\ni,f,g,o = W_x x + W_h h\nc = f*c + i*g ; h = o*tanh(c)\n64 hidden units", "net"), ("Head 64 -> 64 -> 12\nGELU", "net"), ("Forecast\n= Dst(i) + 50 x output", "out")],
      note="Forget-gate bias starts at 1. Sub-sampling keeps the latest record.", w=2.3)
chain("tcn", "Temporal convolutional network (causal, dilated, residual)", [("Input window\n96 h, every 2nd hour\n= 48 steps", "inp"), ("1x1 conv -> 48 channels", "net"), ("5 residual blocks\nkernel 3, dilations 1,2,4,8,16\nGroupNorm, GELU, dropout\n(sees 126 h)", "net"), ("Last time step\n48 features", "net"), ("Head 48 -> 64 -> 12", "net"), ("Forecast\n= Dst(i) + 50 x output", "out")],
      note="Causal padding: step t never sees the future. Residual connections keep the baseline easy to learn.", w=2.1)

# physics / UDE
fig, ax = plt.subplots(figsize=(11, 4.6)); ax.set_xlim(-0.2, 11.3); ax.set_ylim(-1.2, 4.2); ax.axis("off")
ax.text(0, 3.95, "Physics-structured model: Burton ring-current equation, exact 1-hour map, learned pieces", fontsize=11, weight="bold")
a = box(ax, 0, 2.3, 2.2, 1.1, "Driver window v = V*max(-Bz,0)\nrecords i-3 .. i+12\n(true = oracle; else a forecast)", COL["inp"])
b = box(ax, 2.7, 2.3, 2.2, 1.1, "Learned kernel\nsoftmax over lags -3..+1\n-> effective driver u_k", COL["net"])
c = box(ax, 5.4, 3.0, 2.4, 0.9, "Injection Q(u) <= 0\nmonotone: -integral of softplus(MLP)", COL["net"])
d = box(ax, 5.4, 1.85, 2.4, 0.9, "Decay time tau(u)\n1.5 .. 40 h (sigmoid-bounded MLP)", COL["net"])
e = box(ax, 8.3, 2.3, 2.7, 1.1, "Exact map, every hour k:\nD*_k = a D*_{k-1} + Q tau (1-a)\na = exp(-1/tau)", COL["phys"])
arrow(ax, a, b); arrow(ax, b, c); arrow(ax, b, d); arrow(ax, c, e); arrow(ax, d, e)
s0 = box(ax, 5.4, 0.4, 2.4, 1.0, "Start: D*_i = Dst_i - 7.26 sqrt(P) + 11\n(pressure-corrected), minus offset delta", COL["inp"])
ax.add_patch(FancyArrowPatch((7.8, 1.1), (8.9, 2.3), arrowstyle="-|>", mutation_scale=12, lw=1.2, color="#333"))
o = box(ax, 8.3, -1.0, 2.7, 1.0, "Add back pressure term + delta\n-> Dst forecast, 12 hours", COL["out"])
ax.add_patch(FancyArrowPatch((10.4, 2.3), (10.4, 0.0), arrowstyle="-|>", mutation_scale=12, lw=1.2, color="#333"))
r = box(ax, 4.4, -1.0, 3.2, 1.0, "optional: neural residual head\n(last 12 h -> 64 -> 12, x10, L2-penalised)", COL["ctl"])
arrow(ax, r, o)
ax.text(0, 1.5, "Warm-started to\nO'Brien & McPherron (2000);\nevery curve is then\nlearned from data.", fontsize=8, color="#444", va="top")
fig.tight_layout(); fig.savefig(FIG / "arch_physics.png", dpi=200); plt.close(fig)

# coupled
fig, ax = plt.subplots(figsize=(11, 3.9)); ax.set_xlim(-0.2, 11.3); ax.set_ylim(-0.4, 3.9); ax.axis("off")
ax.text(0, 3.65, "Coupled model: learned driver forecaster feeding the physics core", fontsize=11, weight="bold")
x = box(ax, 0, 1.4, 2.2, 1.1, "History window\n96 h, every 2nd hour\n+ latest driver v_i", COL["inp"])
dn = box(ax, 2.7, 1.4, 2.4, 1.1, "DriverNet\nTCN encoder (32 ch)\n+ head -> v_hat(i+1..i+12)\nlog-persistence + correction", COL["net"])
ph = box(ax, 5.6, 1.4, 2.4, 1.1, "Physics core (frozen)\nkernel, Q(u), tau(u),\nexact 1-h map", COL["phys"])
ou = box(ax, 8.5, 1.4, 2.4, 1.1, "Dst forecast\n1 .. 12 h ahead", COL["out"])
arrow(ax, x, dn); arrow(ax, dn, ph); arrow(ax, ph, ou)
ax.text(0, 0.85, "Training: (A) pre-train DriverNet on future drivers (Huber on log1p v);  (B) physics frozen, fine-tune DriverNet on the Dst loss.", fontsize=8.5)
ax.text(0, 0.45, "Oracle (diagnostic) feeds the TRUE future drivers instead of DriverNet: the gap between the two is the information gap (GC).", fontsize=8.5)
ax.text(0, 0.05, "Final forecast = non-negative stack (per horizon) of MLP, LSTM, TCN, coupled, coupled+residual and persistence.", fontsize=8.5)
fig.tight_layout(); fig.savefig(FIG / "arch_coupled.png", dpi=200); plt.close(fig)

# Sun -> Earth schematic (illustrative, not to scale)
fig, ax = plt.subplots(figsize=(9, 3.6)); ax.set_xlim(0, 10); ax.set_ylim(0, 4); ax.axis("off"); ax.set_facecolor("#0b1020"); fig.patch.set_facecolor("#0b1020")
ax.add_patch(Circle((0.2, 2), 1.3, color="#ffb84d")); ax.text(0.9, 3.5, "Sun", color="#ffd9a0", fontsize=10)
for yy in (1.2, 1.7, 2.2, 2.7, 3.2):
    ax.add_patch(FancyArrowPatch((1.7, yy), (7.0, 2 + (yy - 2) * 0.5), arrowstyle="-|>", mutation_scale=10, lw=1, color="#7fb5ff", alpha=.8))
ax.text(3.4, 3.55, "solar wind: speed V, magnetic field Bz", color="#9fc7ff", fontsize=9)
ax.add_patch(Circle((8.2, 2), 0.45, color="#3f7fd6")); ax.add_patch(Wedge((8.2, 2), 1.5, 90, 270, width=0.05, color="#c58cff"))
ax.add_patch(Wedge((8.2, 2), 0.95, 0, 360, width=0.12, color="#ff8c6b", alpha=.7))
ax.text(8.2, 0.35, "Earth + ring current\n(measured by the Dst index)", color="#ffd0c4", fontsize=8.5, ha="center")
ax.text(5.0, 0.35, "illustrative sketch, not to scale", color="#8a94a8", fontsize=7.5, ha="center")
fig.savefig(FIG / "sun_earth.png", dpi=200, facecolor=fig.get_facecolor()); plt.close(fig)
print("wrote", sorted(p.name for p in FIG.glob("arch_*.png")), "sun_earth.png")
