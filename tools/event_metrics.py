"""Event/categorical metrics on pooled OOF predictions: POD/POFD/FAR/CSI/TSS at -50/-100 nT with month-cluster CIs,
TSS with a dev-tuned decision threshold, and 4-class confusion matrices (rubric: confusion matrix).  python tools/event_metrics.py"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from stormtime import oof

d = oof.build(ROOT)
P, obs, mid = d["P"], d["obs"], d["mid"]
MODELS = [k for k in ["persistence", "stack"] + sorted(P) if k in P and not k.endswith(("ude_oracle", "ude_frozen", "ude_damped", "ude_zero")) and k not in ("avg_learned", "stack_unweighted")]
MODELS = list(dict.fromkeys(MODELS))
FIG = ROOT / "figures"; FIG.mkdir(exist_ok=True)
u, cl = np.unique(mid, return_inverse=True); C = len(u)
Wb = np.random.default_rng(0).multinomial(C, np.full(C, 1 / C), size=500).astype(float)


def counts(pred_ev, obs_ev):
    h = (pred_ev & obs_ev); m = (~pred_ev & obs_ev); f = (pred_ev & ~obs_ev); n = (~pred_ev & ~obs_ev)
    return [np.bincount(cl, x.astype(float), C) for x in (h, m, f, n)]


def scores(c):
    h, m, f, n = c
    with np.errstate(all="ignore"):
        pod, pofd = h / (h + m), f / (f + n)
        return dict(POD=pod, POFD=pofd, FAR=f / (h + f), CSI=h / (h + m + f), TSS=pod - pofd)


rows = []
for thr in (-50, -100):
    for hz in (3, 6, 12):
        o = obs[:, hz - 1] <= thr
        for k in MODELS:
            p = P[k][:, hz - 1]
            c = counts(p <= thr, o); s = scores([x.sum() for x in c])
            bt = scores([Wb @ x for x in c])["TSS"]                                   # bootstrap TSS
            grid = np.arange(thr - 15, thr + 70, 2.0)                                 # decision threshold tuned on dev OOF (1 parameter)
            tt = [scores([x.sum() for x in counts(p <= g, o)])["TSS"] for g in grid]
            gb = grid[int(np.nanargmax(tt))]
            rows.append(dict(thr=thr, h=hz, model=k, POD=s["POD"], FAR=s["FAR"], CSI=s["CSI"], TSS=s["TSS"], TSS_lo=np.nanpercentile(bt, 2.5), TSS_hi=np.nanpercentile(bt, 97.5),
                             opt_cut=gb, TSS_tuned=np.nanmax(tt), n_obs_events=int(o.sum())))
T = pd.DataFrame(rows)
T.to_csv(ROOT / "results" / "event_metrics.csv", index=False)
pd.set_option("display.width", 200)
for thr in (-50, -100):
    print(f"\n=== Dst <= {thr} nT (hourly exceedance at lead h); TSS = POD - POFD; opt_cut = dev-tuned forecast threshold ===")
    print(T[T.thr == thr].pivot(index="model", columns="h", values="TSS").round(3).to_string())
    print(T[(T.thr == thr) & (T.h == 6)][["model", "POD", "FAR", "CSI", "TSS", "TSS_lo", "TSS_hi", "opt_cut", "TSS_tuned"]].round(3).to_string(index=False))

# 4-class confusion matrices
edges = [-30, -50, -100]
cls = lambda x: np.digitize(-x, [30, 50, 100])                                         # 0 quiet >-30, 1 weak, 2 moderate, 3 intense <=-100
lab = ["quiet", "weak", "moderate", "intense"]
sel = [m for m in ("persistence", "stack") + tuple(k for k in MODELS if k.endswith((":tcn", ":coupled"))) if m in P]
sel = list(dict.fromkeys(sel))[:6]
cm_out = {}
for hz in (6, 12):
    fig, axs = plt.subplots(1, len(sel), figsize=(3.4 * len(sel), 3.6))
    for ax, k in zip(np.atleast_1d(axs), sel):
        cm = np.zeros((4, 4), int)
        np.add.at(cm, (cls(obs[:, hz - 1]), cls(P[k][:, hz - 1])), 1)
        cm_out[f"{k}|h{hz}"] = cm.tolist()
        r = cm / cm.sum(1, keepdims=True)
        ax.imshow(r, cmap="Blues", vmin=0, vmax=1)
        for i in range(4):
            for j in range(4):
                ax.text(j, i, f"{cm[i, j]:,}\n{r[i, j]:.0%}", ha="center", va="center", fontsize=7, color="white" if r[i, j] > .5 else "black")
        ax.set_xticks(range(4)); ax.set_xticklabels(lab, rotation=40, fontsize=7); ax.set_yticks(range(4)); ax.set_yticklabels(lab, fontsize=7)
        ax.set_title(k.replace("ude_hybrid:", "hybrid ").replace("ude:", "physics ").replace("tcn:", ""), fontsize=8); ax.set_xlabel("forecast"); ax.set_ylabel("observed") if ax is np.atleast_1d(axs)[0] else None
    fig.suptitle(f"4-class confusion matrices, lead {hz} h (dev OOF; rows normalised)", y=1.02); fig.tight_layout()
    fig.savefig(FIG / f"confusion_h{hz}.png", dpi=200, bbox_inches="tight"); plt.close(fig)
(ROOT / "results" / "confusion_matrices.json").write_text(json.dumps(cm_out))
print("\nsaved results/event_metrics.csv, results/confusion_matrices.json, figures/confusion_h6.png, figures/confusion_h12.png")
