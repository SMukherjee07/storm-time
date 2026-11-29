"""Threshold-free onset comparison on dev OOF: ROC curves (window definition, origins not yet in a storm), AUC [month-cluster CI], max TSS.
Fixes the fixed-threshold unfairness between models with different biases.  python tools/onset_sweep.py"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from stormtime import oof, onset

d = oof.build(ROOT)
P, obs, dst0, mid = d["P"], d["obs"], d["dst0"], d["mid"]
skip = ("ude_oracle", "ude_frozen", "ude_damped", "ude_zero")
M = {k: P[k] for k in ["stack"] + sorted(P) if k in P and k != "persistence" and not k.endswith(skip) and k not in ("avg_learned", "stack_unweighted")}
rows = []
fig, axs = plt.subplots(2, 3, figsize=(11, 6.6))
for r, thr in enumerate((-50, -100)):
    for c, h in enumerate((3, 6, 12)):
        ax = axs[r, c]
        for k, p in M.items():
            R = onset.roc_curve(p, obs, dst0, mid, thr, h, B=100)
            rows.append(dict(thr=thr, h=h, model=k, AUC=R["auc"], AUC_lo=R["auc_lo"], AUC_hi=R["auc_hi"], TSS_max=R["tss_max"], offset_at_max=R["offset_at_max"], n_events=R["n_events"]))
            ax.plot(R["pofd"], R["pod"], lw=2 if k == "stack" else 1, label=k.replace("ude_hybrid:coupled", "hybrid").replace("ude:coupled", "physics coupled").replace(":tcn", "").replace(":lstm", "").replace(":mlp", ""))
        ax.plot([0, 1], [0, 1], "k:", lw=.8); ax.set_title(f"onset <= {thr} nT within {h} h", fontsize=9); ax.set_xlabel("false alarm rate (POFD)", fontsize=8); ax.set_ylabel("detection rate (POD)", fontsize=8)
        if r == 0 and c == 0:
            ax.legend(fontsize=6.5)
fig.suptitle("Onset forecasting from non-storm origins: ROC (dev out-of-fold); persistence = diagonal by construction", fontsize=10); fig.tight_layout()
(ROOT / "figures").mkdir(exist_ok=True); fig.savefig(ROOT / "figures" / "onset_roc.png", dpi=200); plt.close(fig)
T = pd.DataFrame(rows); T.to_csv(ROOT / "results" / "onset_roc.csv", index=False)
pd.set_option("display.width", 200)
for thr in (-50, -100):
    print(f"\nAUC (thr {thr}) h=3/6/12 and TSS_max:")
    print(T[T.thr == thr].pivot(index="model", columns="h", values="AUC").round(3).to_string())
    print(T[T.thr == thr].pivot(index="model", columns="h", values="TSS_max").round(3).to_string())
print("\nsaved figures/onset_roc.png, results/onset_roc.csv")
