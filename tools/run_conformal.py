"""ACI conformal (Mondrian by predicted class) on the stack's dev OOF stream; saves frozen state for the test run.  python tools/run_conformal.py"""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from stormtime import oof, conformal as cf, provenance as prov

ALPHA = 0.1
d = oof.build(ROOT)
pred, obs, idx, mid = d["P"]["stack"], d["obs"], d["idx"], d["mid"]
g, s = cf.select_gamma(pred, obs, idx, alpha=ALPHA)
print(f"gamma selected on dev OOF: {g} (mean |class coverage - {1 - ALPHA:.2f}| = {s:.4f})")
res, states, runs = {}, {}, {}
for h in range(1, 13):
    r = cf.run_aci(pred[:, h - 1], obs[:, h - 1], idx, h, ALPHA, g)
    runs[h] = r
    states[str(h)] = r["state"]
    res[str(h)] = cf.coverage(pred[:, h - 1], obs[:, h - 1], r["q"], r["valid"], mid)
print(f"\ntarget coverage {1 - ALPHA:.2f}; cov [95% CI] / mean width (nT)")
for h in (1, 3, 6, 12):
    print(f"h={h:2d}: " + " | ".join(f"{k}: {v['cov']:.3f} [{v['lo']:.3f},{v['hi']:.3f}] w={v['width']:.1f}" for k, v in res[str(h)].items() if k in ("all", "storm", "pred_class0", "pred_class2", "pred_class3")))
(ROOT / "results").mkdir(exist_ok=True)
(ROOT / "results" / "conformal_oof.json").write_text(json.dumps(dict(alpha=ALPHA, gamma=g, coverage=res, stamp=prov.stamp(ROOT)), indent=1, default=float))
(ROOT / "results" / "conformal_state.json").write_text(json.dumps(dict(alpha=ALPHA, gamma=g, states=states, note="frozen after the dev OOF stream; test stream continues from it"), default=float))
# figure: deepest storm in dev OOF, h=6 intervals
h = 6; r = runs[h]; i0 = int(np.argmin(obs[:, h - 1])); w = np.arange(max(0, i0 - 120), min(len(obs), i0 + 120))
w = w[np.argsort(idx[w])]
fig, ax = plt.subplots(figsize=(9, 3.6))
t = idx[w] + h
ax.fill_between(t, pred[w, h - 1] - r["q"][w], pred[w, h - 1] + r["q"][w], alpha=.25, label=f"{int((1 - ALPHA) * 100)}% ACI interval")
ax.plot(t, obs[w, h - 1], "k", lw=1, label="observed Dst"); ax.plot(t, pred[w, h - 1], "C3", lw=1, label="stack forecast (6 h ahead)")
ax.set_xlabel("hour index (dev pool)"); ax.set_ylabel("Dst (nT)"); ax.legend(fontsize=8); fig.tight_layout()
(ROOT / "figures").mkdir(exist_ok=True); fig.savefig(ROOT / "figures" / "conformal_storm_h6.png", dpi=200); plt.close(fig)
print("\nsaved results/conformal_oof.json, results/conformal_state.json, figures/conformal_storm_h6.png")
