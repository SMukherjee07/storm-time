"""Leave-fold-out stacking of the learned forecasters (protocol A1.3). Run after the CV runs:  python tools/stack.py"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from stormtime import oof, provenance as prov

d = oof.build(ROOT)
P, obs, mid = d["P"], d["obs"], d["mid"]
names = d["stack_names"]
print("stack inputs:", names)
learned = [k for k in P if k.endswith(oof.LEARNED)]
best = min(learned, key=lambda k: oof.rmse(P[k], obs, True)[[2, 5, 11]].mean())          # best single by mean storm RMSE at h=3,6,12
show = ["persistence", best, "avg_learned", "stack_unweighted", "stack"]
rows = []
for k in show:
    r, rs = oof.rmse(P[k], obs), oof.rmse(P[k], obs, True)
    rows.append(dict(model=k, **{f"rmse_h{h}": r[h - 1] for h in (1, 3, 6, 12)}, **{f"storm_h{h}": rs[h - 1] for h in (1, 3, 6, 12)}))
print(pd.DataFrame(rows).set_index("model").round(3).to_string())
b_all, b_st = oof.boot({k: P[k] for k in (best, "stack", "avg_learned")}, obs, mid), oof.boot({k: P[k] for k in (best, "stack", "avg_learned")}, obs, mid, storm=True)
ci = lambda a, b, h: np.percentile(a[:, h - 1] - b[:, h - 1], [2.5, 97.5])
print(f"\nRMSE(best single) - RMSE(stack)  [95% month-cluster CI]  (best single = {best}); positive => stack better")
for h in (1, 3, 6, 12):
    pt, ps = oof.rmse(P[best], obs)[h - 1] - oof.rmse(P["stack"], obs)[h - 1], oof.rmse(P[best], obs, True)[h - 1] - oof.rmse(P["stack"], obs, True)[h - 1]
    print(f"  h={h:2d}: all {pt:+.3f} [{ci(b_all[best], b_all['stack'], h)[0]:+.3f},{ci(b_all[best], b_all['stack'], h)[1]:+.3f}]   storm {ps:+.3f} [{ci(b_st[best], b_st['stack'], h)[0]:+.3f},{ci(b_st[best], b_st['stack'], h)[1]:+.3f}]")
print("\nmean stack weights (storm-weighted NNLS):")
print(pd.DataFrame(d["stack_w"][[0, 2, 5, 11]], index=["h=1", "h=3", "h=6", "h=12"], columns=names).round(2).to_string())
(ROOT / "results").mkdir(exist_ok=True)
(ROOT / "results" / "stack_weights.json").write_text(json.dumps(dict(names=names, weights_final_per_h=d["stack_w_final"].tolist(), stamp=prov.stamp(ROOT)), indent=2))
pd.DataFrame(rows).to_csv(ROOT / "results" / "stack_summary.csv", index=False)
print("\nsaved results/stack_weights.json (final weights fit on all dev OOF; used for the one-shot test) and stack_summary.csv")
