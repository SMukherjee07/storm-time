"""Onset-conditioned event metrics + peak depth/timing on dev OOF.  python tools/event_metrics_onset.py"""
import sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from stormtime import oof, onset

d = oof.build(ROOT)
P, obs, dst0, mid, idx = d["P"], d["obs"], d["dst0"], d["mid"], d["idx"]
skip = ("ude_oracle", "ude_frozen", "ude_damped", "ude_zero")
M = {k: P[k] for k in ["persistence", "stack"] + sorted(P) if k in P and not k.endswith(skip) and k not in ("avg_learned", "stack_unweighted")}
pd.set_option("display.width", 220)
T = onset.onset_table(M, obs, dst0, mid)
T.to_csv(ROOT / "results" / "onset_metrics.csv", index=False)
for thr in (-50, -100):
    for dfn in ("exact", "window"):
        s = T[(T.thr == thr) & (T.defn == dfn)]
        print(f"\n=== ONSET (origins with Dst>{thr}) | {dfn} | n_origins={s.n_origins.iloc[0]:,}; observed events per h: {s[s.model=='persistence'].set_index('h').n_obs_events.to_dict()}")
        for m in ("TSS", "POD", "FAR"):
            print(m); print(s.pivot(index="model", columns="h", values=m).round(3).to_string())
        st = s[(s.model == "stack")]
        print("stack TSS [95% CI]:", {int(r.h): f"{r.TSS:.3f} [{r.TSS_lo:.3f},{r.TSS_hi:.3f}]" for r in st.itertuples()})
PK = pd.concat([onset.peak_table(M, obs, dst0, idx, thr) for thr in (-50, -100)])
PK.to_csv(ROOT / "results" / "peak_metrics.csv", index=False)
print("\n=== PEAK depth/timing (origins not in storm, storm within next 12 h) ===")
print(PK[PK.model.isin(["persistence", "stack"] + [k for k in M if k.endswith((":tcn", ":coupled"))])].round(2).to_string(index=False))
print("\nsaved results/onset_metrics.csv, results/peak_metrics.csv")
