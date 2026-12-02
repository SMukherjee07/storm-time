"""Forecast-vs-reality figure for the deepest storm in the held-out test period (stack forecasts made 3, 6 and 12 h ahead).
Reads the SAVED test predictions only.  python tools/make_storm_replay.py  ->  figures/storm_replay_test.png"""
import json, os, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(os.environ.get("STORM_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src")); sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from stormtime import oof, onset
import evaluate_test as E

z = np.load(ROOT / "results" / "test" / "test_preds.npz")
m = (z["year"] >= 2021) & (z["year"] <= 2025)
P = {k[2:].replace("__", ":"): z[k][m] for k in z.files if k.startswith("p_")}
idx, obs, mid, d0 = z["idx"][m], z["obs"][m], z["mid"][m], z["dst0"][m]
P["persistence"] = np.repeat(d0[:, None], oof.H, 1)
S = E.stack_pred(P, json.loads((ROOT / "results" / "stack_weights.json").read_text()))
u, v = onset.rebuild_series(idx, obs)
tp = int(u[np.nanargmin(v)])
j = int(np.argmin(np.abs(idx - tp))); yr, mo = (int(mid[j]) - 1) // 12, (int(mid[j]) - 1) % 12 + 1
lo, hi = tp - 72, tp + 48
sel = (u >= lo) & (u <= hi)
fig, ax = plt.subplots(figsize=(10, 4.4))
ax.plot(u[sel] - tp, v[sel], "k", lw=2.2, label="observed Dst")
for h, c in ((3, "C2"), (6, "C0"), (12, "C3")):
    T = idx + h; w = (T >= lo) & (T <= hi)
    o = np.argsort(T[w]); ax.plot((T[w] - tp)[o], S[w, h - 1][o], c, lw=1.6, label=f"forecast made {h} h earlier")
ax.axhline(-50, color="gray", ls=":", lw=.8); ax.axhline(-100, color="gray", ls=":", lw=.8)
ax.set_xlabel("hours relative to the storm peak"); ax.set_ylabel("Dst (nT)")
ax.set_title(f"Deepest storm of the held-out test years ({yr}-{mo:02d}, minimum {np.nanmin(v):.0f} nT): forecasts vs reality", fontsize=10)
ax.legend(fontsize=8); ax.grid(alpha=.25); fig.tight_layout()
(ROOT / "figures").mkdir(exist_ok=True); fig.savefig(ROOT / "figures" / "storm_replay_test.png", dpi=200)
print(f"wrote figures/storm_replay_test.png  (peak {np.nanmin(v):.0f} nT in {yr}-{mo:02d})")
