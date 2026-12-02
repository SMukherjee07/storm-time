"""Error-vs-horizon figures: dev out-of-fold (always) and held-out test (if results/test/test_preds.npz exists).  python tools/make_perf_figs.py
figures/perf_dev_rmse.png, figures/perf_test_rmse.png (left: all hours, right: storm hours <= -50 nT; shaded = 95% month-cluster CI of the stack)."""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "tools"))
from stormtime import oof

NAMES = {"persistence": "persistence", "stack": "stack (ensemble)", "tcn:tcn": "TCN", "lstm:lstm": "LSTM", "mlp:mlp": "MLP", "ude:coupled": "physics (coupled)", "ude_hybrid:coupled": "physics + residual"}
STYLE = {"persistence": dict(color="k", ls=":"), "stack": dict(color="C3", lw=2.4)}


def plot_rmse(P, obs, mid, path, title, oracle=None, B=200):
    fig, axs = plt.subplots(1, 2, figsize=(11, 3.9), sharex=True)
    hs = np.arange(1, oof.H + 1)
    show = [k for k in NAMES if k in P]
    bs = {m: oof.boot({k: P[k] for k in ("stack",) if k in P}, obs, mid, B=B, storm=m) for m in (False, True)} if "stack" in P else {}
    for ax, storm in zip(axs, (False, True)):
        for k in show:
            ax.plot(hs, oof.rmse(P[k], obs, storm), label=NAMES[k], **STYLE.get(k, {}))
        if oracle is not None:
            ax.plot(hs, oof.rmse(oracle, obs, storm), color="gray", ls="--", label="physics, true future driver (diagnostic)")
        if "stack" in bs[storm]:
            lo, hi = np.percentile(bs[storm]["stack"], [2.5, 97.5], 0); ax.fill_between(hs, lo, hi, color="C3", alpha=.15)
        ax.set_xlabel("forecast lead (hours)"); ax.set_ylabel("RMSE (nT)"); ax.set_title("storm hours only (Dst <= -50 nT)" if storm else "all hours", fontsize=10); ax.grid(alpha=.25)
    axs[0].legend(fontsize=7)
    fig.suptitle(title, fontsize=10); fig.tight_layout(); fig.savefig(path, dpi=200); plt.close(fig)


if __name__ == "__main__":
    (ROOT / "figures").mkdir(exist_ok=True)
    d = oof.build(ROOT)
    plot_rmse(d["P"], d["obs"], d["mid"], ROOT / "figures" / "perf_dev_rmse.png", "Development (blocked cross-validation, 1995-2020): forecast error by lead time", oracle=d["P"].get("ude:ude_oracle"))
    print("wrote figures/perf_dev_rmse.png")
    tp = ROOT / "results" / "test" / "test_preds.npz"
    if tp.exists():
        import evaluate_test as E
        z = np.load(tp); m = (z["year"] >= 2021) & (z["year"] <= 2025)
        P = {k[2:].replace("__", ":"): z[k][m] for k in z.files if k.startswith("p_")}
        P["persistence"] = np.repeat(z["dst0"][m][:, None], oof.H, 1)
        P["stack"] = E.stack_pred(P, json.loads((ROOT / "results" / "stack_weights.json").read_text()))
        plot_rmse(P, z["obs"][m], z["mid"][m], ROOT / "figures" / "perf_test_rmse.png", "Held-out test (2021-2025, single run): forecast error by lead time", oracle=P.get("ude:ude_oracle"))
        print("wrote figures/perf_test_rmse.png")
