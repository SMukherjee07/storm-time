"""Extreme-storm experiment (H2/H4): train with ALL events <= -150 nT (+-72 h and every window that touches them) removed,
evaluate on exactly those events (origins within +-72 h of each event minimum).  python tools/run_extreme.py --models tcn,ude,ude_hybrid --seeds 0,1,2
Penalty = RMSE(held-out-extreme model) - RMSE(blocked-CV OOF model) on the SAME rows: how much each family loses when it has never seen an extreme."""
import argparse, json, sys, types
from pathlib import Path
import numpy as np, pandas as pd, torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "tools"))
import run_cv
from stormtime import provenance as prov, oof
from stormtime.nn import data as D, train as T

CFG = dict(tcn=dict(model="tcn"), lstm=dict(model="lstm"), mlp=dict(model="mlp"), ude=dict(model="ude"), ude_hybrid=dict(model="ude", resid=True),
           ude_lintail=dict(model="ude", tail="linear"))
p = argparse.ArgumentParser()
p.add_argument("--models", default="tcn,ude,ude_hybrid"); p.add_argument("--seeds", default="0,1,2"); p.add_argument("--thr", type=float, default=-150)
p.add_argument("--epochs", type=int, default=None); p.add_argument("--spe", type=int, default=60000); p.add_argument("--fast", action="store_true")
p.add_argument("--stride", type=int, default=2)
a0 = p.parse_args()

dev_ = D.Dev(ROOT)
print("test lock:", dev_.lock_status)
ev = np.nonzero(dev_.dst <= a0.thr)[0]
grp = np.cumsum(np.r_[True, np.diff(ev) > 24])
tmin = np.array([ev[grp == g][np.argmin(dev_.dst[ev[grp == g]])] for g in np.unique(grp)])
print(f"{len(tmin)} events <= {a0.thr} nT; years: {sorted(set(dev_.year[tmin].tolist()))}; deepest {dev_.dst[tmin].min():.0f}")
ok = dev_.phys_ok_o
ev_rows, ev_id = [], []
for k, t in enumerate(tmin):
    o = dev_.origins[(dev_.origins >= t - 72) & (dev_.origins <= t + 72)]
    o = o[ok[dev_.opos[o]]]
    ev_rows.append(o); ev_id.append(np.full(len(o), k))
ev_idx, ev_id = np.concatenate(ev_rows), np.concatenate(ev_id)
Z = np.zeros(dev_.n, bool)
for t in tmin:
    Z[max(t - 72 - (D.L - 1), 0):min(t + 72 + D.H + 1, dev_.n)] = True
_, tr_ok = dev_.split_mask(Z)
print(f"eval rows {len(ev_idx):,} | train origins {len(tr_ok):,} (removed {len(dev_.origins) - len(tr_ok):,} touching the events)")
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
obs = dev_.dst[ev_idx[:, None] + np.arange(1, D.H + 1)[None, :]]
dst0 = dev_.dst[ev_idx]
tens = D.Tensors(dev_, tr_ok, dev)
log = print
R = {"persistence": np.repeat(dst0[:, None], D.H, 1)}
for name in a0.models.split(","):
    cfg = dict(model="tcn", stride=a0.stride, bs=512, lr=2e-3, resid=False, no_tau=False, tail="free", fast=a0.fast)
    cfg.update(CFG[name])
    a = types.SimpleNamespace(**cfg)
    ep = 1 if a0.fast else (a0.epochs or dict(mlp=15, tcn=15, lstm=10, ude=25)[a.model])
    preds = {}
    for seed in [int(s) for s in a0.seeds.split(",")]:
        tr_in, va_in, iv = D.inner_split(dev_, tr_ok, seed)
        res, meta = run_cv.fit_predict(a, dev_, tens, tr_in, va_in, ev_idx, seed, dev, ep, 4096 if a0.fast else a0.spe, log)
        for k, v in res.items():
            preds.setdefault(k, []).append(v)
    for k, v in preds.items():
        R[k if a.model != "ude" else f"{name}:{k}"] = np.mean(v, 0)
np.savez_compressed(ROOT / "results" / "extreme_holdout.npz", idx=ev_idx, ev=ev_id, obs=obs, **{f"p_{k}": v for k, v in R.items()})

# ---------------------------------------------------------------- metrics
cl_ids = ev_id
Wb = np.random.default_rng(0).multinomial(len(tmin), np.full(len(tmin), 1 / len(tmin)), size=2000).astype(float)
def sse_by_event(pred, m):                           # per-event squared-error sums and counts for target mask m, per horizon
    e2 = np.where(m, (pred - obs) ** 2, 0)
    return (np.stack([np.bincount(cl_ids, e2[:, h], len(tmin)) for h in range(D.H)], 1),
            np.stack([np.bincount(cl_ids, m[:, h].astype(float), len(tmin)) for h in range(D.H)], 1))
def rm(pred, m):
    n_, d_ = sse_by_event(pred, m); return np.sqrt(n_.sum(0) / np.maximum(d_.sum(0), 1))
def boot_diff(pa, pb, m):
    na, da = sse_by_event(pa, m); nb, db = sse_by_event(pb, m)
    ra, rb = np.sqrt((Wb @ na) / np.maximum(Wb @ da, 1)), np.sqrt((Wb @ nb) / np.maximum(Wb @ db, 1))
    return np.percentile(ra - rb, [2.5, 97.5], 0)
m_deep, m_all = obs <= -100, np.ones_like(obs, bool)
HS = (1, 3, 6, 12)
rows = [dict(model=k, **{f"all_h{h}": rm(v, m_all)[h - 1] for h in HS}, **{f"deep_h{h}": rm(v, m_deep)[h - 1] for h in HS}) for k, v in R.items()]
tab = pd.DataFrame(rows).set_index("model").round(2)
print(f"\nHeld-out-extreme RMSE (nT); 'deep' = targets <= -100 nT; {len(tmin)} events, {len(ev_idx):,} origins\n", tab.to_string())
# peak depth error per horizon: min over the event window of forecast vs observed
pk = {}
for k, v in R.items():
    e = []
    for g in range(len(tmin)):
        m = ev_id == g
        e.append(v[m].min(0) - obs[m].min(0))
    pk[k] = np.array(e)
print("\nMedian peak-depth error (forecast min - observed min, nT; negative = under-forecast depth) at h=3,6,12:")
for k in R: print(f"  {k:24s}", np.round(np.median(pk[k][:, [2, 5, 11]], 0), 1).tolist())
# H2 contrasts (paired event-cluster bootstrap): positive => second is better
bb = [k for k in R if k in ("tcn", "lstm", "mlp")]
ph = [k for k in R if k.endswith(("coupled",))]
print("\nH2: RMSE(black box) - RMSE(physics-coupled) on deep targets [95% event-cluster CI]")
for b_ in bb:
    for q in ph:
        pt, ci = rm(R[b_], m_deep) - rm(R[q], m_deep), boot_diff(R[b_], R[q], m_deep)
        print(f"  {b_} - {q}: " + "  ".join(f"h{h}: {pt[h-1]:+.1f} [{ci[0][h-1]:+.1f},{ci[1][h-1]:+.1f}]" for h in (3, 6, 12)))
# extrapolation penalty vs blocked-CV OOF on the same rows
try:
    d = oof.load_oof(ROOT)
    pos = {int(i): n for n, i in enumerate(d["idx"])}
    sel = np.array([pos.get(int(i), -1) for i in ev_idx])
    keep = sel >= 0
    print(f"\nExtrapolation penalty = RMSE(held-out extremes) - RMSE(blocked-CV OOF), same rows (deep targets), rows matched: {keep.sum():,}/{len(ev_idx):,}")
    for k in R:
        key = {"tcn": "tcn:tcn", "ude:coupled": "ude:coupled", "ude_hybrid:coupled": "ude_hybrid:coupled", "lstm": "lstm:lstm", "mlp": "mlp:mlp"}.get(k, k)
        if key in d["P"] and keep.any():
            o_ = d["P"][key][sel[keep]]
            mm = obs[keep] <= -100
            r_cv = np.sqrt(np.where(mm, (o_ - obs[keep]) ** 2, 0).sum(0) / np.maximum(mm.sum(0), 1))
            r_ho = np.sqrt(np.where(mm, (R[k][keep] - obs[keep]) ** 2, 0).sum(0) / np.maximum(mm.sum(0), 1))
            print(f"  {k:22s}", {f"h{h}": f"{r_ho[h-1]:.1f} vs {r_cv[h-1]:.1f} ({r_ho[h-1]-r_cv[h-1]:+.1f})" for h in (3, 6, 12)})
except Exception as e:
    print("(penalty comparison skipped:", e, ")")
tab.to_csv(ROOT / "results" / "extreme_holdout.csv")
(ROOT / "results" / "extreme_holdout.json").write_text(json.dumps(dict(n_events=len(tmin), event_years=dev_.year[tmin].tolist(), event_min=dev_.dst[tmin].tolist(),
                                                                       stamp=prov.stamp(ROOT, [dev_.data_file], extra=dict(args=vars(a0)))), indent=2, default=float))
print("\nsaved results/extreme_holdout.{npz,csv,json}")
