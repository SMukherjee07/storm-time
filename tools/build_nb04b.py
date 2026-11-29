"""Writes notebooks/04b_map_diagnostics.ipynb  (run: python tools/build_nb04b.py)."""
from pathlib import Path
import nbformat as nbf

nb = nbf.v4.new_notebook(); C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip("\n")))

md(r"""
# 04b · Why does the real-data map differ from OM2000? Three falsifiable diagnostics
Notebook 04 on real OMNI showed (all train, strict pairs): (1) **Q > 0 in the $VB_s=0$ bin** ($b>0$, CI excludes 0) ⇒ the quiet-time fixed point of $D^*$ is not 0; (2) **IV τ < OLS τ** in every bin — the opposite of what attenuation by white measurement noise predicts; (3) **recovery-only τ (13.7 h, $D^*\le-20$) < bin-0 τ (15–16 h)**. Each has a mechanistic reading that changes the UDE design:

| Observation | Hypothesis | Diagnostic here | If supported, the UDE gets |
|---|---|---|---|
| $Q(0)>0$ | correction constants ($b=7.26$, $c=11$) are off for this Dst vintage ⇒ $D^*$ has a quiet-time offset $\delta$ | **A**: mean $D^*$ in quiet-driver hours; refit $Dst=b\sqrt P-c$ there | learnable $(b,c)$, re-estimated on train |
| IV < OLS | AR(1) misspecified — more than one decay timescale (two-reservoir ring current) | **B**: AR(2) in low-driving bins; roots → $\tau_{slow},\tau_{fast}$ | a 2-state latent (hidden) ring-current component |
| τ shorter at deep $D^*$ | decay depends on the state $D^*$ (nonlinear recovery) | **C**: quadratic term in $D^*_t$ at $v=0$; local $\tau(D)$ | $\tau_\theta(VB_s, D^*)$ instead of $\tau(VB_s)$ |

Estimators: OLS with month-cluster bootstrap (Gram-matrix resampling). Train 1995–2015 only; val 2016–18 as stability check; ≥ 2021 locked.
""")

code(r"""
import sys, json, warnings
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt
ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "src" / "stormtime").exists())
sys.path.insert(0, str(ROOT / "src"))
from stormtime import burton_map as bm, provenance as prov
RES, FIG = ROOT / "results", ROOT / "figures"; RES.mkdir(exist_ok=True); FIG.mkdir(exist_ok=True)
SEED, B_BOOT = 20261127, 500
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": .25, "axes.spines.top": False, "axes.spines.right": False})
pd.set_option("display.width", 200); warnings.filterwarnings("ignore", category=RuntimeWarning)

PQ = ROOT / "data" / "clean" / "omni_hourly_clean.parquet"
raw = pd.read_parquet(PQ)
def get_time(df):
    if isinstance(df.index, pd.DatetimeIndex): t = pd.Series(df.index, index=df.index)
    else:
        c = next((c for c in ("t_start", "time", "datetime", "timestamp", "date", "t") if c in df.columns), None)
        if c is None: raise KeyError(f"no time column; columns = {list(df.columns)}")
        t = pd.to_datetime(df[c])
    t = pd.to_datetime(t)
    return t.dt.tz_localize(None) if getattr(t.dt, "tz", None) is not None else t
df = raw.copy(); df["time"] = get_time(raw).to_numpy()
for c in df.select_dtypes("float32").columns: df[c] = df[c].astype("float64")
df = df.sort_values("time").reset_index(drop=True)
DST = next((c for c in ("dst", "Dst", "dst_nt") if c in df.columns), None)
if DST is None: DST = "dst_derived"; df[DST] = df["dst_star"] + bm.B_P * df["sqrt_p"] - bm.C_P
yr_all = df["time"].dt.year.to_numpy(); L = df[yr_all >= 2021]
lock = dict(hashes=dict(dst=prov.sha256_array(L[DST]), vbs=prov.sha256_array(L["vbs"]), dst_star=prov.sha256_array(L["dst_star"]), n=int(len(L))),
            span=[str(L.time.iloc[0]), str(L.time.iloc[-1])], note="rows >= 2021-01-01 LOCKED")
print("test lock:", prov.lock_or_verify(RES / "test_lock.json", lock))      # must say 'verified'
df = df[yr_all <= 2020].reset_index(drop=True); del L, raw
yr = df["time"].dt.year.to_numpy(); n = len(df)
n_tr, n_va = int((yr <= 2015).sum()), int(((yr >= 2016) & (yr <= 2018)).sum())
bounds = dict(train=(0, n_tr), val=(n_tr, n_tr + n_va))
dstar, vbs, sqrtp, dst = (df[c].to_numpy(float) for c in ("dst_star", "vbs", "sqrt_p", DST))
mc = [c for c in df.columns if c.endswith("_miss")]
imp = df[mc].fillna(0).to_numpy().astype(bool).any(1) if mc else np.zeros(n, bool)
dstar_s, vbs_s, dst_s, sqrtp_s = (np.where(imp, np.nan, a) for a in (dstar, vbs, dst, sqrtp))
mid = yr * 12 + df["time"].dt.month.to_numpy()
def clusters(t):
    u, inv = np.unique(mid[t], return_inverse=True); return inv, len(u)
""")

md(r"""
## A · Quiet-time offset of $D^*$
Quiet-driver hours: $VB_s\le0.2$ mV/m for the previous 72 h (selection uses drivers only, never $Dst$). If the correction is right, $\overline{D^*}\approx0$ there. Also refit $Dst=b\sqrt P-c$ on those hours and compare with $(7.26, 11)$. Under a constant offset $\delta$ the bin-0 regression gives $b_{reg}=(1-a)\delta$, i.e. $\delta=b_{reg}/(1-a)$ — printed as a cross-check.
""")
code(r"""
quiet = pd.Series(vbs_s).rolling(72, min_periods=72).max().to_numpy() <= 0.2
res_A = {}
for name, (lo, hi) in bounds.items():
    t = np.arange(lo, hi); t = t[quiet[t] & np.isfinite(dstar_s[t]) & np.isfinite(dst_s[t]) & np.isfinite(sqrtp_s[t])]
    cl, ncl = clusters(t); x = dstar_s[t]
    s1, sn = np.bincount(cl, x, ncl), np.bincount(cl, minlength=ncl).astype(float)
    W = np.random.default_rng(SEED).multinomial(ncl, np.full(ncl, 1 / ncl), size=B_BOOT).astype(float); mb = (W @ s1) / (W @ sn)
    X = np.column_stack([np.ones(len(t)), sqrtp_s[t]]); G, g = bm.gram_stats(X, dst_s[t], cl, ncl)
    beta, bd = bm.ols_boot(G, g, B_BOOT, SEED)
    res_A[name] = dict(n=int(len(t)), mean_Dstar=float(s1.sum() / sn.sum()), ci=np.percentile(mb, [2.5, 97.5]).tolist(), median_Dstar=float(np.median(x)),
                       b_fit=float(beta[1]), b_ci=np.percentile(bd[:, 1], [2.5, 97.5]).tolist(), c_fit=float(-beta[0]), c_ci=np.percentile(-bd[:, 0], [2.5, 97.5]).tolist())
    print(name, {k: (np.round(v, 3).tolist() if not isinstance(v, int) else v) for k, v in res_A[name].items()})
print("reference: b=7.26  c=11")
# cross-check with notebook-04 bin-0 regression: delta = b/(1-a)
t = np.arange(*bounds["train"]); t = t[(vbs_s[t] == 0) & np.isfinite(dstar_s[t]) & np.isfinite(dstar_s[np.minimum(t + 1, n - 1)])]
t = t[t + 1 < n]; x_, y_ = dstar_s[t], dstar_s[t + 1]; a_ = np.polyfit(x_, y_, 1)
print(f"bin-0 OLS: a={a_[0]:.4f} b={a_[1]:.3f}  -> implied fixed point delta = b/(1-a) = {a_[1] / (1 - a_[0]):.2f} nT")
""")

md(r"""
## B · Is one decay timescale enough? AR(2) in low-driving bins
$D^*_{t+1}=b+\varphi_1D^*_t+\varphi_2D^*_{t-1}+\epsilon$. Two reservoirs with timescales $\tau_s>\tau_f$ ⇒ roots $\lambda_i=e^{-1/\tau_i}$ of $\lambda^2-\varphi_1\lambda-\varphi_2=0$. Under the AR(1) null $\varphi_2=0$. (A significant $\varphi_2$ also explains why an IV that uses $D^*_{t-1}$ disagrees with OLS.)

**Read with care:** the clean test is the $v=0$ bin, where the one-step map is exactly AR(1) if one timescale suffices. In *driven* bins, within-bin variation of $\tau$ and persistence of $v$ can produce $\varphi_2<0$ even when the truth is AR(1) with $v$-dependent $\tau$ (I reproduced $\varphi_2\approx-0.05$ in the (1,2] bin on a throwaway AR(1) test series). Treat driven-bin $\varphi_2$ as descriptive; quote $\tau_{fast}$ only where the $\varphi_2$ interval excludes 0.
""")
code(r"""
rows = []; EDG = bm.EDGES
for k in range(0, 5):                                              # v==0, (0,.25], (.25,.5], (.5,1], (1,2]
    t, x, y, z, v = bm.build_pairs(dstar_s, vbs_s, 0)
    m = (t >= 1) & (t + 1 < n_tr) & (bm.bin_index(v, EDG) == k); t, x, y, z = t[m], x[m], y[m], z[m]
    cl, ncl = clusters(t); X = np.column_stack([np.ones(len(x)), x, z]); G, g = bm.gram_stats(X, y, cl, ncl)
    beta, bd = bm.ols_boot(G, g, B_BOOT, SEED); ts, tf = bm.ar2_timescales(beta[1], beta[2]); tsb, tfb = bm.ar2_timescales(bd[:, 1], bd[:, 2])
    a1 = np.polyfit(x, y, 1)[0]
    rows.append(dict(bin=bm.bin_labels()[k], n=len(x), phi1=beta[1], phi2=beta[2], phi2_lo=np.percentile(bd[:, 2], 2.5), phi2_hi=np.percentile(bd[:, 2], 97.5),
                     real_roots=np.isfinite(tsb).mean(), tau_slow=ts, tau_slow_lo=np.nanpercentile(tsb, 2.5), tau_slow_hi=np.nanpercentile(tsb, 97.5),
                     tau_fast=tf, tau_fast_lo=np.nanpercentile(tfb, 2.5), tau_fast_hi=np.nanpercentile(tfb, 97.5), tau_AR1=bm.tau_from_a(a1)))
AR2 = pd.DataFrame(rows); AR2["phi2_excl0"] = (AR2.phi2_lo > 0) | (AR2.phi2_hi < 0); print(AR2.round(3).to_string(index=False))
""")

md(r"""
## C · State dependence of the decay at $v=0$ (pure recovery)
$D^*_{t+1}=b+a_1D^*_t+a_2(D^*_t)^2$ ⇒ local one-step slope $a(D)=a_1+2a_2D$, $\tau(D)=-1/\ln a(D)$. Selecting on the regressor is harmless for OLS, so a coarse split by $D^*_t$ is also printed. $a_2\neq0$ (CI) ⇒ nonlinear recovery; OM2000 states τ is *not* a function of $D$ once $VB_s$ is accounted for.
""")
code(r"""
t, x, y, z, v = bm.build_pairs(dstar_s, vbs_s, 0)
m = (t >= 1) & (t + 1 < n_tr) & (v == 0); t, x, y = t[m], x[m], y[m]; cl, ncl = clusters(t)
X = np.column_stack([np.ones(len(x)), x, x**2]); G, g = bm.gram_stats(X, y, cl, ncl); beta, bd = bm.ols_boot(G, g, B_BOOT, SEED)
print(f"n={len(x):,}  a1={beta[1]:.4f}  a2={beta[2]:.3e}  95% a2 [{np.percentile(bd[:, 2], 2.5):.2e}, {np.percentile(bd[:, 2], 97.5):.2e}]")
grid = np.array([-120, -80, -50, -30, -10, 0, 15, 30.0]); loc = lambda b: bm.tau_from_a(b[..., 1, None] + 2 * b[..., 2, None] * grid)
tl = loc(beta[None, :])[0]; tb = loc(bd); LOC = pd.DataFrame({"D*": grid, "tau_h": tl, "lo": np.nanpercentile(tb, 2.5, 0), "hi": np.nanpercentile(tb, 97.5, 0),
                                                              "n_near(+-10nT)": [int((np.abs(x - d) < 10).sum()) for d in grid]})
print(LOC.round(2).to_string(index=False))
sp = []
for lo_, hi_ in ((-1e9, -60), (-60, -30), (-30, -10), (-10, 10), (10, 1e9)):
    s = (x > lo_) & (x <= hi_)
    if s.sum() > 200: sp.append(dict(D_range=f"({max(lo_, -999):g},{min(hi_, 999):g}]", n=int(s.sum()), tau_OLS=bm.tau_from_a(np.polyfit(x[s], y[s], 1)[0])))
print(pd.DataFrame(sp).round(2).to_string(index=False))
fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
ax[0].errorbar(AR2.index, AR2.phi2, yerr=[AR2.phi2 - AR2.phi2_lo, AR2.phi2_hi - AR2.phi2], fmt="o"); ax[0].axhline(0, color="k", lw=.8)
ax[0].set_xticks(AR2.index); ax[0].set_xticklabels(AR2.bin, rotation=30, fontsize=8); ax[0].set_title("AR(2) coefficient $\\varphi_2$ (0 = single timescale)")
ax[1].plot(LOC["D*"], LOC.tau_h, "o-"); ax[1].fill_between(LOC["D*"], LOC.lo, LOC.hi, alpha=.25); ax[1].set_xlabel("$D^*$ (nT)"); ax[1].set_ylabel("local $\\tau$ at $v=0$ (h)")
ax[1].set_title("State-dependent decay"); fig.tight_layout(); fig.savefig(FIG / "04b_diagnostics.png", dpi=200, bbox_inches="tight"); plt.show()
""")

md("## Save and paste back")
code(r"""
AR2.to_csv(RES / "04b_ar2.csv", index=False); LOC.to_csv(RES / "04b_local_tau.csv", index=False)
json.dump(dict(stamp=prov.stamp(ROOT, [PQ], seed=SEED, extra=dict(B_boot=B_BOOT)), A=res_A, B=AR2.to_dict("records"), C=dict(a1=float(beta[1]), a2=float(beta[2]),
          a2_ci=np.percentile(bd[:, 2], [2.5, 97.5]).tolist(), local_tau=LOC.to_dict("records"))), open(RES / "04b_diagnostics.json", "w"), indent=2, default=float)
print("=== PASTE BACK 04b ===")
print("A:", json.dumps(res_A)); print(AR2[["bin", "n", "phi1", "phi2", "phi2_lo", "phi2_hi", "tau_slow", "tau_fast", "real_roots", "tau_AR1", "phi2_excl0"]].round(3).to_string(index=False))
print(f"C: a2={beta[2]:.2e} CI [{np.percentile(bd[:, 2], 2.5):.2e},{np.percentile(bd[:, 2], 97.5):.2e}]"); print(LOC.round(2).to_string(index=False))
""")

nb["cells"] = C
nb["metadata"]["kernelspec"] = {"display_name": "Python 3 (.venv)", "language": "python", "name": "python3"}
out = Path(__file__).resolve().parents[1] / "notebooks" / "04b_map_diagnostics.ipynb"
out.parent.mkdir(exist_ok=True); nbf.write(nb, out); print("wrote", out)
