"""Writes notebooks/04c_identification_ladder.ipynb  (run: python tools/build_nb04c.py)."""
from pathlib import Path
import nbformat as nbf

nb = nbf.v4.new_notebook(); C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip("\n")))

md(r"""
# 04c · Identification ladder: driver memory vs second reservoir vs state-dependent decay
04b found three effects at $v=0$ that an instantaneous-driver AR(1) cannot produce: $\varphi_2\approx-0.15$ (CI far from 0), local $\tau(D^*)$ rising from 12.7 h at $-120$ nT to 18.3 h at 0, and a quiet-time fixed point $\approx+7$ nT. **But each has a common confounder:** if the ring current responds to the solar wind with delay (or the OMNI timing is off by ~1 h), then at $v_t=0$ the step $D^*_t\to D^*_{t+1}$ still contains injection from $v_{t-1},v_{t-2}$, and $D^*_t$ is deepest exactly when recent driving was strong. That mimics both $\varphi_2\ne0$ and $\tau$ shorter at deep $D^*$.

**Nested models** (one-step, $y=D^*_{t+1}$, $x=D^*_t$, $z=D^*_{t-1}$, $B(v)=[v,(v-1)_+,(v-3)_+,(v-8)_+]$ piecewise-linear basis):
| model | regressors | tests |
|---|---|---|
| M0 | $1,\;x,\;x\!\cdot\!B(v_0),\;B(v_0)$ | instantaneous map (notebook 04) |
| M1 | M0 $+\;B(v_{t+j})$ and $x\!\cdot\!B(v_{t+j})$, $j\in\{-3,-2,-1,+1\}$ (lagged driver enters both the injection and the decay) | **distributed-lag driver kernel** (system identification of the ring-current response) |
| M2 | M1 $+\;z$ | $\varphi_2$ survives? ⇒ second reservoir |
| M3 | M1 $+\;x^2$ | $a_2$ survives? ⇒ state-dependent τ |
| M4 | M1 $+\;z+x^2$ | both |
| M1c | M1 without $j=+1$ | causal-at-origin version (what a forecaster can use) |

Decision rules (stated before looking; "beats" = CI excludes 0 **and** relative MSE gain > 1%): driver memory is *supported* if M1 beats M0 out of sample (paired month-cluster bootstrap CI of $\Delta$MSE excludes 0) **and** $|\varphi_2|$ shrinks by > 50% in M2 vs 04b; second reservoir if $\varphi_2$ CI still excludes 0 in M2 and M2 beats M1 out of sample; state dependence if $a_2$ CI excludes 0 in M3 and M3 beats M1 out of sample. In M1 the intercept gives a clean quiet-time offset $\delta=b/(1-a)$ with a CI. Train 1995–2015 fit; val 2016–18 + calib 2019–20 pooled as hold-out; test locked.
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
SEED, B_BOOT, S = 20261127, 500, 100.0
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
mc = [c for c in df.columns if c.endswith("_miss")]
imp = df[mc].fillna(0).to_numpy().astype(bool).any(1) if mc else np.zeros(n, bool)
dstar_s, vbs_s = (np.where(imp, np.nan, df[c].to_numpy(float)) for c in ("dst_star", "vbs"))
mid = yr * 12 + df["time"].dt.month.to_numpy()

JS = (-3, -2, -1, 1)
Bf = lambda v: np.column_stack([v, np.maximum(v - 1, 0), np.maximum(v - 3, 0), np.maximum(v - 8, 0)])
t_all = np.arange(4, n - 3)
cols = dict(x=dstar_s[t_all], y=dstar_s[t_all + 1], z=dstar_s[t_all - 1], v0=vbs_s[t_all], **{f"vj{j}": vbs_s[t_all + j] for j in JS})
ok = np.all([np.isfinite(a) for a in cols.values()], axis=0); t_all = t_all[ok]; cols = {k: a[ok] for k, a in cols.items()}
split = np.where(t_all < n_tr - 1, 0, np.where(t_all < n_tr + n_va - 1, 1, 2))           # 0 train, 1 val, 2 calib
print(f"pairs: train {np.sum(split==0):,}  val {np.sum(split==1):,}  calib {np.sum(split==2):,}")

def design(name, c):
    x, z, v0 = c["x"] / S, c["z"] / S, c["v0"]; B0 = Bf(v0)
    F = [np.ones_like(x), x, x[:, None] * B0, B0]; names = ["1", "x"] + [f"x*B{k}" for k in range(4)] + [f"B0_{k}" for k in range(4)]
    if name in ("M1", "M2", "M3", "M4", "M1c"):
        for j in JS:
            if name == "M1c" and j > 0: continue
            Bj = Bf(c[f"vj{j}"]); F += [Bj, x[:, None] * Bj]; names += [f"Bj{j}_{k}" for k in range(4)] + [f"xBj{j}_{k}" for k in range(4)]
    if name in ("M2", "M4"): F.append(z); names.append("z")
    if name in ("M3", "M4"): F.append(x**2); names.append("x2")
    return np.column_stack([a if a.ndim == 2 else a[:, None] for a in F]), names
""")

md("## Fit all models on train (month-cluster bootstrap), evaluate hold-out")
code(r"""
MODELS = ("M0", "M1", "M1c", "M2", "M3", "M4"); FIT = {}
sub = lambda m: {k: a[m] for k, a in cols.items()}
tr, ho = split == 0, split > 0
cl_tr = np.unique(mid[t_all[tr]], return_inverse=True); cl_ho = np.unique(mid[t_all[ho]], return_inverse=True)
for m in MODELS:
    X, names = design(m, sub(tr)); G, g = bm.gram_stats(X, cols["y"][tr] / S, cl_tr[1], len(cl_tr[0]))
    G = G + 1e-9 * np.trace(G.sum(0)) / G.shape[1] * np.eye(G.shape[1]) / len(G)
    beta, bd = bm.ols_boot(G, g, B_BOOT, SEED)
    Xh, _ = design(m, sub(ho)); e2 = (S * (Xh @ beta) - cols["y"][ho]) ** 2
    FIT[m] = dict(names=names, beta=beta, draws=bd, sse_ho=np.bincount(cl_ho[1], e2, len(cl_ho[0])), rmse_ho=float(np.sqrt(e2.mean())), p=len(beta),
                  rmse_tr=float(np.sqrt(np.mean((S * (X @ beta) - cols["y"][tr]) ** 2))))
cnt = np.bincount(cl_ho[1], minlength=len(cl_ho[0])).astype(float)
W = np.random.default_rng(SEED).multinomial(len(cnt), np.full(len(cnt), 1 / len(cnt)), size=B_BOOT).astype(float)
def dmse(a, b):                                    # MSE(a) - MSE(b), month-cluster bootstrap
    pt = (FIT[a]["sse_ho"].sum() - FIT[b]["sse_ho"].sum()) / cnt.sum(); d = (W @ (FIT[a]["sse_ho"] - FIT[b]["sse_ho"])) / (W @ cnt)
    return pt, *np.percentile(d, [2.5, 97.5])
rows = [dict(model=m, p=FIT[m]["p"], rmse_train=FIT[m]["rmse_tr"], rmse_holdout=FIT[m]["rmse_ho"]) for m in MODELS]; LAD = pd.DataFrame(rows)
print(LAD.round(4).to_string(index=False))
cmp = [("M0", "M1"), ("M1", "M1c"), ("M1", "M2"), ("M1", "M3"), ("M1", "M4")]
print("\nMSE(first) - MSE(second) on hold-out [95% cluster CI]; positive => second model better")
for a, b in cmp:
    pt, lo, hi = dmse(a, b); rel = pt / FIT[b]["rmse_ho"] ** 2; print(f"  {a:>3} - {b:<3}: {pt:+.4f} [{lo:+.4f}, {hi:+.4f}]  ({rel:+.1%} of MSE)  {'SIG' if (lo > 0 or hi < 0) and abs(rel) > 0.01 else 'n.s. / <1%'}")
""")

md("## Coefficients that decide the structure")
code(r"""
def coef(m, name, scale=1.0):
    i = FIT[m]["names"].index(name); return FIT[m]["beta"][i] * scale, *np.percentile(FIT[m]["draws"][:, i] * scale, [2.5, 97.5])
def delta(m):                                      # quiet-time fixed point b/(1-a), nT
    ib, ia = FIT[m]["names"].index("1"), FIT[m]["names"].index("x")
    d = S * FIT[m]["draws"][:, ib] / (1 - FIT[m]["draws"][:, ia]); return S * FIT[m]["beta"][ib] / (1 - FIT[m]["beta"][ia]), *np.percentile(d, [2.5, 97.5])
OUT = {}
for m in ("M0", "M1", "M2", "M3", "M4"):
    a = coef(m, "x"); tau = [bm.tau_from_a(q) for q in a]; d = delta(m)
    OUT[m] = dict(a=a, tau0=tau, delta=d)
    s = f"{m}: a={a[0]:.4f} [{a[1]:.4f},{a[2]:.4f}]  tau(v=0)={tau[0]:.2f} h [{tau[1]:.2f},{tau[2]:.2f}]  quiet fixed point delta={d[0]:+.2f} nT [{d[1]:+.2f},{d[2]:+.2f}]"
    if m in ("M2", "M4"): z_ = coef(m, "z"); OUT[m]["phi2"] = z_; s += f"  phi2={z_[0]:+.4f} [{z_[1]:+.4f},{z_[2]:+.4f}]"
    if m in ("M3", "M4"): a2 = coef(m, "x2", 1 / S); OUT[m]["a2"] = a2; s += f"  a2={a2[0]:.2e} [{a2[1]:.2e},{a2[2]:.2e}]"
    print(s)
print("04b reference (instantaneous driver): phi2 = -0.150 [-0.166,-0.132];  a2 = 9.3e-5 [5.3e-5,1.4e-4];  tau(0)=14.35 slow root / 16.3 AR(1);  delta = +7.3")
if "a2" in OUT["M3"]:
    g_ = np.array([-120, -80, -50, -30, -10, 0, 15.0]); a1, a2d = FIT["M3"]["beta"][FIT["M3"]["names"].index("x")], FIT["M3"]["draws"][:, FIT["M3"]["names"].index("x2")] / S
    A1d = FIT["M3"]["draws"][:, FIT["M3"]["names"].index("x")]; tb = bm.tau_from_a(A1d[:, None] + 2 * a2d[:, None] * g_)
    tp = bm.tau_from_a(a1 + 2 * OUT["M3"]["a2"][0] * g_)
    print("M3 local tau(D*) at v=0 (all lags controlled):", dict(zip(g_.astype(int), np.round(tp, 1))), "\n   CI lo:", np.round(np.nanpercentile(tb, 2.5, 0), 1), "\n   CI hi:", np.round(np.nanpercentile(tb, 97.5, 0), 1))
""")

md(r"""
## The driver kernel (response of $D^*_{t+1}-aD^*_t$ to a one-hour driver pulse at lag $j$)
$g_j(v^\*)=B(v^\*)\cdot\gamma_j$ (nT) relative to zero driving; M1 coefficients, month-cluster bootstrap bands. Lags $j\le0$ are known at the forecast origin; $j=+1$ is not (it is what the driver forecaster must supply).
""")
code(r"""
lags = [-3, -2, -1, 0, 1]; vs = (1.5, 4.0, 8.0); nm = FIT["M1"]["names"]
def gj(beta_, j, v):
    pre = "B0_" if j == 0 else f"Bj{j}_"; idx = [nm.index(f"{pre}{k}") for k in range(4)]
    return S * beta_[..., idx] @ Bf(np.array([v]))[0]
fig, ax = plt.subplots(1, 3, figsize=(14, 3.8), sharey=False); KER = {}
for a, v in zip(ax, vs):
    pt = np.array([gj(FIT["M1"]["beta"], j, v) for j in lags]); bd = np.array([[gj(d, j, v) for j in lags] for d in FIT["M1"]["draws"]])
    lo, hi = np.percentile(bd, [2.5, 97.5], 0); KER[v] = dict(pt=pt.tolist(), lo=lo.tolist(), hi=hi.tolist())
    a.bar(lags, pt, yerr=[pt - lo, hi - pt], capsize=3, color="#2a9d8f"); a.axhline(0, color="k", lw=.8); a.set_title(f"$v^*$={v} mV/m"); a.set_xlabel("lag j  (driver record $t+j$)")
ax[0].set_ylabel("effect on $D^*_{t+1}$ (nT)"); fig.suptitle("Ring-current driver kernel (M1)", y=1.03); fig.tight_layout(); fig.savefig(FIG / "04c_kernel.png", dpi=200, bbox_inches="tight"); plt.show()
print({v: [round(x, 2) for x in KER[v]["pt"]] for v in vs}, "<- effect (nT) at lags -3,-2,-1,0,+1")
""")

md("## Save and paste back")
code(r"""
def _f(o):
    if isinstance(o, dict): return {k: _f(v) for k, v in o.items()}
    if isinstance(o, np.ndarray): o = o.tolist()
    if isinstance(o, (list, tuple)): return [_f(v) for v in o]
    return float(o) if isinstance(o, (np.floating, float, np.integer)) else o
json.dump(_f(dict(stamp=prov.stamp(ROOT, [PQ], seed=SEED, extra=dict(B_boot=B_BOOT)), ladder=LAD.to_dict("records"), coefs=OUT, kernel=KER,
                  dmse={f"{a}-{b}": dmse(a, b) for a, b in cmp})), open(RES / "04c_ladder.json", "w"), indent=2)
print("=== PASTE BACK 04c ==="); print(LAD.round(4).to_string(index=False))
for a, b in cmp: print(a, "-", b, [round(x, 4) for x in dmse(a, b)])
for m, d in OUT.items(): print(m, {k: np.round(v, 5).tolist() if k != "tau0" else np.round(v, 2).tolist() for k, v in d.items()})
print("kernel:", {v: [round(x, 2) for x in KER[v]["pt"]] for v in vs})
""")

nb["cells"] = C
nb["metadata"]["kernelspec"] = {"display_name": "Python 3 (.venv)", "language": "python", "name": "python3"}
out = Path(__file__).resolve().parents[1] / "notebooks" / "04c_identification_ladder.ipynb"
out.parent.mkdir(exist_ok=True); nbf.write(nb, out); print("wrote", out)
