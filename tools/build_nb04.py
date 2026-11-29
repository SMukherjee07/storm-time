"""Writes notebooks/04_empirical_burton_map.ipynb  (run: python tools/build_nb04.py)."""
from pathlib import Path
import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip("\n")))

md(r"""
# 04 · Empirical Burton map — identification before modelling
**Question.** What do the data say about the ring-current injection $Q(VB_s)$ and decay time $\tau(VB_s)$, *without* assuming a functional form — and how well are they identifiable (H3)?
**Why first.** (i) model-free baseline the learned UDE must beat/reproduce; (ii) priors/constraints for the UDE; (iii) a driver-forecast baseline (damped persistence) the NN driver model must beat (H1).
**Protocol.** Fit on **train 1995–2015** only. 2016–18 (val) and 2019–20 (calib) = hold-out checks. Rows ≥ 2021 are hashed for the test lock and **never read** afterwards. Real data only.

**Exact discrete map** (piecewise-constant $Q,\tau$ over $\Delta=1$ h) of $\dot D^*=Q-D^*/\tau$:
$$D^*_{t+1}=a\,D^*_t+b,\qquad a=e^{-\Delta/\tau},\; b=Q\tau(1-a)\;\Rightarrow\;\tau=-\Delta/\ln a,\; Q=\frac{b}{\tau(1-a)}.$$
**Estimators per $VB_s$ bin $k$:** OLS of $D^*_{t+1}$ on $D^*_t$, and an errors-in-variables **IV** estimator with instrument $D^*_{t-1}$: $\hat a_{IV}=\widehat{\mathrm{Cov}}(D_{t+1},D_{t-1})/\widehat{\mathrm{Cov}}(D_t,D_{t-1})$ (valid if measurement noise is serially uncorrelated; removes attenuation bias that is worst where $D^*$ barely varies).
**Identifiability (H3):** $\mathrm{SE}(\hat a)=\sigma_\varepsilon/(\sqrt{n}\,\mathrm{SD}_k(D^*))$, and by the delta method $\mathrm{SE}(\hat\tau)=\mathrm{SE}(\hat a)/(a\ln^2 a)$. Few samples and little $D^*$ spread at high $VB_s$ ⇒ wide $\tau$ intervals. Uncertainty = **calendar-month cluster bootstrap** (resample months, exact on sufficient statistics).
**Reference.** O'Brien & McPherron (2000, JGR 105, 7707): $Q=-4.4(VB_s-0.49)_+$ nT/h, $\tau=2.40\,e^{9.74/(4.69+VB_s)}$ h, $D^*=Dst-7.26\sqrt{P}+11$ (constants verified against the paper). Note OM2000 was calibrated on $Dst>-150$ nT — exactly the regime boundary we use for the extreme-storm experiment — and implies $\tau(0)=19.2$ h, so our notebook-03 $\tau=16.25$ h is *not* in conflict with the literature (the "~8 h" figure is Burton-1975's storm-time constant).
""")

code(r"""
import sys, json, warnings
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib.pyplot as plt

ROOT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p / "src" / "stormtime").exists())
sys.path.insert(0, str(ROOT / "src"))
from stormtime import burton_map as bm, provenance as prov
RES, FIG = ROOT / "results", ROOT / "figures"
RES.mkdir(exist_ok=True); FIG.mkdir(exist_ok=True)

SEED, H = 20261127, 12
FAST = False                    # True -> 100 bootstrap draws (smoke run)
B_BOOT = 100 if FAST else 500
MISS_COLS = None                # None -> all '*_miss' columns define "imputed/missing" for the strict (identification) arrays
PRIOR = dict(d=2.344, Ec=0.280, tau=16.25)                      # notebook-03 Burton fit
PRIOR_VAL = {                                                   # notebook-03 baselines_val RMSE (nT)
    "persist": {1: 3.83, 3: 7.75, 6: 10.51, 12: 13.27},
    "burton_frozen": {1: 3.45, 3: 7.37, 6: 10.75, 12: 15.59},
    "burton_oracle": {1: 3.26, 3: 5.79, 6: 7.02, 12: 7.82},
    "om2000_frozen": {1: 3.41, 3: 7.60, 6: 11.34, 12: 16.31},
    "om2000_oracle": {1: 3.28, 3: 5.66, 6: 6.80, 12: 7.64}}
plt.rcParams.update({"figure.dpi": 110, "axes.grid": True, "grid.alpha": .25, "axes.spines.top": False,
                     "axes.spines.right": False, "font.size": 10, "axes.titlesize": 11})
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 40)
warnings.filterwarnings("ignore", category=RuntimeWarning)
print("repo:", ROOT)
""")

md("## 1 · Load, lock, split")
code(r"""
PQ = ROOT / "data" / "clean" / "omni_hourly_clean.parquet"
raw = pd.read_parquet(PQ)

def get_time(df):
    if isinstance(df.index, pd.DatetimeIndex):
        t = pd.Series(df.index, index=df.index)
    else:
        c = next((c for c in ("t_start", "time", "datetime", "timestamp", "date", "t") if c in df.columns), None)
        if c is None:
            raise KeyError(f"no time column found; columns = {list(df.columns)}")
        t = pd.to_datetime(df[c])
    t = pd.to_datetime(t)
    return t.dt.tz_localize(None) if getattr(t.dt, "tz", None) is not None else t

df = raw.copy()
df["time"] = get_time(raw).to_numpy()
for c in df.select_dtypes("float32").columns:
    df[c] = df[c].astype("float64")
df = df.sort_values("time").reset_index(drop=True)
step = df["time"].diff().dropna().dt.total_seconds().div(3600)
assert (step == 1).all(), f"non-hourly steps present: {step.value_counts().head()}"
DST = next((c for c in ("dst", "Dst", "dst_nt") if c in df.columns), None)
if DST is None:                                   # derive from definition D* = Dst - b sqrt(P) + c
    DST = "dst_derived"; df[DST] = df["dst_star"] + bm.B_P * df["sqrt_p"] - bm.C_P
print(f"{len(df):,} rows  {df.time.iloc[0]} -> {df.time.iloc[-1]}   Dst col: {DST}")

# ---- test lock: hash rows >= 2021 (provisional/locked), then drop them from this notebook's memory ----
yr_all = df["time"].dt.year.to_numpy()
L = df[yr_all >= 2021]
lock = dict(hashes=dict(dst=prov.sha256_array(L[DST]), vbs=prov.sha256_array(L["vbs"]),
                        dst_star=prov.sha256_array(L["dst_star"]), n=int(len(L))),
            span=[str(L.time.iloc[0]), str(L.time.iloc[-1])],
            note="rows >= 2021-01-01 are LOCKED (test 2021-25, extra 2026); hashed only, never inspected")
print("test lock:", prov.lock_or_verify(RES / "test_lock.json", lock))
df = df[yr_all <= 2020].reset_index(drop=True)    # dev pool = final-label years 1995-2020
del L, raw
yr = df["time"].dt.year.to_numpy(); n = len(df)
n_tr, n_va = int((yr <= 2015).sum()), int(((yr >= 2016) & (yr <= 2018)).sum())
bounds = dict(train=(0, n_tr), val=(n_tr, n_tr + n_va), calib=(n_tr + n_va, n), dev=(0, n),
              c23=(0, int((yr <= 2007).sum())), c24=(int((yr <= 2007).sum()), n_tr))
print({k: v for k, v in bounds.items()})

# ---- arrays: cleaned (as notebook 03, ffill<=3h) and strict (observed-only, for identification) ----
dstar, vbs, sqrtp, dst = (df[c].to_numpy(float) for c in ("dst_star", "vbs", "sqrt_p", DST))
mc = [c for c in df.columns if c.endswith("_miss")] if MISS_COLS is None else MISS_COLS
imp = df[mc].fillna(0).to_numpy().astype(bool).any(1) if mc else np.zeros(n, bool)
print(f"miss/imputed flag cols: {mc}  -> {imp.mean():.2%} of rows flagged (excluded from the strict arrays)")
dstar_s, vbs_s, dst_s = (np.where(imp, np.nan, a) for a in (dstar, vbs, dst))
mid = yr * 12 + df["time"].dt.month.to_numpy()

# eyeball vs Kyoto final listing (protocol issue #5): deepest hours
top = df.loc[df[DST].nsmallest(12).index, ["time", DST] + (["label_version"] if "label_version" in df else [])]
print(top.to_string(index=False))
""")

md(r"""
## 2 · Driver lag
Record $t$ averages $[t,t+1)$. Which $VB_s$ record best explains the step $D^*_t\to D^*_{t+1}$? Select $\ell\in\{-1,0,1,2\}$ ($v=VB_s[t+\ell]$) by pooled per-bin one-step RMSE on **train**. $\ell\le0$ keeps the step fully causal at origin $t$.
""")
code(r"""
def pairs(lag, lo, hi, strict=True):
    d, v = (dstar_s, vbs_s) if strict else (dstar, vbs)
    t, x, y, z, vv = bm.build_pairs(d, v, lag)
    m = (t >= lo + 1) & (t + 1 + max(lag, 0) < hi)
    return t[m], x[m], y[m], z[m], vv[m]

def clusters(t):
    u, inv = np.unique(mid[t], return_inverse=True)
    return inv, len(u)

rows = []
for lag in (-1, 0, 1, 2):
    t, x, y, z, v = pairs(lag, *bounds["train"])
    e = bm.estimate(bm.suff_stats(x, y, z, v, np.zeros(len(x), int), 1)[0], min_n=30)
    ok = np.isfinite(e["sigma"])
    rows.append(dict(lag=lag, rmse_nT=np.sqrt(np.sum(e["sigma"][ok]**2 * (e["n"][ok] - 2)) / np.sum(e["n"][ok] - 2)),
                     n=int(e["n"][ok].sum())))
lagtab = pd.DataFrame(rows); LAG = int(lagtab.loc[lagtab.rmse_nT.idxmin(), "lag"])
print(lagtab.round(4).to_string(index=False)); print("selected lag:", LAG)
""")

md("## 3 · The binned map (train, strict observed-only pairs)")
code(r"""
LAB = bm.bin_labels()
def run_map(lo, hi, lag=None, B=B_BOOT, seed=SEED):
    lag = LAG if lag is None else lag
    t, x, y, z, v = pairs(lag, lo, hi)
    cl, ncl = clusters(t)
    S = bm.suff_stats(x, y, z, v, cl, ncl)
    e = bm.estimate(S.sum(0)); bs = bm.cluster_bootstrap(S, B=B, seed=seed)
    n_v, vmean = bm.bin_means(v)
    return dict(e=e, bs=bs, vmean=vmean, v=v, x=x, y=y, t=t, ncl=ncl, S=S)

def map_table(r):
    e, bs = r["e"], r["bs"]
    T = pd.DataFrame({"bin": LAB, "n": e["n"].astype(int), "v_mean": r["vmean"], "sd_D": e["sd_x"], "ident": e["ident"]})
    for est in ("ols", "iv"):
        for q in ("a", "tau", "q"):
            _, lo, hi, val = bm.ci(bs[f"{q}_{est}"])
            T[f"{q}_{est}"], T[f"{q}_{est}_lo"], T[f"{q}_{est}_hi"] = e[f"{q}_{est}"], lo, hi
        T[f"valid_{est}"] = bm.ci(bs[f"tau_{est}"])[3]
    om = bm.om2000_binned(r["v"])
    T["a_om"], T["tau_om"], T["q_om"] = om["a"], om["tau"], om["q"]
    T["se_tau_delta"] = e["se_tau_delta"]
    return T

R = run_map(*bounds["train"])
TAB = map_table(R)
print(f"pairs: {len(R['x']):,}  clusters(months): {R['ncl']}  lag={LAG}  bootstrap B={B_BOOT}")
print(TAB[["bin", "n", "v_mean", "sd_D", "ident", "a_ols", "a_iv", "tau_ols", "tau_ols_lo", "tau_ols_hi",
           "tau_iv", "tau_iv_lo", "tau_iv_hi", "tau_om", "q_ols", "q_ols_lo", "q_ols_hi", "q_om"]].round(3).to_string(index=False))
""")
code(r"""
def fig_map(T, name, title=""):
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6)); xs = np.linspace(0, 25, 500); x = T.v_mean.to_numpy()
    def eb(a, col, est, dx, color, lab):
        y = T[f"{col}_{est}"].to_numpy(); lo = np.nan_to_num(np.clip(y - T[f"{col}_{est}_lo"], 0, None))
        hi = np.nan_to_num(np.clip(T[f"{col}_{est}_hi"] - y, 0, None))
        a.errorbar(x * dx, y, yerr=[lo, hi], fmt="o", ms=4, capsize=2, color=color, label=lab, lw=1)
    for a, col in zip(ax, ("a", "tau", "q")):
        eb(a, col, "ols", 1.0, "#1f77b4", "OLS (95% cluster-bootstrap)"); eb(a, col, "iv", 1.06, "#d62728", "IV (instr. $D^*_{t-1}$)")
        a.set_xscale("symlog", linthresh=0.3); a.set_xlabel("$VB_s$ (mV/m)")
    ax[0].plot(T.v_mean, T.a_om, "k.", ms=7, label="OM2000 (bin-averaged)"); ax[0].set_ylabel("$a=e^{-1/\\tau}$"); ax[0].set_title("slope $a(v)$")
    ax[1].plot(xs, bm.om2000_tau(xs), "k-", lw=1.5, label="OM2000"); ax[1].set_yscale("log"); ax[1].set_ylabel("$\\tau$ (h)"); ax[1].set_title("decay time $\\tau(v)$")
    ax[2].plot(xs, bm.om2000_q(xs), "k-", lw=1.5, label="OM2000"); ax[2].set_ylabel("$Q$ (nT/h)"); ax[2].set_title("injection $Q(v)$")
    ax[0].legend(fontsize=8); fig.suptitle(title or "Empirical Burton map (train 1995–2015)", y=1.02); fig.tight_layout()
    fig.savefig(FIG / f"{name}.png", dpi=200, bbox_inches="tight"); plt.show()
fig_map(TAB, "04_burton_map")
""")
code(r"""
# H3 diagnostic: why high-driving bins are poorly identified
fig, ax = plt.subplots(1, 4, figsize=(17, 3.8)); k = np.arange(len(TAB))
ax[0].bar(k, TAB.n, color="#555"); ax[0].set_yscale("log"); ax[0].set_title("samples per bin $n_k$")
ax[1].bar(k, TAB.sd_D, color="#888"); ax[1].set_title("SD of $D^*_t$ within bin (nT)")
ax[2].bar(k, TAB.ident, color="#2a9d8f"); ax[2].set_yscale("log"); ax[2].set_title("identifiability $1/SE(\\hat a)$")
w = (TAB.tau_iv_hi - TAB.tau_iv_lo) / TAB.tau_iv; ax[3].bar(k, w, color="#d62728"); ax[3].set_title("rel. 95% width of $\\tau_{IV}$")
for a in ax: a.set_xticks(k); a.set_xticklabels(LAB, rotation=70, fontsize=7)
fig.tight_layout(); fig.savefig(FIG / "04_identifiability.png", dpi=200, bbox_inches="tight"); plt.show()
""")

md(r"""
## 4 · Parametric $\tau(v)=A\,e^{B/(C+v)}$ fitted to the binned estimates
Weighted LS in $\log\tau$ (weights from bootstrap SD); parameter intervals from refitting every bootstrap draw. Wide $C$ intervals are themselves an H3 result.
""")
code(r"""
rows = {}
for est in ("ols", "iv"):
    sl = np.nanstd(np.log(R["bs"][f"tau_{est}"]), axis=0)
    p0 = bm.fit_tau_curve(R["vmean"], R["e"][f"tau_{est}"], sl)
    P = np.array([bm.fit_tau_curve(R["vmean"], R["bs"][f"tau_{est}"][b], sl) for b in range(B_BOOT)])
    q = np.nanpercentile(P, [2.5, 97.5], axis=0)
    rows[est] = dict(A=p0[0], A_ci=q[:, 0].round(2), B=p0[1], B_ci=q[:, 1].round(2), C=p0[2], C_ci=q[:, 2].round(2),
                     tau0=p0[0] * np.exp(p0[1] / p0[2]))
    print(est, {k: (np.round(v, 3) if not isinstance(v, np.ndarray) else v.tolist()) for k, v in rows[est].items()})
print("OM2000: A=2.40 B=9.74 C=4.69 tau(0)=", round(2.4 * np.exp(9.74 / 4.69), 2))
""")

md(r"""
## 5 · Is the map stable across solar cycles? (cycle 23 era vs cycle 24 era, both inside train)
$z_k=(\ln\tau^{(1)}_k-\ln\tau^{(2)}_k)/\sqrt{s_1^2+s_2^2}$ with bootstrap SDs; flag $|z|>2.8$ (≈ Bonferroni over ~10 bins).
""")
code(r"""
Ra, Rb = run_map(*bounds["c23"], B=300, seed=1), run_map(*bounds["c24"], B=300, seed=2)
s1, s2 = (np.nanstd(np.log(r["bs"]["tau_iv"]), axis=0) for r in (Ra, Rb))
z = (np.log(Ra["e"]["tau_iv"]) - np.log(Rb["e"]["tau_iv"])) / np.sqrt(s1**2 + s2**2)
cyc = pd.DataFrame({"bin": LAB, "n_c23": Ra["e"]["n"].astype(int), "n_c24": Rb["e"]["n"].astype(int),
                    "tau_c23": Ra["e"]["tau_iv"], "tau_c24": Rb["e"]["tau_iv"], "z": z, "flag": np.abs(z) > 2.8})
print(cyc.round(2).to_string(index=False))
""")

md(r"""
## 6 · Constant-τ Burton refits by regime (protocol issue #4) + direct recovery τ
Gate: the all-train refit must reproduce notebook 03 ($d=2.344$, $E_c=0.280$, $\tau=16.25$) within ~10% (differences = exact-map vs your solver, loss scale). Regime subsets are *descriptive* (selected by window membership), not predictive tests.
""")
code(r"""
t, x, y, z_, v = pairs(LAG, *bounds["train"])
nb = pd.Series(dst_s).rolling(145, center=True, min_periods=1).min().to_numpy() <= -50      # ±72 h of a Dst<=-50 hour
subsets = {"all train": np.ones(len(x), bool), "storm neighbourhood (±72h of Dst<=-50)": nb[t],
           "storm-time (D*_t<=-30)": x <= -30, "outside storm neighbourhoods": ~nb[t]}
fits = {}
for k, m in subsets.items():
    ph, rm, nn = bm.fit_burton_onestep(x[m], y[m], v[m]); fits[k] = ph
    print(f"{k:42s} d={ph.d:6.3f}  Ec={ph.Ec:5.3f}  tau={ph.tau_h:6.2f} h   RMSE={rm:5.2f}  n={nn:,}")
p = fits["all train"]
rel = {k: abs(getattr(p, a) / PRIOR[k2] - 1) for k, a, k2 in (("d", "d", "d"), ("Ec", "Ec", "Ec"), ("tau", "tau_h", "tau"))}
print("GATE vs notebook 03:", "OK" if max(rel.values()) < .10 else "CHECK", {k: f"{v:.1%}" for k, v in rel.items()})

# direct recovery tau: v==0 & D*<=-20  => Q=0 => D_{t+1}=a D_t (through origin), month-cluster bootstrap
m = (v == 0) & (x <= -20); cl, ncl = clusters(t[m])
sxy, sxx = np.bincount(cl, x[m] * y[m], ncl), np.bincount(cl, x[m] ** 2, ncl)
W = np.random.default_rng(SEED).multinomial(ncl, np.full(ncl, 1 / ncl), size=2000).astype(float)
tau_rec = bm.tau_from_a((W @ sxy) / (W @ sxx)); a0 = sxy.sum() / sxx.sum()
print(f"recovery-only tau = {bm.tau_from_a(a0):.2f} h  [95% {np.nanpercentile(tau_rec, 2.5):.2f}, {np.nanpercentile(tau_rec, 97.5):.2f}]  n={m.sum():,}  (OM2000 tau(0)=19.15)")
""")

md("## 7 · Out-of-sample one-step check (train-fitted maps → val 2016–18, calib 2019–20)")
code(r"""
a_ols, b_ols, a_iv, b_iv = (R["e"][k] for k in ("a_ols", "b_ols", "a_iv", "b_iv"))
def lookup(v, a, b, x, fallback):
    k = bm.bin_index(v); aa, bb = a[k], b[k]
    return np.where(np.isfinite(aa) & np.isfinite(bb), aa * x + bb, fallback)

def one_step(lo, hi):
    t, x, y, _, v = pairs(LAG, lo, hi); phys = fits["all train"]
    fb = bm.exact_step(x, phys.q(v), phys.tau(v))
    pred = {"persistence": x, "const Burton (train fit)": fb, "OM2000": bm.exact_step(x, bm.om2000_q(v), bm.om2000_tau(v)),
            "binned map OLS": lookup(v, a_ols, b_ols, x, fb), "binned map IV": lookup(v, a_iv, b_iv, x, fb)}
    out = {}
    for k, p in pred.items():
        out[k] = dict(all=np.sqrt(np.mean((p - y) ** 2)), driven=np.sqrt(np.mean((p - y)[v > 1] ** 2)),
                      storm=np.sqrt(np.mean((p - y)[x <= -50] ** 2)) if (x <= -50).sum() > 30 else np.nan)
    return pd.DataFrame(out).T.round(3), len(x)
OS = {}
for nm in ("val", "calib"):
    OS[nm], nn = one_step(*bounds[nm]); print(f"\n{nm}  (n={nn:,})   RMSE nT: all | driven (v>1) | storm (D*<=-50)"); print(OS[nm])
""")

md(r"""
## 8 · Driver predictability and the damped-persistence baseline (protocol issue #3)
Frozen inputs overshoot at long horizons; damped persistence $\hat v(i+j)=v_i e^{-j/T}$ has **one** parameter $T$ (fit on train: minimise mean-over-$h$ Dst RMSE; $T\to\infty$ = frozen, $T\to0$ = no future driving).
**GC** $=(\mathrm{RMSE}_{frozen}-\mathrm{RMSE}_{x})/(\mathrm{RMSE}_{frozen}-\mathrm{RMSE}_{oracle})$ is the fraction of the oracle–frozen gap closed (H1). The NN driver model must beat GC of damped persistence.
""")
code(r"""
# driver autocorrelation (train, strict): independent estimate of T from exp(-h/T)
a_ = bm.acf(vbs_s[:n_tr], 48); hh = np.arange(1, 25)
T_acf = -np.sum(hh**2) / np.sum(hh * np.log(np.clip(a_[1:25], 1e-3, 1)))      # LS through origin on ln rho = -h/T
print(f"VBs ACF: rho(1)={a_[1]:.2f} rho(3)={a_[3]:.2f} rho(6)={a_[6]:.2f} rho(12)={a_[12]:.2f}   T_acf≈{T_acf:.1f} h")

PHYS = {"burton": fits["all train"], "om2000": bm.OM2000()}
GC, BASE = {}, {}
def baseline_block(lag):
    o_tr = bm.valid_origins(*bounds["train"], 96, H); o_tr = o_tr[bm.common_mask(o_tr, H, lag, dstar, sqrtp, vbs, dst)]
    o_va = bm.valid_origins(*bounds["val"], 96, H);   o_va = o_va[bm.common_mask(o_va, H, lag, dstar, sqrtp, vbs, dst)]
    obs = dst[o_va[:, None] + np.arange(1, H + 1)[None, :]]
    P = {"persist": np.repeat(dst[o_va][:, None], H, 1)}; Ts = {}
    for nm, ph in PHYS.items():
        Ts[nm], _ = bm.fit_damping_T(dstar, sqrtp, vbs, dst, o_tr, H, ph, lag)
        for mode in ("frozen", "damped", "oracle", "zero"):
            P[f"{nm}_{mode}"] = bm.forecast_dst(dstar, sqrtp, vbs, o_va, H, ph, lag, mode, Ts[nm])
    r = {k: bm.rmse_by_h(p, obs) for k, p in P.items()}; rs = {k: bm.rmse_by_h(p, obs, -50) for k, p in P.items()}
    gc = {nm: (r[f"{nm}_frozen"] - r[f"{nm}_damped"]) / (r[f"{nm}_frozen"] - r[f"{nm}_oracle"]) for nm in PHYS}
    # month-cluster bootstrap for GC
    cl, ncl = np.unique(mid[o_va], return_inverse=True)[1], len(np.unique(mid[o_va]))
    e2 = {k: (p - obs) ** 2 for k, p in P.items() if k.endswith(("frozen", "damped", "oracle"))}
    rng = np.random.default_rng(SEED); Wb = rng.multinomial(ncl, np.full(ncl, 1 / ncl), size=B_BOOT).astype(float)
    cnt = np.bincount(cl, minlength=ncl).astype(float); bsr = {}
    for k, e in e2.items():
        sums = np.stack([np.bincount(cl, e[:, h], ncl) for h in range(H)], 1); bsr[k] = np.sqrt((Wb @ sums) / (Wb @ cnt)[:, None])
    gcb = {nm: (bsr[f"{nm}_frozen"] - bsr[f"{nm}_damped"]) / (bsr[f"{nm}_frozen"] - bsr[f"{nm}_oracle"]) for nm in PHYS}
    return dict(T=Ts, rmse=r, rmse_storm=rs, gc=gc, gc_ci={k: np.nanpercentile(v, [2.5, 97.5], axis=0) for k, v in gcb.items()},
                n_tr=len(o_tr), n_va=len(o_va))

for lag in sorted({0, LAG}):
    BASE[lag] = baseline_block(lag); B_ = BASE[lag]
    print(f"\n=== lag={lag}  origins train {B_['n_tr']:,} / val {B_['n_va']:,}   fitted T (h): { {k: round(v, 2) for k, v in B_['T'].items()} }")
    tab = pd.DataFrame({k: v[[0, 2, 5, 11]] for k, v in B_["rmse"].items()}, index=["h=1", "h=3", "h=6", "h=12"]).T.round(2)
    tabs = pd.DataFrame({k: v[[0, 2, 5, 11]] for k, v in B_["rmse_storm"].items()}, index=["h=1", "h=3", "h=6", "h=12"]).T.round(2)
    print("RMSE (nT), all origins\n", tab, "\nRMSE (nT), storm targets (Dst<=-50)\n", tabs)
    for nm in PHYS:
        lo, hi = B_["gc_ci"][nm]
        print(f"GC damped [{nm}]:", {f"h={h}": f"{B_['gc'][nm][h-1]:.2f} [{lo[h-1]:.2f},{hi[h-1]:.2f}]" for h in (1, 3, 6, 12)})

# gate vs notebook-03 table (lag 0 = the notebook-03 convention)
r0, bad = BASE[0]["rmse"], []
for key, ref in PRIOR_VAL.items():
    ours = {"persist": "persist", "burton_frozen": "burton_frozen", "burton_oracle": "burton_oracle",
            "om2000_frozen": "om2000_frozen", "om2000_oracle": "om2000_oracle"}[key]
    for h, val in ref.items():
        if abs(r0[ours][h - 1] / val - 1) > .05: bad.append((key, h, round(r0[ours][h - 1], 2), val))
print("\nGATE vs notebook-03 baselines_val:", "OK (all within 5%)" if not bad else f"CHECK {bad}")
""")
code(r"""
B0 = BASE[0]; hs = np.arange(1, H + 1)
fig, ax = plt.subplots(1, 3, figsize=(16, 4.4))
sty = {"persist": ("k", "--"), "burton_frozen": ("#1f77b4", ":"), "burton_damped": ("#1f77b4", "-"), "burton_oracle": ("#1f77b4", "-."),
       "om2000_frozen": ("#d62728", ":"), "om2000_damped": ("#d62728", "-"), "om2000_oracle": ("#d62728", "-.")}
for k, (c, ls) in sty.items(): ax[0].plot(hs, B0["rmse"][k], color=c, ls=ls, label=k)
ax[0].set_title("Val RMSE vs horizon (all origins)"); ax[0].set_xlabel("h (hours)"); ax[0].set_ylabel("nT"); ax[0].legend(fontsize=7, ncol=2)
for k, (c, ls) in sty.items(): ax[1].plot(hs, B0["rmse_storm"][k], color=c, ls=ls)
ax[1].set_title("Val RMSE, storm targets (Dst ≤ −50)"); ax[1].set_xlabel("h (hours)")
for nm, c in (("burton", "#1f77b4"), ("om2000", "#d62728")):
    lo, hi = B0["gc_ci"][nm]; ax[2].plot(hs, B0["gc"][nm], color=c, label=nm); ax[2].fill_between(hs, lo, hi, color=c, alpha=.2)
ax[2].axhline(0, color="k", lw=.8); ax[2].set_title("GC of damped persistence (to be beaten by NN driver)"); ax[2].set_xlabel("h (hours)"); ax[2].legend()
fig.tight_layout(); fig.savefig(FIG / "04_driver_baselines.png", dpi=200, bbox_inches="tight"); plt.show()

fig, ax = plt.subplots(figsize=(5.5, 3.6)); ax.plot(np.arange(49), a_, "o-", ms=3, label="empirical $\\rho_v(h)$")
ax.plot(np.arange(49), np.exp(-np.arange(49) / T_acf), "r--", label=f"$e^{{-h/T}}$, T={T_acf:.1f} h"); ax.set_xlabel("lag h"); ax.set_title("$VB_s$ autocorrelation"); ax.legend()
fig.tight_layout(); fig.savefig(FIG / "04_vbs_acf.png", dpi=200, bbox_inches="tight"); plt.show()
""")

md("## 9 · Save (provenance-stamped) and summary to paste back")
code(r"""
TAB.to_csv(RES / "04_burton_map_bins.csv", index=False); cyc.to_csv(RES / "04_cycle_stability.csv", index=False)
out = dict(
    stamp=prov.stamp(ROOT, [PQ], seed=SEED, extra=dict(B_boot=B_BOOT, lag=LAG, strict_excluded_frac=float(imp.mean()), miss_cols=mc)),
    lag_scan=lagtab.to_dict("records"), lag=LAG, tau_curve_fit={k: {kk: (vv.tolist() if isinstance(vv, np.ndarray) else float(vv)) for kk, vv in d.items()} for k, d in rows.items()},
    const_burton_by_regime={k: dict(d=v_.d, Ec=v_.Ec, tau=v_.tau_h) for k, v_ in fits.items()},
    recovery_tau=dict(tau=float(bm.tau_from_a(a0)), ci=[float(np.nanpercentile(tau_rec, 2.5)), float(np.nanpercentile(tau_rec, 97.5))], n=int(m.sum())),
    one_step={k: v_.to_dict() for k, v_ in OS.items()}, T_acf=float(T_acf),
    damping={str(l): dict(T=b["T"], gc={k: v_.tolist() for k, v_ in b["gc"].items()}, rmse={k: v_.tolist() for k, v_ in b["rmse"].items()},
                          rmse_storm={k: v_.tolist() for k, v_ in b["rmse_storm"].items()}) for l, b in BASE.items()})
(RES / "04_burton_map.json").write_text(json.dumps(out, indent=2, default=float))

print("=== PASTE BACK ===")
print("lag", LAG, "| strict-excluded", f"{imp.mean():.2%}", "| lock", "ok")
print("bins (n, tau_iv[lo,hi], tau_om):")
print(TAB[["bin", "n", "tau_ols", "tau_iv", "tau_iv_lo", "tau_iv_hi", "tau_om", "q_ols", "q_om"]].round(2).to_string(index=False))
print("tau curve (iv):", out["tau_curve_fit"]["iv"]); print("recovery tau:", out["recovery_tau"]); print("T_acf", round(T_acf, 1), "T_fit", {k: round(v, 2) for k, v in BASE[0]["T"].items()})
print("cycle flags:", cyc.loc[cyc.flag, "bin"].tolist())
print({k: [round(x, 2) for x in BASE[0]["gc"][k][[2, 5, 11]]] for k in PHYS}, "<- GC damped at h=3,6,12")
""")

nb["cells"] = C
nb["metadata"]["kernelspec"] = {"display_name": "Python 3 (.venv)", "language": "python", "name": "python3"}
out = Path(__file__).resolve().parents[1] / "notebooks" / "04_empirical_burton_map.ipynb"
out.parent.mkdir(exist_ok=True)
nbf.write(nb, out)
print("wrote", out)
