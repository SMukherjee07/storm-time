"""Empirical Burton map + driver-forecast baselines (notebook 04).

Exact discretisation of  dD*/dt = Q - D*/tau  with piecewise-constant (Q, tau) over dt:
    D*_{t+1} = a D*_t + b,   a = exp(-dt/tau),   b = Q tau (1 - a).
Within a driving bin k, regress D*_{t+1} on D*_t  =>  slope a_k, intercept b_k  =>
    tau_k = -dt / ln a_k,   Q_k = b_k / (tau_k (1 - a_k)).

Estimators: OLS and an errors-in-variables IV (instrument D*_{t-1}); uncertainty by
cluster (calendar-month) bootstrap on sufficient statistics (fast, exact resampling).
No dependency on other stormtime modules. Real data only (tests use fixtures).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares, minimize_scalar

# --- O'Brien & McPherron (2000, JGR 105, 7707) constants: checked against the paper text/abstract ---
B_P, C_P = 7.26, 11.0                 # Dst* = Dst - B_P*sqrt(P_nPa) + C_P
OM_Q0, OM_EC = -4.4, 0.49             # Q = -4.4 (VBs - 0.49)+  [nT/h]
OM_A, OM_B, OM_C = 2.40, 9.74, 4.69   # tau = 2.40 exp(9.74/(4.69+VBs)) [h]

EDGES = np.array([0, .25, .5, 1, 2, 3, 4, 6, 8, 12, 20, np.inf])  # VBs bin edges, mV/m
NS = 9  # sufficient statistics per (cluster, bin)


# ----------------------------------------------------------------------------- binning
def bin_index(v, edges=EDGES):
    """Bin 0 = {v == 0}; bin j>=1 = (edges[j-1], edges[j]]."""
    k = np.searchsorted(edges, v, side="left")
    return np.clip(k, 0, len(edges) - 1)


def bin_labels(edges=EDGES):
    out = ["0"]
    for lo, hi in zip(edges[:-1], edges[1:]):
        out.append(f"({lo:g},{'inf' if np.isinf(hi) else format(hi, 'g')}]")
    return out


def shift(a, k):
    """out[t] = a[t+k] (NaN padded)."""
    a = np.asarray(a, float)
    out = np.full_like(a, np.nan)
    if k > 0:
        out[:-k] = a[k:]
    elif k < 0:
        out[-k:] = a[:k]
    else:
        out[:] = a
    return out


def build_pairs(dstar, vbs, lag=0):
    """Transition pairs t -> t+1. Driver for the step is vbs[t+lag]. Returns t, x=D_t, y=D_{t+1}, z=D_{t-1}, v."""
    x = np.asarray(dstar, float)
    y, z, v = shift(x, 1), shift(x, -1), shift(vbs, lag)
    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(z) & np.isfinite(v)
    t = np.nonzero(ok)[0]
    return t, x[t], y[t], z[t], v[t]


def suff_stats(x, y, z, v, cluster, n_clusters, edges=EDGES):
    """(n_clusters, K, NS): n, Sx, Sy, Sxx, Sxy, Syy, Sz, Szx, Szy."""
    K = len(edges)
    key = cluster * K + bin_index(v, edges)
    cols = [np.ones_like(x), x, y, x * x, x * y, y * y, z, z * x, z * y]
    S = np.stack([np.bincount(key, weights=c, minlength=n_clusters * K) for c in cols], -1)
    return S.reshape(n_clusters, K, NS)


# ----------------------------------------------------------------------------- estimators
def tau_from_a(a, dt=1.0):
    a = np.asarray(a, float)
    ok = (a > 0) & (a < 1)
    return np.where(ok, -dt / np.log(np.where(ok, a, 0.5)), np.nan)


def q_from_ab(a, b, dt=1.0):
    tau = tau_from_a(a, dt)
    return b / (tau * (1.0 - a))


def estimate(S, min_n=30, dt=1.0):
    """Per-bin estimates from sufficient statistics S[..., K, NS] (leading dims allowed)."""
    n = S[..., 0]
    with np.errstate(all="ignore"):
        mx, my, mz = S[..., 1] / n, S[..., 2] / n, S[..., 6] / n
        Sxx = S[..., 3] - n * mx**2
        Sxy = S[..., 4] - n * mx * my
        Syy = S[..., 5] - n * my**2
        Szx = S[..., 7] - n * mz * mx
        Szy = S[..., 8] - n * mz * my
        a_ols = Sxy / Sxx
        b_ols = my - a_ols * mx
        sse = Syy - a_ols * Sxy
        sig = np.sqrt(sse / (n - 2))
        se_a = sig / np.sqrt(Sxx)
        a_iv = Szy / Szx
        b_iv = my - a_iv * mx
        sd_x = np.sqrt(Sxx / n)
        ident = np.sqrt(Sxx) / sig          # = 1 / SE(a): identifiability ratio
    bad = ~(n >= min_n)
    out = dict(n=n, sd_x=sd_x, sigma=sig, se_a=se_a, ident=ident,
               a_ols=a_ols, b_ols=b_ols, a_iv=a_iv, b_iv=b_iv)
    for k in list(out):
        if k != "n":
            out[k] = np.where(bad, np.nan, out[k])
    for est in ("ols", "iv"):
        a, b = out[f"a_{est}"], out[f"b_{est}"]
        out[f"tau_{est}"] = tau_from_a(a, dt)
        out[f"q_{est}"] = q_from_ab(a, b, dt)
    with np.errstate(all="ignore"):   # delta method: dtau/da = 1/(a ln^2 a)
        out["se_tau_delta"] = out["se_a"] / (out["a_ols"] * np.log(out["a_ols"]) ** 2)
    return out


def cluster_bootstrap(S, B=500, seed=0, min_n=30, dt=1.0):
    """Resample clusters (axis 0 of S) with replacement; returns estimate() dict with leading dim B."""
    C = S.shape[0]
    rng = np.random.default_rng(seed)
    W = rng.multinomial(C, np.full(C, 1.0 / C), size=B).astype(float)
    return estimate(np.einsum("bc,cks->bks", W, S), min_n=min_n, dt=dt)


def ci(draws, lo=2.5, hi=97.5):
    """(median, lo, hi, valid_fraction) along axis 0, NaN-safe."""
    valid = np.isfinite(draws).mean(0)
    with np.errstate(all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            p = np.nanpercentile(draws, [50, lo, hi], axis=0)
    return p[0], p[1], p[2], valid


def bin_means(v, edges=EDGES):
    k = bin_index(v, edges)
    K = len(edges)
    n = np.bincount(k, minlength=K)
    with np.errstate(all="ignore"):
        return n, np.bincount(k, weights=v, minlength=K) / n


# ----------------------------------------------------------------------------- OM2000 reference
def om2000_tau(v):
    return OM_A * np.exp(OM_B / (OM_C + np.asarray(v, float)))


def om2000_q(v):
    return OM_Q0 * np.maximum(np.asarray(v, float) - OM_EC, 0.0)


def om2000_binned(v, edges=EDGES):
    """Bin-averaged (a, b) implied by OM2000 over the actual v distribution, plus implied tau, Q."""
    k = bin_index(v, edges)
    K = len(edges)
    tau, q = om2000_tau(v), om2000_q(v)
    a = np.exp(-1.0 / tau)
    b = q * tau * (1 - a)
    n = np.bincount(k, minlength=K)
    with np.errstate(all="ignore"):
        am, bm = np.bincount(k, weights=a, minlength=K) / n, np.bincount(k, weights=b, minlength=K) / n
    return dict(a=am, b=bm, tau=tau_from_a(am), q=q_from_ab(am, bm))


def fit_tau_curve(v, tau, sigma_log, x0=(OM_A, OM_B, OM_C)):
    """Fit log tau = log A + B/(C+v) by weighted least squares; returns (A,B,C) or NaNs."""
    v, tau, s = map(np.asarray, (v, tau, sigma_log))
    ok = np.isfinite(v) & np.isfinite(tau) & np.isfinite(s) & (tau > 0)
    if ok.sum() < 4:
        return np.full(3, np.nan)
    v, lt, s = v[ok], np.log(tau[ok]), np.maximum(s[ok], 0.02)
    f = lambda p: (np.log(p[0]) + p[1] / (p[2] + v) - lt) / s
    r = least_squares(f, x0, bounds=([0.05, 0.1, 0.05], [100, 300, 100]))
    return r.x


# ----------------------------------------------------------------------------- physics models
@dataclass
class ConstBurton:
    d: float
    Ec: float
    tau_h: float

    def q(self, v):
        return -self.d * np.maximum(v - self.Ec, 0.0)

    def tau(self, v):
        return np.full_like(np.asarray(v, float), self.tau_h)


class OM2000:
    q = staticmethod(om2000_q)
    tau = staticmethod(om2000_tau)


def exact_step(D, Q, tau, dt=1.0):
    a = np.exp(-dt / tau)
    return a * D + Q * tau * (1.0 - a)


def rollout(D0, v_path, phys, dt=1.0):
    """D0 (N,), v_path (N,H) = driver used at each step -> D*_hat (N,H)."""
    D, out = np.asarray(D0, float).copy(), np.empty_like(v_path, dtype=float)
    for k in range(v_path.shape[1]):
        v = v_path[:, k]
        D = exact_step(D, phys.q(v), phys.tau(v), dt)
        out[:, k] = D
    return out


def driver_paths(vbs, origins, H, lag=0, mode="oracle", T=None):
    """Driver used at step k=1..H (D_{i+k-1} -> D_{i+k}) is record i+(k-1)+lag.
    Records with offset <= 0 are known at origin i. Unknown ones: oracle | frozen | damped | zero."""
    n = len(vbs)
    j = np.arange(H) + lag
    true = vbs[np.clip(origins[:, None] + j[None, :], 0, n - 1)]
    if mode == "oracle":
        return true
    v0 = vbs[origins][:, None]
    jj = np.maximum(j, 0)[None, :]
    fut = {"frozen": np.broadcast_to(v0, true.shape),
           "damped": v0 * np.exp(-jj / (T if T else 1.0)),
           "zero": np.zeros_like(true)}[mode]
    return np.where((j <= 0)[None, :], true, fut)


def forecast_dst(dstar, sqrtp, vbs, origins, H, phys, lag=0, mode="oracle", T=None):
    """Dst_hat (N,H) for targets i+1..i+H. Pressure: true at target if oracle, else frozen at origin."""
    n = len(dstar)
    Dh = rollout(dstar[origins], driver_paths(vbs, origins, H, lag, mode, T), phys)
    if mode == "oracle":
        sp = sqrtp[np.clip(origins[:, None] + np.arange(1, H + 1)[None, :], 0, n - 1)]
    else:
        sp = np.broadcast_to(sqrtp[origins][:, None], Dh.shape)
    return Dh + B_P * sp - C_P


def valid_origins(start, end, L=96, H=12):
    """Origins i with whole span [i-L+1, i+H] inside index range [start, end). (purge rule)"""
    return np.arange(start + L - 1, end - H)


def common_mask(origins, H, lag, dstar, sqrtp, vbs, dst):
    n = len(dstar)
    ah = origins[:, None] + np.arange(1, H + 1)[None, :]
    ok = np.isfinite(dstar[origins]) & np.isfinite(sqrtp[origins]) & np.isfinite(vbs[origins])
    ok &= np.isfinite(dst[np.clip(ah, 0, n - 1)]).all(1)
    ok &= np.isfinite(sqrtp[np.clip(ah, 0, n - 1)]).all(1)
    jv = origins[:, None] + (np.arange(H) + lag)[None, :]
    ok &= np.isfinite(vbs[np.clip(jv, 0, n - 1)]).all(1)
    return ok


def rmse_by_h(pred, obs, storm_thr=None):
    """RMSE per horizon; if storm_thr given, only rows/horizons where obs <= storm_thr."""
    err2 = (pred - obs) ** 2
    if storm_thr is None:
        return np.sqrt(err2.mean(0))
    m = obs <= storm_thr
    return np.sqrt(np.where(m, err2, 0).sum(0) / np.maximum(m.sum(0), 1))


def fit_damping_T(dstar, sqrtp, vbs, dst, origins, H, phys, lag=0, bounds=(0.2, 200.0)):
    """1-parameter fit of T in v(i+j)=v_i exp(-j/T): minimise mean-over-h Dst RMSE (train only)."""
    obs = dst[origins[:, None] + np.arange(1, H + 1)[None, :]]

    def obj(logT):
        p = forecast_dst(dstar, sqrtp, vbs, origins, H, phys, lag, "damped", np.exp(logT))
        return rmse_by_h(p, obs).mean()

    r = minimize_scalar(obj, bounds=tuple(np.log(bounds)), method="bounded", options=dict(xatol=1e-3))
    return float(np.exp(r.x)), float(r.fun)


def fit_burton_onestep(x, y, v, f_scale=3.0, x0=(2.5, 0.3, 12.0)):
    """Constant-tau Burton one-step fit (soft-L1). Returns ConstBurton, rmse, n."""
    def res(p):
        d, Ec, tau = p
        a = np.exp(-1.0 / tau)
        return a * x - d * np.maximum(v - Ec, 0.0) * tau * (1 - a) - y

    r = least_squares(res, x0, bounds=([0, 0, 1], [20, 3, 100]), loss="soft_l1", f_scale=f_scale)
    return ConstBurton(*r.x), float(np.sqrt(np.mean(res(r.x) ** 2))), int(len(x))


def acf(v, max_lag=48):
    """Pairwise-complete autocorrelation of a series with NaNs."""
    out = np.empty(max_lag + 1)
    for h in range(max_lag + 1):
        a, b = v[: len(v) - h], v[h:]
        m = np.isfinite(a) & np.isfinite(b)
        out[h] = np.corrcoef(a[m], b[m])[0, 1]
    return out


# ----------------------------------------------------------------------------- OLS with cluster bootstrap (diagnostics, nb 04b)
def gram_stats(X, y, cl, ncl):
    """Per-cluster X'X (ncl,p,p) and X'y (ncl,p)."""
    p = X.shape[1]
    G, g = np.zeros((ncl, p, p)), np.zeros((ncl, p))
    for i in range(p):
        g[:, i] = np.bincount(cl, X[:, i] * y, ncl)
        for j in range(i, p):
            G[:, i, j] = G[:, j, i] = np.bincount(cl, X[:, i] * X[:, j], ncl)
    return G, g


def ols_boot(G, g, B=500, seed=0):
    """Point estimate and (B,p) cluster-bootstrap draws of OLS coefficients."""
    beta = np.linalg.solve(G.sum(0), g.sum(0))
    C = G.shape[0]
    W = np.random.default_rng(seed).multinomial(C, np.full(C, 1.0 / C), size=B).astype(float)
    Gb, gb = np.einsum("bc,cij->bij", W, G), np.einsum("bc,ci->bi", W, g)
    return beta, np.linalg.solve(Gb, gb[..., None])[..., 0]


def ar2_timescales(phi1, phi2, dt=1.0):
    """Roots of l^2 - phi1 l - phi2 = 0 -> (tau_slow, tau_fast); NaN if complex or outside (0,1)."""
    phi1, phi2 = np.asarray(phi1, float), np.asarray(phi2, float)
    disc = phi1**2 + 4 * phi2
    with np.errstate(all="ignore"):
        s = np.sqrt(np.where(disc >= 0, disc, np.nan))
        r1, r2 = (phi1 + s) / 2, (phi1 - s) / 2
    return tau_from_a(np.maximum(r1, r2), dt), tau_from_a(np.minimum(r1, r2), dt)
