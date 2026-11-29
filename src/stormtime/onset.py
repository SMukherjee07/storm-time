"""Onset-conditioned event metrics (numpy/pandas only).

Hourly exceedance TSS mostly rewards 'storm already in progress at the origin' (persistence is hard to beat).
Here only origins that are NOT yet in a storm (Dst_i > thr) are scored, so persistence has POD = 0 by construction
and any skill is genuine onset/intensification forecasting.
  'exact'  : event = obs[i+h] <= thr ; forecast = pred[i+h] <= thr
  'window' : event = min(obs[i+1..i+h]) <= thr ; forecast = min(pred[i+1..i+h]) <= thr
Also: peak depth / timing error per qualifying origin, binned by lead-to-peak, bootstrapped by event."""
from __future__ import annotations

import numpy as np
import pandas as pd

H = 12


def _scores(h, m, f, n):
    with np.errstate(all="ignore"):
        pod, pofd = h / (h + m), f / (f + n)
        return dict(POD=pod, FAR=f / (h + f), CSI=h / (h + m + f), TSS=pod - pofd)


def _counts(pred_ev, obs_ev, cl, C):
    return [np.bincount(cl, x.astype(float), C) for x in (pred_ev & obs_ev, ~pred_ev & obs_ev, pred_ev & ~obs_ev, ~pred_ev & ~obs_ev)]


def exceed_scores(pred_ev, obs_ev, mid, B=300, seed=0):
    """POD/FAR/CSI/TSS + month-cluster bootstrap CI of TSS for boolean forecast/observation arrays."""
    u, cl = np.unique(mid, return_inverse=True)
    C = len(u)
    c = _counts(pred_ev, obs_ev, cl, C)
    s = _scores(*[x.sum() for x in c])
    W = np.random.default_rng(seed).multinomial(C, np.full(C, 1.0 / C), size=B).astype(float)
    bt = _scores(*[W @ x for x in c])["TSS"]
    s["TSS_lo"], s["TSS_hi"] = (np.nanpercentile(bt, 2.5), np.nanpercentile(bt, 97.5)) if np.isfinite(bt).any() else (np.nan, np.nan)
    return s


def onset_table(P, obs, dst0, mid, thr_list=(-50, -100), hs=(3, 6, 12), B=300, offset=0.0):
    """Rows: thr, definition, h, model, scores. Only origins with dst0 > thr. `offset` shifts the forecast threshold (dev-tuned cut)."""
    rows = []
    for thr in thr_list:
        pre = dst0 > thr
        for h in hs:
            o_ex, o_win = obs[pre, h - 1] <= thr, obs[pre, :h].min(1) <= thr
            for k, p in P.items():
                p = p[pre]
                for dfn, oo, pp in (("exact", o_ex, p[:, h - 1] <= thr + offset), ("window", o_win, p[:, :h].min(1) <= thr + offset)):
                    s = exceed_scores(pp, oo, mid[pre], B)
                    rows.append(dict(thr=thr, defn=dfn, h=h, model=k, n_origins=int(pre.sum()), n_obs_events=int(oo.sum()), **s))
    return pd.DataFrame(rows)


def rebuild_series(idx, obs):
    g = (idx[:, None] + np.arange(1, H + 1)[None, :]).ravel()
    u, first = np.unique(g, return_index=True)
    return u, obs.ravel()[first]


def event_ids(idx, obs, thr, gap=24):
    """Observed events (hours <= thr merged if gap <= `gap` h). Returns (hours, event id per hour)."""
    u, v = rebuild_series(idx, obs)
    hh = u[v <= thr]
    return hh, (np.r_[0, np.cumsum(np.diff(hh) > gap)] if len(hh) else np.zeros(0, int))


def peak_table(P, obs, dst0, idx, thr=-50, B=300, seed=0):
    """Peak-depth and timing error for origins not yet in a storm whose next 12 h contain an observed storm.
    depth_err = min(pred) - min(obs) (nT, negative = forecast too deep); timing_err = argmin(pred) - argmin(obs) (h)."""
    q = (dst0 > thr) & (obs.min(1) <= thr)
    lead = obs[q].argmin(1) + 1
    hh, eid = event_ids(idx, obs, thr)
    ev = eid[np.searchsorted(hh, idx[q] + lead)] if len(hh) else np.zeros(q.sum(), int)
    bins = [("1-3 h", 1, 3), ("4-6 h", 4, 6), ("7-12 h", 7, 12)]
    rng = np.random.default_rng(seed)
    rows = []
    for k, p in P.items():
        pq = p[q]
        d, t = pq.min(1) - obs[q].min(1), (pq.argmin(1) + 1) - lead
        for name, lo, hi in bins:
            m = (lead >= lo) & (lead <= hi)
            if not m.any():
                continue
            u, cl = np.unique(ev[m], return_inverse=True)
            W = rng.multinomial(len(u), np.full(len(u), 1.0 / len(u)), size=B).astype(float)
            n = np.bincount(cl, minlength=len(u)).astype(float)
            md = (W @ np.bincount(cl, np.abs(d[m]), len(u))) / (W @ n)
            mt = (W @ np.bincount(cl, np.abs(t[m]), len(u))) / (W @ n)
            rows.append(dict(thr=thr, model=k, lead_to_peak=name, n_origins=int(m.sum()), n_events=int(len(u)),
                             depth_bias=d[m].mean(), depth_MAE=np.abs(d[m]).mean(), depth_MAE_lo=np.percentile(md, 2.5), depth_MAE_hi=np.percentile(md, 97.5),
                             timing_MAE_h=np.abs(t[m]).mean(), timing_lo=np.percentile(mt, 2.5), timing_hi=np.percentile(mt, 97.5)))
    return pd.DataFrame(rows)


def klass(x):
    """0 quiet >-30, 1 weak, 2 moderate, 3 intense <=-100."""
    return np.digitize(-np.asarray(x), [30, 50, 100])


def confusion(pred, obs):
    cm = np.zeros((4, 4), int)
    np.add.at(cm, (klass(obs), klass(pred)), 1)
    return cm


def roc_curve(pred, obs, dst0, mid, thr, h, offsets=np.arange(-60, 160, 4.0), B=200, seed=0):
    """Threshold-free onset skill: sweep the forecast threshold thr+offset, window definition, origins with dst0 > thr.
    Returns POD/POFD/TSS curves, AUC and month-cluster bootstrap CI of AUC, max TSS (in-sample over the sweep: equal footing across models)."""
    pre = dst0 > thr
    ev = obs[pre, :h].min(1) <= thr
    sc = pred[pre, :h].min(1)
    u, cl = np.unique(mid[pre], return_inverse=True)
    C = len(u)
    cnt = np.stack([np.stack([np.bincount(cl, x.astype(float), C) for x in ((sc <= thr + o) & ev, ~(sc <= thr + o) & ev, (sc <= thr + o) & ~ev, ~(sc <= thr + o) & ~ev)]) for o in offsets], -1)  # (4,C,O)

    def curve(c):
        hit, miss, fa, cn = c
        pod, pofd = hit / np.maximum(hit + miss, 1), fa / np.maximum(fa + cn, 1)
        return pod, pofd

    def auc(pod, pofd):
        x, y = np.r_[0, pofd, 1], np.r_[0, pod, 1]
        o = np.argsort(x, kind="stable")
        return float((getattr(np, "trapezoid", None) or np.trapz)(y[o], x[o]))
    pod, pofd = curve(cnt.sum(1))
    W = np.random.default_rng(seed).multinomial(C, np.full(C, 1.0 / C), size=B).astype(float)
    aucs = [auc(*curve(np.einsum("bc,kco->kbo", W[i:i + 1], cnt)[:, 0])) for i in range(B)]
    tss = pod - pofd
    return dict(pod=pod, pofd=pofd, tss=tss, auc=auc(pod, pofd), auc_lo=float(np.percentile(aucs, 2.5)), auc_hi=float(np.percentile(aucs, 97.5)),
                tss_max=float(tss.max()), offset_at_max=float(offsets[int(tss.argmax())]), n_events=int(ev.sum()))
