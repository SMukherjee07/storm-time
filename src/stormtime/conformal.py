"""Adaptive conformal inference (Gibbs & Candes 2021), Mondrian by predicted storm class, per lead time h.
Streaming with the true feedback delay: the target of origin i is revealed at i+h, so row j updates the state only
once a later origin t has idx_t >= idx_j + h.  Scores are |y - pred|; the interval is pred +- q_class.
State (alpha_t per class + last `window` resolved scores per class) is serialisable so the dev OOF stream can be
continued, frozen at test time, onto the test stream."""
from __future__ import annotations

from collections import deque

import numpy as np

from .onset import klass

K = 4


def new_state(alpha=0.1, window=3000):
    return dict(alpha=[alpha] * K, scores=[[] for _ in range(K)], window=window)


def _q(sc, a, minn):
    n = len(sc)
    if n < minn:
        return np.inf
    if a >= 1:
        return 0.0
    k = int(np.ceil((1 - a) * (n + 1)))
    if k > n:
        return float(sc.max())                      # capped instead of +inf
    return float(np.partition(sc, k - 1)[k - 1])


def run_aci(pred, y, idx, h, alpha=0.1, gamma=0.01, state=None, minn=100):
    """Returns dict(q (N,), valid (N,), state). Rows are processed in time (idx) order; arrays keep the caller's order."""
    st = new_state(alpha) if state is None else state
    W = st["window"]
    a = np.array(st["alpha"], float)
    buf = [deque(s, maxlen=W) for s in st["scores"]]
    order = np.argsort(idx, kind="stable")
    cls = klass(pred)
    q = np.full(len(pred), np.inf)
    pend = deque()

    def resolve(j):
        c = cls[j]
        s = abs(y[j] - pred[j])
        a[c] += gamma * (alpha - float(s > q[j]))
        buf[c].append(s)

    for t in order:
        while pend and idx[pend[0]] + h <= idx[t]:
            resolve(pend.popleft())
        c = cls[t]
        q[t] = _q(np.fromiter(buf[c], float, len(buf[c])), a[c], minn)
        pend.append(t)
    while pend:
        resolve(pend.popleft())
    return dict(q=q, valid=np.isfinite(q), state=dict(alpha=a.tolist(), scores=[list(b) for b in buf], window=W))


def coverage(pred, y, q, valid, mid, B=300, seed=0):
    """Overall / storm (y<=-50) / per-predicted-class coverage with month-cluster bootstrap CIs, and mean width."""
    hit = np.abs(y - pred) <= q
    u, cl = np.unique(mid, return_inverse=True)
    C = len(u)
    Wb = np.random.default_rng(seed).multinomial(C, np.full(C, 1.0 / C), size=B).astype(float)
    pc = klass(pred)
    out = {}
    for name, m in [("all", valid), ("storm", valid & (y <= -50))] + [(f"pred_class{c}", valid & (pc == c)) for c in range(K)]:
        if m.sum() == 0:
            continue
        num, den = np.bincount(cl, (hit & m).astype(float), C), np.bincount(cl, m.astype(float), C)
        bs = (Wb @ num) / np.maximum(Wb @ den, 1)
        out[name] = dict(cov=float(num.sum() / den.sum()), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)),
                         width=float(2 * q[m].mean()), n=int(m.sum()))
    return out


def select_gamma(pred, y, idx, hs=(3, 6, 12), grid=(0.002, 0.005, 0.01, 0.02), alpha=0.1, minrows=200):
    """gamma minimising mean |class coverage - (1-alpha)| over the Mondrian classes and given leads (dev OOF only)."""
    best, best_s = grid[0], np.inf
    for g in grid:
        dev = []
        for h in hs:
            r = run_aci(pred[:, h - 1], y[:, h - 1], idx, h, alpha, g)
            pc = klass(pred[:, h - 1])
            for c in range(K):
                m = r["valid"] & (pc == c)
                if m.sum() >= minrows:
                    dev.append(abs((np.abs(y[m, h - 1] - pred[m, h - 1]) <= r["q"][m]).mean() - (1 - alpha)))
        s = float(np.mean(dev)) if dev else np.inf
        if s < best_s:
            best, best_s = g, s
    return best, best_s
