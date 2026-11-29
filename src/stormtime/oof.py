"""Pooled out-of-fold (OOF) predictions from results/cv + leave-fold-out stacking. numpy/scipy only."""
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.optimize import nnls

H = 12
LEARNED = (":tcn", ":lstm", ":mlp", ":coupled")           # forecasters that use only information available at the origin


def load_oof(root, require_all_folds=True):
    files = sorted((Path(root) / "results" / "cv").glob("*/*_f*_s*.npz"))
    runs, fd = {}, {}
    for f in files:
        z = np.load(f)
        fold, tag = int(f.stem.split("_f")[1].split("_")[0]), f.parent.name
        fd.setdefault(fold, dict(idx=z["idx"], obs=z["obs"], dst0=z["dst0"], mid=z["mid"]))
        assert np.array_equal(fd[fold]["idx"], z["idx"]), f"eval rows differ across runs in fold {fold}"
        for k in z.files:
            if k.startswith("p_"):
                runs.setdefault((tag, k[2:]), {}).setdefault(fold, []).append(z[k])
    order = sorted(fd)
    cat = lambda n: np.concatenate([fd[k][n] for k in order])
    fold_id = np.concatenate([np.full(len(fd[k]["idx"]), k) for k in order])
    P = {}
    for (tag, name), d in runs.items():
        if sorted(d) != order:
            print(f"[skip] {tag}:{name}: folds {sorted(d)} incomplete")
            continue
        P[f"{tag}:{name}"] = np.concatenate([np.mean(d[k], 0) for k in order])
    obs, dst0 = cat("obs"), cat("dst0")
    P["persistence"] = np.repeat(dst0[:, None], H, 1)
    return dict(obs=obs, dst0=dst0, mid=cat("mid"), idx=cat("idx"), fold=fold_id, P=P)


def storm_w(obs):
    return 1.0 + np.maximum(-obs / 50.0, 0) ** 1.5


def stack_cv(names, P, obs, fold, storm=True):
    """Per-horizon non-negative least squares over `names` (+persistence), fit on the other folds, predict the held-out fold.
    Returns (stacked OOF (N,H), mean weights (H,K), final weights fit on all folds (H,K))."""
    X = np.stack([P[n] for n in names], -1)                           # (N,H,K)
    out = np.zeros(obs.shape)
    W_f = {f: np.zeros((H, X.shape[-1])) for f in np.unique(fold)}
    for h in range(H):
        sw = np.sqrt(storm_w(obs[:, h])) if storm else np.ones(len(obs))
        for f in np.unique(fold):
            tr, te = fold != f, fold == f
            w, _ = nnls(X[tr, h] * sw[tr, None], obs[tr, h] * sw[tr])
            W_f[f][h] = w
            out[te, h] = X[te, h] @ w
    wfin = np.stack([nnls(X[:, h] * (np.sqrt(storm_w(obs[:, h])) if storm else 1)[:, None] if storm else X[:, h],
                          obs[:, h] * (np.sqrt(storm_w(obs[:, h])) if storm else 1))[0] for h in range(H)])
    return out, np.mean([W_f[f] for f in W_f], 0), wfin


def build(root, learned=LEARNED):
    d = load_oof(root)
    P = d["P"]
    names = [k for k in P if k.endswith(learned)] + ["persistence"]
    P["avg_learned"] = np.mean([P[k] for k in names if k != "persistence"], 0)
    P["stack"], wmean, wfin = stack_cv(names, P, d["obs"], d["fold"], storm=True)
    P["stack_unweighted"], _, _ = stack_cv(names, P, d["obs"], d["fold"], storm=False)
    d.update(stack_names=names, stack_w=wmean, stack_w_final=wfin)
    return d


def rmse(p, obs, storm=False):
    e2 = (p - obs) ** 2
    if not storm:
        return np.sqrt(e2.mean(0))
    m = obs <= -50
    return np.sqrt(np.where(m, e2, 0).sum(0) / np.maximum(m.sum(0), 1))


def boot(P, obs, mid, B=300, seed=0, storm=False):
    u, cl = np.unique(mid, return_inverse=True)
    C = len(u)
    W = np.random.default_rng(seed).multinomial(C, np.full(C, 1.0 / C), size=B).astype(float)
    out = {}
    for k, p in P.items():
        e2 = (p - obs) ** 2
        m = (obs <= -50) if storm else np.ones_like(e2, bool)
        num = np.stack([np.bincount(cl, np.where(m[:, h], e2[:, h], 0), C) for h in range(H)], 1)
        den = np.stack([np.bincount(cl, m[:, h].astype(float), C) for h in range(H)], 1)
        out[k] = np.sqrt((W @ num) / np.maximum(W @ den, 1))
    return out
