"""Generic trainer + evaluation utilities."""
from __future__ import annotations

import copy
import time

import numpy as np
import torch

from .. import burton_map as bm
from .data import H


def seed_all(s):
    np.random.seed(s)
    torch.manual_seed(s)


def storm_weight(y, alpha=1.0, gamma=1.5):
    """w = 1 + alpha * (-min_h Dst/50)_+^gamma over the horizon window (storm-aware loss, protocol A1)."""
    m = (-y.min(1).values / 50.0).clamp(min=0)
    return 1.0 + alpha * m ** gamma


def loss_fn(pred, y, alpha=1.0):
    e = torch.nn.functional.huber_loss(pred / 20.0, y / 20.0, reduction="none", delta=1.0).mean(1)
    return (storm_weight(y, alpha) * e).mean()


@torch.no_grad()
def predict(model, tens, idx, bs=2048, **kw):
    model.eval()
    out = []
    for s in range(0, len(idx), bs):
        out.append(model(tens.batch(idx[s:s + bs]), **kw).float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, H))


@torch.no_grad()
def val_loss(model, tens, idx, bs=2048, **kw):
    model.eval()
    tot, n = 0.0, 0
    for s in range(0, len(idx), bs):
        b = tens.batch(idx[s:s + bs])
        tot += loss_fn(model(b, **kw), b["y"]).item() * len(b["idx"])
        n += len(b["idx"])
    return tot / max(n, 1)


def fit(model, tens, tr_idx, va_idx, epochs=15, bs=512, lr=2e-3, wd=1e-4, spe=80000, seed=0, kw=None,
        params=None, log=print, tag=""):
    """AdamW + cosine; `spe` random samples per epoch; keeps the best state by inner-val loss. Returns (best_epoch, history)."""
    kw = kw or {}
    seed_all(seed)
    rng = np.random.default_rng(seed)
    params = [p for p in (params if params is not None else model.parameters()) if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=wd)
    steps = epochs * max(1, spe // bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.15)
    best, best_state, best_ep, hist = 1e18, None, -1, []
    for ep in range(epochs):
        model.train()
        t0 = time.time()
        sel = rng.choice(tr_idx, size=min(spe, len(tr_idx)), replace=False)
        tl = 0.0
        nb = max(1, len(sel) // bs)
        for k in range(nb):
            b = tens.batch(sel[k * bs:(k + 1) * bs])
            pred = model(b, **kw)
            loss = loss_fn(pred, b["y"])
            if hasattr(model, "reg"):
                loss = loss + model.reg(b)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 2.0)
            opt.step()
            if k + (ep * nb) < steps:
                sched.step()
            tl += loss.item()
        vl = val_loss(model, tens, va_idx, **kw)
        hist.append((ep, tl / nb, vl))
        if vl < best:
            best, best_state, best_ep = vl, copy.deepcopy(model.state_dict()), ep
        log(f"  {tag} ep{ep:02d} train {tl / nb:.4f}  inner-val {vl:.4f}  ({time.time() - t0:.0f}s)")
    model.load_state_dict(best_state)
    return best_ep, hist


def pretrain_driver(model, tens, tr_idx, va_idx, epochs=4, bs=512, lr=2e-3, spe=60000, seed=0, log=print):
    """Stage A for the coupled model: DriverNet on log1p(v) targets (masked MSE) before joint fine-tuning."""
    seed_all(seed)
    rng = np.random.default_rng(seed)
    drv = model.driver
    opt = torch.optim.AdamW(drv.parameters(), lr=lr, weight_decay=1e-4)
    ar = torch.arange(1, H + 1, device=tens.device)

    def tgt(b):
        i = b["idx"]
        return torch.log1p(tens.vbs[i[:, None] + ar[None, :]])

    for ep in range(epochs):
        drv.train()
        sel = rng.choice(tr_idx, size=min(spe, len(tr_idx)), replace=False)
        for k in range(len(sel) // bs):
            b = tens.batch(sel[k * bs:(k + 1) * bs])
            loss = torch.nn.functional.huber_loss(torch.log1p(drv(b)), tgt(b), delta=0.5)
            opt.zero_grad()
            loss.backward()
            opt.step()
        drv.eval()
        with torch.no_grad():
            vs = [torch.nn.functional.huber_loss(torch.log1p(drv(b)), tgt(b), delta=0.5).item()
                  for b in (tens.batch(va_idx[s:s + 2048]) for s in range(0, min(len(va_idx), 20480), 2048))]
        log(f"  driver-pretrain ep{ep} val {np.mean(vs):.4f}")


def fit_damping_T(model, tens, idx, grid=(1, 2, 3, 4, 5, 6, 8, 12, 24), n=20000, seed=0):
    """T of damped persistence minimising mean-over-h Dst RMSE of the *trained* physics on a train subsample."""
    sub = np.random.default_rng(seed).choice(idx, size=min(n, len(idx)), replace=False)
    obs = tens.dst[torch.as_tensor(sub)[:, None] + torch.arange(1, H + 1)[None, :]].cpu().numpy()
    best = None
    for T in grid:
        p = predict(model, tens, sub, mode="damped", T=float(T))
        r = np.sqrt(((p - obs) ** 2).mean(0)).mean()
        if best is None or r < best[1]:
            best = (float(T), float(r))
    return best[0]


# ------------------------------------------------------------------ evaluation
def metrics(pred, obs, dst0, hs=(1, 3, 6, 12)):
    """RMSE (all / storm targets Dst<=-50), skill vs persistence, per horizon in hs."""
    pers = np.repeat(dst0[:, None], obs.shape[1], 1)
    r, rs = bm.rmse_by_h(pred, obs), bm.rmse_by_h(pred, obs, -50)
    rp, rps = bm.rmse_by_h(pers, obs), bm.rmse_by_h(pers, obs, -50)
    return {h: dict(rmse=float(r[h - 1]), rmse_storm=float(rs[h - 1]), skill=float(1 - (r[h - 1] / rp[h - 1]) ** 2),
                    skill_storm=float(1 - (rs[h - 1] / rps[h - 1]) ** 2)) for h in hs}


def cluster_boot_rmse(pred_dict, obs, clusters, B=300, seed=0, storm=False):
    """Month-cluster bootstrap draws of RMSE(h) for each prediction set -> {name: (B,H)}."""
    u, cl = np.unique(clusters, return_inverse=True)
    C = len(u)
    W = np.random.default_rng(seed).multinomial(C, np.full(C, 1.0 / C), size=B).astype(float)
    out = {}
    for k, p in pred_dict.items():
        e2 = (p - obs) ** 2
        m = (obs <= -50) if storm else np.ones_like(e2, bool)
        num = np.stack([np.bincount(cl, np.where(m[:, h], e2[:, h], 0), C) for h in range(H)], 1)
        den = np.stack([np.bincount(cl, m[:, h].astype(float), C) for h in range(H)], 1)
        out[k] = np.sqrt((W @ num) / np.maximum(W @ den, 1))
    return out
