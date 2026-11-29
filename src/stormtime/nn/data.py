"""Data layer for the neural models (dev pool 1995-2020 only; rows >= 2021 are hashed, never loaded).

Conventions (same as notebooks 03/04): origin i = last completed hourly record; horizon h targets record i+h;
window = records i-L+1..i; purge: whole span [i-L+1, i+H] inside one set; embargo: no train span within 72 h of a validation year block.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .. import provenance as prov
from .. import burton_map as bm

L, H, EMB = 96, 12, 72
CAND = ["dst_star", "vbs", "newell", "sqrt_p", "speed", "density", "b_avg", "bz_gsm", "by_gsm"]
KLAGS = (-3, -2, -1, 0, 1)          # driver-kernel lags used by the physics model (nb 04c)
NV = H + 4                          # driver window records i-3 .. i+H


def _time(df):
    if isinstance(df.index, pd.DatetimeIndex):
        t = pd.Series(df.index, index=df.index)
    else:
        c = next((c for c in ("t_start", "time", "datetime", "timestamp", "date", "t") if c in df.columns), None)
        if c is None:
            raise KeyError(f"no time column; columns = {list(df.columns)}")
        t = pd.to_datetime(df[c])
    t = pd.to_datetime(t)
    return t.dt.tz_localize(None) if getattr(t.dt, "tz", None) is not None else t


class Dev:
    """Dev-pool arrays (numpy) + helpers. No rows >= 2021 are kept."""

    def __init__(self, root, include_locked=False):
        root = Path(root)
        self.include_locked = include_locked
        self.root = root
        pq = root / "data" / "clean" / "omni_hourly_clean.parquet"
        raw = pd.read_parquet(pq)
        df = raw.copy()
        df["time"] = _time(raw).to_numpy()
        for c in df.select_dtypes("float32").columns:
            df[c] = df[c].astype("float64")
        df = df.sort_values("time").reset_index(drop=True)
        dcol = next((c for c in ("dst", "Dst", "dst_nt") if c in df.columns), None)
        if dcol is None:
            dcol = "dst_derived"
            df[dcol] = df["dst_star"] + bm.B_P * df["sqrt_p"] - bm.C_P
        yr = df["time"].dt.year.to_numpy()
        Lk = df[yr >= 2021]
        lock = dict(hashes=dict(dst=prov.sha256_array(Lk[dcol]), vbs=prov.sha256_array(Lk["vbs"]),
                                dst_star=prov.sha256_array(Lk["dst_star"]), n=int(len(Lk))),
                    span=[str(Lk.time.iloc[0]), str(Lk.time.iloc[-1])], note="rows >= 2021-01-01 LOCKED")
        self.lock_status = prov.lock_or_verify(root / "results" / "test_lock.json", lock)
        if not include_locked:                                  # ONLY tools/evaluate_test.py passes True
            df = df[yr <= 2020].reset_index(drop=True)
        self.data_file = pq
        self.n = len(df)
        self.time = df["time"]
        self.year = df["time"].dt.year.to_numpy()
        self.mid = self.year * 12 + df["time"].dt.month.to_numpy()
        self.feat_names = [c for c in CAND if c in df.columns]
        self.F = df[self.feat_names].to_numpy(np.float64)
        self.dst, self.dstar, self.vbs, self.sqrtp = (df[c].to_numpy(float) for c in (dcol, "dst_star", "vbs", "sqrt_p"))
        self.origins = np.arange(L - 1, self.n - H)
        # rows usable for (a) black-box training: finite targets; (b) physics/eval: finite everything the physics touches
        ah = self.origins[:, None] + np.arange(1, H + 1)[None, :]
        fin_y = np.isfinite(self.dst[ah]).all(1) & np.isfinite(self.dst[self.origins])
        vw = self.origins[:, None] + np.arange(-3, H + 1)[None, :]
        self.phys_ok_o = fin_y & np.isfinite(self.dstar[self.origins]) & np.isfinite(self.sqrtp[ah]).all(1) \
            & np.isfinite(self.sqrtp[self.origins]) & np.isfinite(self.vbs[vw]).all(1)
        self.y_ok_o = fin_y
        # position of an origin in `origins`
        self.opos = np.full(self.n, -1)
        self.opos[self.origins] = np.arange(len(self.origins))

    # ---- storms / folds -------------------------------------------------------------------
    def events_per_year(self, thr):
        ev = np.nonzero(self.dst <= thr)[0]
        if len(ev) == 0:
            return {}
        new = np.r_[True, np.diff(ev) > 24]
        starts = ev[new]
        ys, cs = np.unique(self.year[starts], return_counts=True)
        return dict(zip(ys.tolist(), cs.tolist()))

    def make_folds(self, K=5, seed=0):
        yrs = np.unique(self.year)
        e50, e100 = self.events_per_year(-50), self.events_per_year(-100)
        rng = np.random.default_rng(seed)
        order = sorted(yrs, key=lambda y: (-(e100.get(int(y), 0) * 10 + e50.get(int(y), 0)), rng.random()))
        folds = [[] for _ in range(K)]
        load = np.zeros(K)
        for y in order:
            k = int(np.argmin(load))
            folds[k].append(int(y))
            load[k] += e100.get(int(y), 0) * 10 + e50.get(int(y), 0) + 0.01
        info = [dict(years=sorted(f), n50=sum(e50.get(y, 0) for y in f), n100=sum(e100.get(y, 0) for y in f)) for f in folds]
        return info

    def split_origins(self, val_years):
        """(val origins with span fully inside the val years, train-allowed origins not within EMB of them)."""
        return self.split_mask(np.isin(self.year, list(val_years)))

    def split_mask(self, Z):
        """Same purge/embargo logic for an arbitrary boolean hour mask Z (n,)."""
        cs = np.r_[0, np.cumsum(Z)]
        i = self.origins
        inside = (cs[i + H + 1] - cs[i - L + 1]) == (L + H)
        lo, hi = np.maximum(i - L + 1 - EMB, 0), np.minimum(i + H + EMB, self.n - 1)
        touch = (cs[hi + 1] - cs[lo]) > 0
        return i[inside], i[~touch]


class Tensors:
    """Scaled torch tensors for a given fold (scaler fit on the fold's train rows only)."""

    def __init__(self, dev: Dev, fit_idx, device="cpu"):
        self.dev, self.device = dev, torch.device(device)
        rows = np.unique((fit_idx[:, None] + np.arange(-L + 1, 1)[None, :]).ravel())
        X = dev.F[rows]
        med = np.nanmedian(X, 0)
        s = 1.4826 * np.nanmedian(np.abs(X - med), 0)
        s = np.where(s < 1e-6, np.nanstd(X, 0) + 1e-6, s)
        Z = np.arcsinh((X - med) / s)
        mu, sd = np.nanmean(Z, 0), np.nanstd(Z, 0) + 1e-6
        self.med, self.s, self.mu, self.sd = med, s, mu, sd
        Zall = (np.arcsinh((dev.F - med) / s) - mu) / sd
        nanm = (~np.isfinite(Zall)).any(1, keepdims=True).astype(np.float32)
        Zall = np.nan_to_num(Zall, nan=0.0).astype(np.float32)
        t = lambda a: torch.tensor(np.asarray(a, np.float32), device=self.device)
        self.X = torch.cat([t(Zall), t(nanm)], 1)
        self.dst, self.dstar, self.sqrtp = t(dev.dst), t(dev.dstar), t(dev.sqrtp)
        self.vbs = t(np.nan_to_num(dev.vbs, nan=0.0))
        self.nin = self.X.shape[1]
        self._ar_x = torch.arange(-L + 1, 1, device=self.device)
        self._ar_y = torch.arange(1, H + 1, device=self.device)
        self._ar_v = torch.arange(-3, H + 1, device=self.device)

    def batch(self, idx):
        i = torch.as_tensor(idx, device=self.device, dtype=torch.long)
        return dict(
            x=self.X[i[:, None] + self._ar_x[None, :]],            # (B,L,F+1)
            dst0=self.dst[i], y=self.dst[i[:, None] + self._ar_y[None, :]],
            dstar0=self.dstar[i], sqrtp0=self.sqrtp[i], sqrtpf=self.sqrtp[i[:, None] + self._ar_y[None, :]],
            vwin=self.vbs[i[:, None] + self._ar_v[None, :]],       # (B,H+4) records i-3..i+H
            idx=i)


def inner_split(dev: Dev, train_idx, seed, n_years=2):
    """Hold out n_years of the training years (purged + embargoed) for early stopping."""
    yrs = np.unique(dev.year[train_idx])
    rng = np.random.default_rng(seed)
    iv_years = rng.choice(yrs, size=n_years, replace=False)
    v, ok = dev.split_origins(iv_years)
    tr = np.intersect1d(train_idx, ok)
    return tr, np.intersect1d(train_idx, v), sorted(int(y) for y in iv_years)


def save_folds(dev: Dev, path, K=5, seed=0):
    info = dev.make_folds(K, seed)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(dict(seed=seed, K=K, folds=info,
                                          requirement="each fold >= 15 events <= -50 and >= 3 <= -100"), indent=2))
    return info
