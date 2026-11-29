"""Data-and-Prep / Introduction figures from the REAL dev pool (1995-2020 only).  python tools/make_figs_data.py
figures/fig_storm_2003.png (name kept for the site; auto-picks a deep storm with a complete driver record), fig_dst_hist.png, fig_storms_per_year.png, fig_missing_by_year.png"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"


def make(dev_, fig_dir=FIG):
    fig_dir.mkdir(exist_ok=True)
    t = pd.to_datetime(dev_.time).reset_index(drop=True)
    # 1. a strong storm with a COMPLETE driver record (some of the very deepest storms have long solar-wind data gaps)
    d, v = dev_.dst, dev_.vbs
    ev = np.nonzero(d <= -200)[0]
    if len(ev) == 0:
        ev = np.array([int(np.nanargmin(d))])
    grp = np.cumsum(np.r_[True, np.diff(ev) > 24])
    cand = []
    for g in np.unique(grp):
        hh = ev[grp == g]; i = int(hh[np.argmin(d[hh])]); w = slice(max(i - 48, 0), i + 7)
        frac = float(np.isfinite(v[w]).mean())
        cand.append((frac >= 0.9 and np.nanmax(v[w]) >= 4, float(d[i]), i, frac))
    ok = [c for c in cand if c[0]]
    i0 = (min(ok, key=lambda c: c[1]) if ok else max(cand, key=lambda c: c[3]))[2]
    m = ((t >= t.iloc[i0] - pd.Timedelta(hours=72)) & (t <= t.iloc[i0] + pd.Timedelta(hours=72))).to_numpy()
    print(f"storm figure: minimum {d[i0]:.0f} nT at {t.iloc[i0]} (driver complete in the 54 h around the peak: {bool(ok)})")
    fig, ax = plt.subplots(2, 1, figsize=(8.5, 4.6), sharex=True)
    ax[0].plot(t[m], v[m], color="C1"); ax[0].set_ylabel("solar-wind driver\nVBs (mV/m)")
    ax[1].plot(t[m], d[m], color="C3"); ax[1].set_ylabel("Dst (nT)")
    for thr, nm in ((-50, "moderate"), (-100, "intense")):
        ax[1].axhline(thr, color="gray", ls=":", lw=.8); ax[1].text(t[m].iloc[0], thr + 4, nm, fontsize=7, color="gray")
    ax[0].set_title(f"Storm of {t.iloc[i0]:%d %B %Y} (minimum {d[i0]:.0f} nT): the driver rises, then the ring current (Dst) plunges", fontsize=9)
    fig.autofmt_xdate(); fig.tight_layout(); fig.savefig(fig_dir / "fig_storm_2003.png", dpi=200); plt.close(fig)
    # 2. Dst histogram with classes
    d = dev_.dst[np.isfinite(dev_.dst)]
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.hist(d, bins=np.arange(-450, 100, 5), color="#4c78a8"); ax.set_yscale("log")
    for thr in (-30, -50, -100):
        ax.axvline(thr, color="k", ls=":", lw=.8)
    ax.set_xlabel("hourly Dst (nT)"); ax.set_ylabel("hours (log scale)"); ax.set_title(f"Dst 1995-2020: {len(d):,} hourly values; classes at -30 / -50 / -100 nT", fontsize=9)
    fig.tight_layout(); fig.savefig(fig_dir / "fig_dst_hist.png", dpi=200); plt.close(fig)
    # 3. storms per year
    e50, e100 = dev_.events_per_year(-50), dev_.events_per_year(-100)
    ys = sorted(set(dev_.year.tolist()))
    fig, ax = plt.subplots(figsize=(8.5, 3.2))
    ax.bar(np.array(ys) - 0.2, [e50.get(y, 0) for y in ys], 0.4, label="events <= -50 nT"); ax.bar(np.array(ys) + 0.2, [e100.get(y, 0) for y in ys], 0.4, label="events <= -100 nT")
    ax.set_xlabel("year"); ax.set_ylabel("storm events"); ax.legend(fontsize=8); ax.set_title("Storms follow the solar cycle (events merged if < 24 h apart)", fontsize=9)
    fig.tight_layout(); fig.savefig(fig_dir / "fig_storms_per_year.png", dpi=200); plt.close(fig)
    # 4. missing fraction by year
    miss = pd.DataFrame(~np.isfinite(dev_.F), columns=dev_.feat_names); miss["year"] = dev_.year
    miss["dst"] = ~np.isfinite(dev_.dst)
    g = miss.groupby("year").mean()
    fig, ax = plt.subplots(figsize=(8.5, 3.6))
    im = ax.imshow(g.T.to_numpy(), aspect="auto", cmap="magma_r", vmin=0, vmax=max(0.05, float(g.to_numpy().max())))
    ax.set_yticks(range(g.shape[1])); ax.set_yticklabels(g.columns, fontsize=7); ax.set_xticks(range(0, len(g), 3)); ax.set_xticklabels(g.index[::3], fontsize=7)
    fig.colorbar(im, label="fraction of hours missing"); ax.set_title("Missing data per variable and year (clean table, before model-time masking)", fontsize=9)
    fig.tight_layout(); fig.savefig(fig_dir / "fig_missing_by_year.png", dpi=200); plt.close(fig)
    print("wrote fig_storm_2003, fig_dst_hist, fig_storms_per_year, fig_missing_by_year ->", fig_dir)


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "src"))
    from stormtime.nn import data as D
    make(D.Dev(ROOT))
