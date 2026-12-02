"""Hyperparameter sensitivity on a SUBSET of folds (so the runs never join the frozen stack). Compares each variant with the baseline on the
SAME folds and seed. Run variants like:
  python tools/run_cv.py --model tcn --folds 0,2,4 --seeds 0 --lr 5e-4 --tag tcn_lr5e-4
  python tools/run_cv.py --model tcn --folds 0,2,4 --seeds 0 --lr 5e-3 --tag tcn_lr5e-3
  python tools/run_cv.py --model tcn --folds 0,2,4 --seeds 0 --stride 1 --tag tcn_stride1
  python tools/hp_sensitivity.py tcn tcn_lr5e-4 tcn_lr5e-3 tcn_stride1
(first argument = baseline tag; never use all 5 folds for a variant tag: oof.load_oof would add it to the stack).  Writes results/hp_sensitivity.csv."""
import sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def load(tag, folds, seed, root=ROOT):
    out = {}
    for f in folds:
        fs = list((Path(root) / "results" / "cv" / tag).glob(f"*_f{f}_s{seed}.npz"))
        if fs:
            z = np.load(fs[0]); k = [k for k in z.files if k.startswith("p_")][0]
            out[f] = dict(p=z[k], obs=z["obs"], mid=z["mid"], idx=z["idx"])
    return out


def compare(base, var, B=300, seed=0):
    folds = sorted(set(base) & set(var))
    assert folds, "no common folds"
    P = {n: np.concatenate([d[f]["p"] for f in folds]) for n, d in (("base", base), ("var", var))}
    obs, mid = np.concatenate([base[f]["obs"] for f in folds]), np.concatenate([base[f]["mid"] for f in folds])
    u, cl = np.unique(mid, return_inverse=True); C = len(u)
    W = np.random.default_rng(seed).multinomial(C, np.full(C, 1.0 / C), size=B).astype(float)
    rows = {}
    for storm in (False, True):
        m = (obs <= -50) if storm else np.ones_like(obs, bool)
        r = {}
        for n, p in P.items():
            e2 = np.where(m, (p - obs) ** 2, 0)
            num = np.stack([np.bincount(cl, e2[:, h], C) for h in range(12)], 1); den = np.stack([np.bincount(cl, m[:, h].astype(float), C) for h in range(12)], 1)
            r[n] = (np.sqrt(num.sum(0) / np.maximum(den.sum(0), 1)), np.sqrt((W @ num) / np.maximum(W @ den, 1)))
        for h in (3, 6, 12):
            d = r["var"][1][:, h - 1] - r["base"][1][:, h - 1]
            rows[(storm, h)] = (r["var"][0][h - 1], r["base"][0][h - 1], r["var"][0][h - 1] - r["base"][0][h - 1], *np.percentile(d, [2.5, 97.5]))
    return folds, rows


if __name__ == "__main__":
    base_tag, tags = sys.argv[1], sys.argv[2:]
    out = []
    for t in tags:
        for seed in (0,):
            base, var = load(base_tag, range(5), seed), load(t, range(5), seed)
            folds, rows = compare(base, var)
            for (storm, h), (v, b, dlt, lo, hi) in rows.items():
                out.append(dict(variant=t, folds=",".join(map(str, folds)), subset="storm" if storm else "all", h=h, rmse_variant=v, rmse_baseline=b, diff=dlt, diff_lo=lo, diff_hi=hi))
    T = pd.DataFrame(out); T.to_csv(ROOT / "results" / "hp_sensitivity.csv", index=False)
    pd.set_option("display.width", 200)
    print("variant minus baseline RMSE (nT; negative = variant better), same folds and seed, 95% month-cluster CI")
    print(T.round(3).to_string(index=False))
