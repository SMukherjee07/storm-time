"""Blocked-CV runner (protocol A1.3): trains one model family on 5 year-block folds, saves out-of-fold predictions.

  python tools/run_cv.py --model tcn  --seeds 0,1,2
  python tools/run_cv.py --model lstm --seeds 0,1 --epochs 10
  python tools/run_cv.py --model ude  --seeds 0,1,2            # physics + frozen/damped/oracle modes + coupled driver model
  python tools/run_cv.py --model ude  --resid --tag ude_hybrid # physics + neural residual head
  python tools/run_cv.py --model mlp  --folds 0 --fast          # smoke test
  python tools/run_cv.py --summarize                            # tables + bootstrap CIs over everything in results/cv
Never touches rows >= 2021 (Dev loads the dev pool only; lock verified on load).
"""
import argparse, json, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import torch
from stormtime import provenance as prov, burton_map as bm
from stormtime.nn import data as D, models as M, train as T

OUTD = ROOT / "results" / "cv"


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model", choices=["mlp", "lstm", "tcn", "ude"])
    p.add_argument("--folds", default="0,1,2,3,4")
    p.add_argument("--seeds", default="0")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--spe", type=int, default=60000, help="random training samples per epoch")
    p.add_argument("--bs", type=int, default=512)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--stride", type=int, default=2, help="history sub-sampling for lstm/tcn/driver (1 = full hourly resolution)")
    p.add_argument("--resid", action="store_true", help="UDE: add neural residual head")
    p.add_argument("--no-tau", action="store_true", help="UDE: freeze tau(u) at the OM2000 warm start")
    p.add_argument("--tail", default="free", choices=["free", "linear"], help="UDE injection tail")
    p.add_argument("--tag", default=None)
    p.add_argument("--fast", action="store_true")
    p.add_argument("--zero-only", action="store_true", help="UDE: physics modes only (oracle/frozen/damped/zero); skip coupled model. Use with --tag ude_zero")
    p.add_argument("--summarize", action="store_true")
    return p.parse_args()


def fit_predict(a, dev_, tens, tr_in, va_in, ev_idx, seed, dev, ep, spe, log):
    """Train model family a.model on tr_in (early stop on va_in) and predict ev_idx. Returns (preds dict, meta)."""
    res, meta = {}, {}
    D_ = lambda m: m.to(dev)
    pos = dev_.opos
    by = lambda ix: ix[dev_.y_ok_o[pos[ix]]]
    bp = lambda ix: ix[dev_.phys_ok_o[pos[ix]]]
    if a.model in ("mlp", "lstm", "tcn"):
        T.seed_all(seed)
        net = D_({"mlp": lambda: M.MLP(tens.nin), "lstm": lambda: M.LSTM(tens.nin, stride=a.stride), "tcn": lambda: M.TCN(tens.nin, stride=a.stride)}[a.model]())
        meta["params"] = M.n_params(net)
        be, _ = T.fit(net, tens, by(tr_in), by(va_in), ep, a.bs, a.lr, spe=spe, seed=seed, log=log, tag=a.model)
        meta["best_epoch"] = be
        res[a.model] = T.predict(net, tens, ev_idx)
    else:
        T.seed_all(seed)
        phys = M.Physics(learn_tau=not a.no_tau, tail=a.tail)
        ude = D_(M.UDE(tens.nin, phys, resid=a.resid))
        meta["params_physics"] = M.n_params(ude)
        be, _ = T.fit(ude, tens, bp(tr_in), bp(va_in), ep, a.bs, a.lr, spe=spe, seed=seed, kw=dict(mode="oracle"), log=log, tag="ude-oracle")
        meta["best_epoch"] = be
        Tdamp = T.fit_damping_T(ude, tens, bp(tr_in), seed=seed)
        meta["T_damped"] = Tdamp
        res["ude_oracle"] = T.predict(ude, tens, ev_idx, mode="oracle")
        res["ude_frozen"] = T.predict(ude, tens, ev_idx, mode="frozen")
        res["ude_damped"] = T.predict(ude, tens, ev_idx, mode="damped", T=Tdamp)
        res["ude_zero"] = T.predict(ude, tens, ev_idx, mode="zero")
        meta["delta_nT"] = float(phys.delta.detach())
        meta["kernel"] = torch.softmax(phys.kw.detach().cpu(), 0).tolist()
        if getattr(a, "zero_only", False):
            return res, meta
        # coupled model: learned driver forecaster (stage A pretrain, stage B physics-frozen fine-tune on Dst loss)
        ude.driver = D_(M.DriverNet(tens.nin, stride=a.stride))
        meta["params_driver"] = M.n_params(ude.driver)
        T.pretrain_driver(ude, tens, bp(tr_in), bp(va_in), epochs=1 if a.fast else 4, spe=spe, seed=seed, log=log)
        be2, _ = T.fit(ude, tens, bp(tr_in), bp(va_in), 1 if a.fast else 8, a.bs, a.lr / 2, spe=spe, seed=seed, kw=dict(mode="learned"),
                       params=list(ude.driver.parameters()), log=log, tag="coupled")
        meta["best_epoch_coupled"] = be2
        res["coupled"] = T.predict(ude, tens, ev_idx, mode="learned")
    return res, meta


def main():
    a = get_args()
    if a.summarize:
        return summarize()
    dev_ = D.Dev(ROOT)
    print("test lock:", dev_.lock_status, "| dev rows", dev_.n, "| features:", dev_.feat_names)
    fpath = ROOT / "results" / "cv_folds.json"
    if not fpath.exists():
        info = D.save_folds(dev_, fpath)
    info = json.loads(fpath.read_text())["folds"]
    for k, f in enumerate(info):
        print(f"fold {k}: years {f['years']}  events<=-50: {f['n50']}  <=-100: {f['n100']}")
    tag = a.tag or a.model
    (OUTD / tag).mkdir(parents=True, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ep_default = dict(mlp=15, tcn=15, lstm=10, ude=25)[a.model]
    ep = 1 if a.fast else (a.epochs or ep_default)
    spe = 4096 if a.fast else a.spe
    logf = open(OUTD / tag / f"log_{a.model}.txt", "a")

    def log(s):
        print(s)
        logf.write(s + "\n")
        logf.flush()

    for fold in [int(x) for x in a.folds.split(",")]:
        for seed in [int(x) for x in a.seeds.split(",")]:
            out = OUTD / tag / f"{a.model}_f{fold}_s{seed}.npz"
            if out.exists():
                log(f"skip {out.name} (exists)")
                continue
            t0 = time.time()
            val_o, tr_ok = dev_.split_origins(info[fold]["years"])
            pos = dev_.opos
            ev_idx = val_o[dev_.phys_ok_o[pos[val_o]]]                      # eval rows: all physics inputs complete
            tr_in, va_in, iv = D.inner_split(dev_, tr_ok, seed)
            by = lambda ix: ix[dev_.y_ok_o[pos[ix]]]
            bp = lambda ix: ix[dev_.phys_ok_o[pos[ix]]]
            tens = D.Tensors(dev_, tr_ok, dev)
            log(f"[{tag}] fold {fold} seed {seed}  train {len(tr_in):,} inner-val {len(va_in):,} (years {iv}) eval {len(ev_idx):,}")
            obs = dev_.dst[ev_idx[:, None] + np.arange(1, D.H + 1)[None, :]]
            res, meta = fit_predict(a, dev_, tens, tr_in, va_in, ev_idx, seed, dev, ep, spe, log)
            meta.update(fold=fold, seed=seed, inner_years=iv)
            np.savez_compressed(out, idx=ev_idx, obs=obs, dst0=dev_.dst[ev_idx], mid=dev_.mid[ev_idx], year=dev_.year[ev_idx],
                                meta=json.dumps(dict(meta, stamp=prov.stamp(ROOT, [dev_.data_file], seed=seed, extra=dict(args=vars(a), device=str(dev)))), default=float),
                                **{f"p_{k}": v for k, v in res.items()})
            m = {k: T.metrics(v, obs, dev_.dst[ev_idx]) for k, v in res.items()}
            log(f"  done in {time.time() - t0:.0f}s  " + "  ".join(f"{k}: h3 {v[3]['rmse']:.2f} h6 {v[6]['rmse']:.2f} h12 {v[12]['rmse']:.2f}" for k, v in m.items()))


def summarize():
    import pandas as pd
    files = sorted(OUTD.glob("*/*_f*_s*.npz"))
    if not files:
        print("no runs found in", OUTD)
        return
    runs, fd = {}, {}
    for f in files:
        z = np.load(f)
        fold, tag = int(f.stem.split("_f")[1].split("_")[0]), f.parent.name
        if fold in fd:
            assert np.array_equal(fd[fold]["idx"], z["idx"]), f"eval rows differ across runs in fold {fold}"
        else:
            fd[fold] = dict(idx=z["idx"], obs=z["obs"], dst0=z["dst0"], mid=z["mid"])
        for k in z.files:
            if k.startswith("p_"):
                runs.setdefault((tag, k[2:]), {}).setdefault(fold, []).append(z[k])
    order = sorted(fd)
    obs, dst0, mid = (np.concatenate([fd[k][n] for k in order]) for n in ("obs", "dst0", "mid"))
    P = {}
    for (tag, name), d in runs.items():
        if sorted(d) != order:
            print(f"[warn] {tag}/{name}: folds {sorted(d)} != {order}; skipped (run all folds for a fair pooled table)")
            continue
        P[f"{tag}:{name}"] = np.concatenate([np.mean(d[k], 0) for k in order])      # mean over seeds within fold
    P["persistence"] = np.repeat(dst0[:, None], D.H, 1)
    rows = []
    for k, p in P.items():
        m = T.metrics(p, obs, dst0)
        rows.append(dict(model=k, **{f"rmse_h{h}": m[h]["rmse"] for h in (1, 3, 6, 12)}, **{f"storm_h{h}": m[h]["rmse_storm"] for h in (1, 3, 6, 12)},
                         **{f"skill_h{h}": m[h]["skill"] for h in (3, 6, 12)}))
    tab = pd.DataFrame(rows).set_index("model").round(3)
    print(f"OOF rows: {len(obs):,} (folds {order})")
    print(tab.to_string())
    bs_all, bs_st = T.cluster_boot_rmse(P, obs, mid, B=300), T.cluster_boot_rmse(P, obs, mid, B=300, storm=True)
    ci = {k: dict(rmse=np.percentile(bs_all[k], [2.5, 97.5], 0).tolist(), storm=np.percentile(bs_st[k], [2.5, 97.5], 0).tolist()) for k in P}
    fro = next((k for k in P if k.endswith("ude_frozen")), None)
    ora = next((k for k in P if k.endswith("ude_oracle")), None)
    rm = lambda p: np.sqrt(((p - obs) ** 2).mean(0))
    gc = {}
    if fro and ora:
        for k in P:
            if k.endswith(("ude_damped", "coupled")) and k.split(":")[0] == fro.split(":")[0]:
                g = (bs_all[fro] - bs_all[k]) / (bs_all[fro] - bs_all[ora])
                gc[k] = dict(point=((rm(P[fro]) - rm(P[k])) / (rm(P[fro]) - rm(P[ora]))).tolist(), ci=np.nanpercentile(g, [2.5, 97.5], 0).tolist())
                print(f"GC {k}:", {f"h{h}": f"{gc[k]['point'][h - 1]:.2f} [{gc[k]['ci'][0][h - 1]:.2f},{gc[k]['ci'][1][h - 1]:.2f}]" for h in (1, 3, 6, 12)})
    tab.to_csv(ROOT / "results" / "cv_summary.csv")
    (ROOT / "results" / "cv_summary.json").write_text(json.dumps(dict(ci=ci, gc=gc, stamp=prov.stamp(ROOT)), indent=2, default=float))
    print("saved results/cv_summary.csv / .json")


if __name__ == "__main__":
    main()
