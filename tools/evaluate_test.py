"""THE single code path with test access (2021-2025 test, 2026 extra).  Protocol: run the fit stage EXACTLY ONCE.

  python tools/apply_patches.py                 # once, adds Dev(include_locked=True)
  python tools/evaluate_test.py                 # fit (final refit on the full dev pool) + analyse
  python tools/evaluate_test.py --stage analyze # re-analyse saved test predictions (no refit; logged as reanalysis)

Guards: git tree must be clean (commit PROTOCOL + results first) unless --allow-dirty; lock hash verified inside Dev;
a second fit raises unless --force-deviation (which logs a DEVIATION row). Crashed fits resume from results/test/part_*.npz.
--dry-run: full fit+analyse pipeline on DEV data only (train <=2019, 'test' = 2020, 1 epoch, 1 seed) into results/dryrun/ -- no locked rows loaded,
no log row, no git check. RUN THIS FIRST to flush out bugs before the one-shot run.
Final models = same recipes/seeds/early-stopping scheme as the CV (args read back from results/cv/<tag>/*.npz), trained on all
dev years with purge+embargo against 2021+. Stack weights and conformal state are the FROZEN dev-OOF ones.
Label-version sensitivity: metrics are also reported by year groups (2021-22, 2023-25 provisional; 2026 quick-look)."""
import argparse, csv, datetime as dt, json, subprocess, sys, time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "tools"))
from stormtime import oof, onset, conformal as cf
LOG, OUT = ROOT / "results" / "test_access_log.csv", ROOT / "results" / "test"
EP = dict(mlp=15, tcn=15, lstm=10, ude=25)
sh = lambda *c: subprocess.run(c, cwd=ROOT, capture_output=True, text=True).stdout.strip()


def log_access(event, note=""):
    LOG.parent.mkdir(exist_ok=True)
    new = not LOG.exists()
    with open(LOG, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["utc", "event", "git_sha", "dirty", "note"])
        w.writerow([dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), event, sh("git", "rev-parse", "HEAD"), bool(sh("git", "status", "--porcelain")), note])


def fit_done():
    return LOG.exists() and any(r["event"] == "fit_complete" for r in csv.DictReader(open(LOG)))


def tag_args(tag):
    """(args dict from the CV run's stored meta, n seeds per fold)."""
    fs = sorted((ROOT / "results" / "cv" / tag).glob("*_f0_s*.npz"))
    meta = json.loads(str(np.load(fs[0])["meta"]))
    def find(o):
        if isinstance(o, dict):
            if isinstance(o.get("args"), dict):
                return o["args"]
            for v in o.values():
                r = find(v)
                if r:
                    return r
        return None
    return find(meta) or {}, len(fs)


def fit_stage(a):
    import argparse as ap, torch
    from stormtime.nn import data as D
    import run_cv as R
    sw = json.loads((ROOT / "results" / "stack_weights.json").read_text())
    names = sw["names"]
    Wf = np.array(sw["weights_final_per_h"])
    tags = sorted({n.split(":")[0] for j, n in enumerate(names) if n != "persistence" and Wf[:, j].max() > 1e-3})   # skip families the frozen stack never uses
    print("families to refit:", tags, "| skipped (zero stack weight):", sorted({n.split(":")[0] for n in names if n != "persistence"} - set(tags)))
    dry = a.dry_run
    dev_ = D.Dev(ROOT, include_locked=not dry)                          # dry run: dev pool only, locked rows never loaded
    print("lock:", dev_.lock_status, "| DRY RUN (dev only)" if dry else "")
    yr = dev_.year
    y0 = 2020 if dry else 2021
    _, tr_ok = dev_.split_mask(yr >= y0)                                # train origins: purge + 72 h embargo vs ALL held-out years
    ev = np.concatenate([dev_.split_mask((yr >= y0) & (yr <= (2020 if dry else 2025)))[0], dev_.split_mask(yr == 2026)[0] if not dry else np.zeros(0, int)])
    ev = np.unique(ev[dev_.phys_ok_o[dev_.opos[ev]]])
    obs = dev_.dst[ev[:, None] + np.arange(1, D.H + 1)[None, :]]
    print(f"train origins {len(tr_ok):,} | eval origins {len(ev):,} (test 2021-25 + extra 2026)")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    OUT.mkdir(parents=True, exist_ok=True)
    preds = {}
    for tag in tags:
        stored, nseed = tag_args(tag)
        args = dict(model=tag.split("_")[0] if tag.split("_")[0] in EP else "ude", stride=2, resid=False, no_tau=False, tail="free", bs=512, lr=2e-3, spe=60000, epochs=None, fast=False)
        args.update({k: v for k, v in stored.items() if k in args})
        ns = ap.Namespace(**args)
        ep = ns.epochs or EP[ns.model]
        if dry:
            ns.fast, ep, ns.spe, nseed = True, 1, 4096, 1
        for seed in range(nseed):
            part = OUT / f"part_{tag}_s{seed}.npz"
            if part.exists():
                z = np.load(part); print(f"resume {part.name}")
                for k in z.files:
                    preds.setdefault(f"{tag}:{k}", []).append(z[k])
                continue
            t0 = time.time()
            tr_in, va_in, iv = D.inner_split(dev_, tr_ok, seed)
            tens = D.Tensors(dev_, tr_ok, device)
            print(f"[{tag}] seed {seed} train {len(tr_in):,} inner-val {len(va_in):,} (years {iv})")
            res, meta = R.fit_predict(ns, dev_, tens, tr_in, va_in, ev, seed, device, ep, ns.spe, print)
            np.savez_compressed(part, **{k.replace(":", "__"): v for k, v in res.items()})
            for k, v in res.items():
                preds.setdefault(f"{tag}:{k}", []).append(v)
            print(f"  done {time.time() - t0:.0f}s  best_epoch {meta.get('best_epoch')}")
    P = {k: np.mean(v, 0) for k, v in preds.items()}
    np.savez_compressed(OUT / "test_preds.npz", idx=ev, obs=obs, dst0=dev_.dst[ev], mid=dev_.mid[ev], year=yr[ev] + (1 if dry else 0), **{"p_" + k.replace(":", "__"): v for k, v in P.items()})
    if not dry:
        log_access("fit_complete", f"tags={tags}")


def stack_pred(P, sw):
    names, W = sw["names"], np.array(sw["weights_final_per_h"])
    ref = next(iter(P.values()))
    X = np.stack([P[n] if n in P else np.zeros_like(ref) for n in names], -1)       # zero-weight families are not refit
    return np.stack([X[:, h] @ W[h] for h in range(oof.H)], 1)


def analyze(P, obs, dst0, mid, year, idx, out, cstate=None, dev_min=None, sw=None, B=300):
    """All test-set numbers. P: dict name -> (N,12). Returns report dict; writes CSVs under `out`."""
    import pandas as pd
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    P = dict(P); P["persistence"] = np.repeat(dst0[:, None], oof.H, 1)
    if sw is not None:
        P["stack"] = stack_pred(P, sw)
    rep = {}
    sets = {"test_2021_25": (year >= 2021) & (year <= 2025), "extra_2026": year == 2026}
    show = [k for k in P if not k.endswith(("ude_oracle", "ude_frozen", "ude_damped", "ude_zero"))]
    for sname, m in sets.items():
        if m.sum() < 50:
            continue
        Q = {k: v[m] for k, v in P.items()}
        o, d0, mi, ix = obs[m], dst0[m], mid[m], idx[m]
        r = {"n_rows": int(m.sum()), "n_storm_hours_h6": int((o[:, 5] <= -50).sum())}
        ball, bst = oof.boot({k: Q[k] for k in show}, o, mi, B=B), oof.boot({k: Q[k] for k in show}, o, mi, B=B, storm=True)
        rows = []
        for k in show:
            for h in (1, 3, 6, 12):
                rows.append(dict(model=k, h=h, rmse=oof.rmse(Q[k], o)[h - 1], rmse_lo=np.percentile(ball[k][:, h - 1], 2.5), rmse_hi=np.percentile(ball[k][:, h - 1], 97.5),
                                 storm_rmse=oof.rmse(Q[k], o, True)[h - 1], storm_lo=np.percentile(bst[k][:, h - 1], 2.5), storm_hi=np.percentile(bst[k][:, h - 1], 97.5)))
        T = pd.DataFrame(rows); T.to_csv(out / f"rmse_{sname}.csv", index=False)
        print(f"\n##### {sname}: P1 storm-hour RMSE (targets <= -50 nT), nT [95% CI]"); print(T[T.h.isin((3, 6, 12))].pivot(index="model", columns="h", values="storm_rmse").round(2).to_string())
        if "stack" in Q:
            r["P1_stack_minus_persistence_storm"] = {h: [float(oof.rmse(Q["stack"], o, True)[h - 1] - oof.rmse(Q["persistence"], o, True)[h - 1]),
                                                       *np.percentile(bst["stack"][:, h - 1] - bst["persistence"][:, h - 1], [2.5, 97.5]).tolist()] for h in (3, 6, 12)}
            print("P1 stack - persistence (storm RMSE; negative = better) [point, lo, hi]:", {h: np.round(v, 2).tolist() for h, v in r["P1_stack_minus_persistence_storm"].items()})
        ev_rows = []
        for thr in (-50, -100):
            for h in (3, 6, 12):
                for k in show:
                    s = onset.exceed_scores(Q[k][:, h - 1] <= thr, o[:, h - 1] <= thr, mi, B)
                    ev_rows.append(dict(thr=thr, h=h, model=k, **s))
        E = pd.DataFrame(ev_rows); E.to_csv(out / f"hourly_tss_{sname}.csv", index=False)
        print(f"\n{sname}: P2 hourly exceedance TSS at -100 nT, h=6:"); print(E[(E.thr == -100) & (E.h == 6)][["model", "POD", "FAR", "TSS", "TSS_lo", "TSS_hi"]].round(3).to_string(index=False))
        sel = {k: Q[k] for k in show if k in ("persistence", "stack") or k.endswith((":tcn", ":coupled"))}
        On = onset.onset_table(sel, o, d0, mi, B=B); On.to_csv(out / f"onset_{sname}.csv", index=False)
        Pk = pd.concat([onset.peak_table(sel, o, d0, ix, t, B=B) for t in (-50, -100)]); Pk.to_csv(out / f"peak_{sname}.csv", index=False)
        print(f"\n{sname}: onset-conditioned TSS (window def.), thr -50:"); print(On[(On.thr == -50) & (On.defn == "window")].pivot(index="model", columns="h", values="TSS").round(3).to_string())
        r["confusion"] = {f"{k}|h{h}": onset.confusion(Q[k][:, h - 1], o[:, h - 1]).tolist() for k in sel for h in (6, 12)}
        r["min_obs_dst"] = float(np.nanmin(o)); r["n_hours_le_-100"] = int((o[:, 0] <= -100).sum()); r["n_hours_le_-150"] = int((o[:, 0] <= -150).sum())
        if dev_min is not None:
            r["stronger_than_training"] = bool(r["min_obs_dst"] < dev_min); r["dev_min"] = float(dev_min)
        if cstate is not None and "stack" in Q:
            gam, cres = cstate["gamma"], {}
            for h in (1, 3, 6, 12):
                rr = cf.run_aci(Q["stack"][:, h - 1], o[:, h - 1], ix, h, cstate["alpha"], gam, state=json.loads(json.dumps(cstate["states"][str(h)])))
                cres[str(h)] = cf.coverage(Q["stack"][:, h - 1], o[:, h - 1], rr["q"], rr["valid"], mi, B)
            r["conformal"] = cres
            print(f"\n{sname}: conformal coverage (target {1 - cstate['alpha']:.2f}, state frozen from dev OOF):")
            for h in (3, 6, 12):
                print(f"  h={h}: " + " | ".join(f"{k}: {v['cov']:.3f} [{v['lo']:.3f},{v['hi']:.3f}]" for k, v in cres[str(h)].items() if k in ("all", "storm")))
        if sname == "test_2021_25" and "stack" in Q:                      # label-version sensitivity
            sens = []
            for lab, yy in (("2021-22", (2021, 2022)), ("2023-25", (2023, 2025))):
                mm = (year[m] >= yy[0]) & (year[m] <= yy[1])
                if mm.sum() > 50:
                    sens.append(dict(years=lab, n=int(mm.sum()), **{f"{k}_storm_h6": float(oof.rmse(Q[k][mm], o[mm], True)[5]) for k in ("persistence", "stack")}))
            r["label_sensitivity"] = sens; print("label-version sensitivity (storm RMSE h6):", sens)
        rep[sname] = r
    (out / "test_report.json").write_text(json.dumps(rep, indent=1, default=float))
    return rep


def figures(rep, models=("persistence", "stack")):
    import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
    fig_dir = ROOT / "figures"; fig_dir.mkdir(exist_ok=True)
    lab = ["quiet", "weak", "moderate", "intense"]
    r = rep.get("test_2021_25", {}).get("confusion", {})
    for h in (6, 12):
        ks = [k for k in r if k.endswith(f"|h{h}")]
        if not ks:
            continue
        fig, axs = plt.subplots(1, len(ks), figsize=(3.4 * len(ks), 3.6))
        for ax, k in zip(np.atleast_1d(axs), ks):
            cm = np.array(r[k]); rn = cm / np.maximum(cm.sum(1, keepdims=True), 1)
            ax.imshow(rn, cmap="Blues", vmin=0, vmax=1)
            for i in range(4):
                for j in range(4):
                    ax.text(j, i, f"{cm[i, j]:,}\n{rn[i, j]:.0%}", ha="center", va="center", fontsize=7, color="white" if rn[i, j] > .5 else "black")
            ax.set_xticks(range(4)); ax.set_xticklabels(lab, rotation=40, fontsize=7); ax.set_yticks(range(4)); ax.set_yticklabels(lab, fontsize=7); ax.set_title(k.split("|")[0], fontsize=8)
        fig.suptitle(f"TEST 2021-25 4-class confusion, lead {h} h (rows normalised)", y=1.02); fig.tight_layout(); fig.savefig(fig_dir / f"test_confusion_h{h}.png", dpi=200, bbox_inches="tight"); plt.close(fig)


def analyze_stage(a):
    z = np.load(OUT / "test_preds.npz")
    P = {k[2:].replace("__", ":"): z[k] for k in z.files if k.startswith("p_")}
    sw = json.loads((ROOT / "results" / "stack_weights.json").read_text())
    cs = json.loads((ROOT / "results" / "conformal_state.json").read_text()) if (ROOT / "results" / "conformal_state.json").exists() else None
    dmin = min(float(np.nanmin(np.load(f)["obs"])) for f in (ROOT / "results" / "cv").glob("*/*_f*_s*.npz"))
    rep = analyze(P, z["obs"], z["dst0"], z["mid"], z["year"], z["idx"], OUT, cs, dmin, sw)
    if not a.dry_run:
        figures(rep)
    print(f"\nsaved {OUT}/*.csv, {OUT}/test_report.json" + ("" if a.dry_run else ", figures/test_confusion_h6/h12.png"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["all", "fit", "analyze"], default="all")
    ap.add_argument("--allow-dirty", action="store_true")
    ap.add_argument("--force-deviation", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    if a.dry_run:
        OUT = ROOT / "results" / "dryrun"
    if a.stage in ("all", "fit"):
        if not a.dry_run and fit_done() and not a.force_deviation:
            sys.exit("fit already completed once (results/test_access_log.csv). Use --stage analyze, or --force-deviation (logged).")
        if not a.dry_run and sh("git", "status", "--porcelain") and not a.allow_dirty:
            sys.exit("git tree not clean: commit everything (PROTOCOL + results) first, or --allow-dirty.")
        if not a.dry_run:
            log_access("DEVIATION_refit" if fit_done() else "fit_start")
        fit_stage(a)
    if a.stage in ("all", "analyze"):
        if a.stage == "analyze" and not a.dry_run:
            log_access("reanalysis")
        analyze_stage(a)
