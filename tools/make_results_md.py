"""Assemble site/content/results.md from results/ (dev out-of-fold section always; held-out test section once results/test/test_report.json exists).
Numbers are copied from files, never typed. Re-run any time.  python tools/make_results_md.py"""
import json, os
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(os.environ.get("STORM_ROOT", Path(__file__).resolve().parents[1]))
RES, TAB = ROOT / "results", ROOT / "results" / "site_tables"
TAB.mkdir(parents=True, exist_ok=True)
out = []
nice = lambda k: (k.replace("ude_hybrid:coupled", "physics+residual (coupled)").replace("ude:coupled", "physics (coupled)").replace("tcn:tcn", "TCN").replace("lstm:lstm", "LSTM").replace("mlp:mlp", "MLP"))
rd = lambda p: json.loads((RES / p).read_text()) if (RES / p).exists() else None
tab = lambda name, df: (df.to_csv(TAB / name, index=True), out.append("{{table:results/site_tables/%s}}" % name))[1]
fig = lambda cap, path: out.append(f"![{cap}](figures/{path})") if (ROOT / "figures" / path).exists() else None
P = out.append

P("## Setup recap")
P("All numbers on this tab are copied from files in the results folder by tools/make_results_md.py. Development results come from five-fold blocked cross-validation over 1995-2020 (out-of-fold predictions, 72-hour embargo), so no forecast was made by a model that saw its own year. Held-out test results come from 2021-2025 and were produced once by tools/evaluate_test.py with a frozen model set, frozen stacking weights and frozen conformal state.")
cv = RES / "cv_summary.csv"
if cv.exists():
    P("## Development: forecast error by model (out-of-fold, nT)")
    df = pd.read_csv(cv).set_index("model")
    keep = [c for c in df.columns if c.startswith(("rmse_h", "storm_h"))]
    df = df[~df.index.str.endswith(("ude_oracle", "ude_zero", "ude_frozen"))][keep].copy(); df.index = [nice(i) for i in df.index]
    tab("dev_rmse.csv", df.round(2))
    fig("Forecast error by lead time, development out-of-fold", "perf_dev_rmse.png")
    P("Storm columns score only hours where the observed Dst was at or below -50 nT. The oracle and frozen-driver physics variants are diagnostics and are left out of this table; they appear in the information-gap analysis.")
gc = rd("gc_report.json")
if gc:
    rows = {k.split("|")[0]: v for k, v in gc.items() if k.endswith("|ude_zero:ude_zero")}
    if rows:
        P("## Development: how much of the driver-information gap each model closes")
        t = pd.DataFrame({nice(k): {f"h{h}": f"{v['point'][h - 1]:.2f} [{v['lo'][h - 1]:.2f}, {v['hi'][h - 1]:.2f}]" for h in (3, 6, 12)} for k, v in rows.items() if "damped" not in k and k != "persistence"}).T
        tab("dev_gc_zero.csv", t)
        P("The coefficient is (RMSE with no future driving minus RMSE of the model) divided by (RMSE with no future driving minus RMSE with the true future driving). Zero means no better than pure recovery; one means as good as knowing the true future solar wind. Brackets are 95% month-cluster bootstrap intervals; one-hour-ahead values are omitted because the denominator is tiny there.")
roc = RES / "onset_roc.csv"
if roc.exists():
    P("## Development: forecasting storm onset")
    r = pd.read_csv(roc); r = r[(r.thr == -50) & (r.h.isin((3, 6, 12)))]
    t = r.pivot(index="model", columns="h", values="AUC").round(3); t.index = [nice(i) for i in t.index]; t.columns = [f"AUC, onset <= -50 nT within {c} h" for c in t.columns]
    tab("dev_onset_auc.csv", t)
    P("Only hours that are not yet in a storm are scored, so persistence has no skill by construction. AUC is the area under the detection-versus-false-alarm curve over all forecast thresholds, which compares models fairly even when their thresholds differ.")
    fig("ROC curves for storm onset from non-storm origins (development out-of-fold)", "onset_roc.png")
for cap, f in (("Four-class confusion matrices, 6 h ahead (development out-of-fold)", "confusion_h6.png"), ("Four-class confusion matrices, 12 h ahead (development out-of-fold)", "confusion_h12.png")):
    fig(cap, f)
co = rd("conformal_oof.json")
if co:
    P("## Development: uncertainty (adaptive conformal intervals, 90% target)")
    t = pd.DataFrame({f"h={h}": {k: f"{v['cov']:.3f} [{v['lo']:.3f}, {v['hi']:.3f}]" for k, v in co["coverage"][str(h)].items() if k in ("all", "storm")} for h in (1, 3, 6, 12)})
    tab("dev_conformal.csv", t)
    P("Coverage is on target overall and within each predicted-storm class, but it falls short for hours that turn out to be storms, because every model tends to forecast storms too shallow and the interval is centred on that forecast. We report this limitation rather than hide it.")
    fig("A 6-hour-ahead forecast with its conformal interval through the deepest development storm", "conformal_storm_h6.png")
rep = rd("test/test_report.json")
if rep and "test_2021_25" in rep:
    r = rep["test_2021_25"]
    P("## Held-out test, 2021-2025 (single run)")
    f = RES / "test" / "rmse_test_2021_25.csv"
    if f.exists():
        t = pd.read_csv(f); t = t[t.h.isin((3, 6, 12))]
        t["storm RMSE [95% CI]"] = t.apply(lambda x: f"{x.storm_rmse:.1f} [{x.storm_lo:.1f}, {x.storm_hi:.1f}]", axis=1)
        t = t.pivot(index="model", columns="h", values="storm RMSE [95% CI]"); t.index = [nice(i) for i in t.index]; t.columns = [f"storm RMSE, h={c}" for c in t.columns]
        tab("test_p1.csv", t)
    d = r.get("P1_stack_minus_persistence_storm")
    if d:
        P("Primary endpoint 1 (storm-hour RMSE, stack minus persistence, negative is better; brackets are 95% month-cluster intervals): " + "; ".join(f"h={h}: {v[0]:+.1f} nT [{v[1]:+.1f}, {v[2]:+.1f}]" for h, v in d.items()) + ".")
    f = RES / "test" / "hourly_tss_test_2021_25.csv"
    if f.exists():
        t = pd.read_csv(f); t = t[(t.thr == -100) & (t.h == 6)].set_index("model")[["POD", "FAR", "TSS", "TSS_lo", "TSS_hi"]].round(3); t.index = [nice(i) for i in t.index]
        tab("test_p2.csv", t)
        P("Primary endpoint 2: true skill statistic (hit rate minus false-alarm rate) for hours at or below -100 nT, 6 hours ahead. Hourly exceedance scores mostly reward storms already in progress, so the onset table below is the stricter test.")
    f = RES / "test" / "onset_test_2021_25.csv"
    if f.exists():
        t = pd.read_csv(f); t = t[(t.thr == -50) & (t.defn == "window")].pivot(index="model", columns="h", values="TSS").round(3); t.index = [nice(i) for i in t.index]
        tab("test_onset.csv", t)
    f = RES / "test" / "contrasts.csv"
    if f.exists():
        t = pd.read_csv(f); t = t[t.subset == "storm"]
        t["storm RMSE difference [95% CI]"] = t.apply(lambda x: f"{x.diff_nT:+.2f} [{x.lo:+.2f}, {x.hi:+.2f}]", axis=1)
        t = t.pivot(index="contrast", columns="h", values="storm RMSE difference [95% CI]"); t.columns = [f"h={c}" for c in t.columns]
        tab("test_contrasts.csv", t)
        P("Paired differences in storm-hour error (nT; negative means the first model is better), from resampling whole calendar months. These comparisons were chosen after seeing the results and are exploratory.")
    f = RES / "test" / "onset_roc_test.csv"
    if f.exists():
        t = pd.read_csv(f); t = t.assign(v=t.apply(lambda x: f"{x.AUC:.3f} [{x.AUC_lo:.3f}, {x.AUC_hi:.3f}]", axis=1)).pivot(index="model", columns="h", values="v"); t.index = [nice(i) for i in t.index]; t.columns = [f"AUC, onset <= -50 nT, h={c}" for c in t.columns]
        tab("test_onset_auc.csv", t)
    if "stronger_than_training" in r:
        P(f"Deepest hour in the test period: {r['min_obs_dst']:.0f} nT; deepest hour in the development pool: {r['dev_min']:.0f} nT. " + ("Test storms exceeded anything in training." if r["stronger_than_training"] else "No test storm exceeded the deepest training storm, so the test does not probe extrapolation."))
    if r.get("label_sensitivity"):
        P("Label-version check (storm RMSE at 6 h): " + "; ".join(f"{s['years']}: persistence {s['persistence_storm_h6']:.1f}, stack {s['stack_storm_h6']:.1f} nT (n={s['n']:,})" for s in r["label_sensitivity"]) + ". Test labels are provisional Kyoto values and may be revised.")
    if r.get("conformal"):
        t = pd.DataFrame({f"h={h}": {k: f"{v['cov']:.3f} [{v['lo']:.3f}, {v['hi']:.3f}]" for k, v in r["conformal"][str(h)].items() if k in ("all", "storm")} for h in (3, 6, 12)})
        tab("test_conformal.csv", t)
    fig("Forecast error by lead time on the 2021-2025 test period", "perf_test_rmse.png")
    fig("Four-class confusion matrices on the 2021-2025 test period, 6 h ahead", "test_confusion_h6.png")
    fig("Four-class confusion matrices on the 2021-2025 test period, 12 h ahead", "test_confusion_h12.png")
hp = RES / "hp_sensitivity.csv"
if hp.exists():
    P("## Hyperparameter sensitivity (TCN, three folds, one seed)")
    t = pd.read_csv(hp); t = t[t.h.isin((6, 12))]
    t["diff vs baseline [95% CI]"] = t.apply(lambda x: f"{x['diff']:+.2f} [{x.diff_lo:+.2f}, {x.diff_hi:+.2f}]", axis=1)
    t = t.pivot_table(index="variant", columns=["subset", "h"], values="diff vs baseline [95% CI]", aggfunc="first"); t.columns = [f"{a} RMSE, h={b}" for a, b in t.columns]
    tab("hp_sensitivity_site.csv", t)
    P("Each variant changes one setting of the TCN (learning rate or history resolution) and is compared with the baseline on the same folds and seed. Negative values mean the variant is better. These runs are a sensitivity check; they were not used to choose the final models.")
ex = RES / "extreme_holdout.csv"
if ex.exists():
    P("## Extrapolation to unseen extreme storms")
    t = pd.read_csv(ex).set_index("model"); t.index = [nice(i) for i in t.index]
    tab("extreme.csv", t.round(1))
    P("All events at or below -150 nT (plus a 72-hour margin) were removed from training; models were then scored on exactly those events. 'deep' columns score hours at or below -100 nT.")
(ROOT / "site" / "content").mkdir(parents=True, exist_ok=True)
(ROOT / "site" / "content" / "results.md").write_text("\n\n".join(out) + "\n", encoding="utf-8")
print("wrote site/content/results.md with", len([o for o in out if o.startswith('{{table')]), "tables")
