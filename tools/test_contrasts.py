"""POST-HOC, EXPLORATORY paired contrasts on the SAVED test predictions (no refit, no new test access).  python tools/test_contrasts.py
 1. paired month-cluster bootstrap of storm / all-hours RMSE differences between model pairs
 2. paired hourly-exceedance TSS (-100 nT, 6 h) differences vs persistence
 3. threshold-free onset AUC on the test period (fair across models that differ in calibration)
 4. prints the report fields the write-up needs (deepest test hour, peak depth/timing)
Writes results/test/contrasts.csv, onset_roc_test.csv."""
import json, os, sys
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(os.environ.get("STORM_ROOT", Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src")); sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from stormtime import oof, onset
import evaluate_test as E

OUT = ROOT / "results" / "test"
z = np.load(OUT / "test_preds.npz")
m = (z["year"] >= 2021) & (z["year"] <= 2025)
P = {k[2:].replace("__", ":"): z[k][m] for k in z.files if k.startswith("p_")}
obs, mid, d0 = z["obs"][m], z["mid"][m], z["dst0"][m]
P["persistence"] = np.repeat(d0[:, None], oof.H, 1)
P["stack"] = E.stack_pred(P, json.loads((ROOT / "results" / "stack_weights.json").read_text()))
keep = [k for k in ("stack", "tcn:tcn", "lstm:lstm", "ude:coupled", "ude_hybrid:coupled", "persistence") if k in P]
B = 500
bs = {s: oof.boot({k: P[k] for k in keep}, obs, mid, B=B, storm=s) for s in (False, True)}      # same seed => same resampling => paired
PAIRS = [("stack", "tcn:tcn"), ("stack", "lstm:lstm"), ("ude:coupled", "tcn:tcn"), ("ude_hybrid:coupled", "tcn:tcn"), ("ude:coupled", "lstm:lstm"), ("ude_hybrid:coupled", "ude:coupled"), ("stack", "persistence")]
rows = []
for a, b in PAIRS:
    if a in P and b in P:
        for s in (True, False):
            for h in (3, 6, 12):
                pt = oof.rmse(P[a], obs, s)[h - 1] - oof.rmse(P[b], obs, s)[h - 1]
                lo, hi = np.percentile(bs[s][a][:, h - 1] - bs[s][b][:, h - 1], [2.5, 97.5])
                rows.append(dict(contrast=f"{a} - {b}", subset="storm" if s else "all", h=h, diff_nT=pt, lo=lo, hi=hi, excludes_zero=bool(lo > 0 or hi < 0)))
C = pd.DataFrame(rows)
pd.set_option("display.width", 200)
print("PAIRED RMSE DIFFERENCES (nT; negative = first model better), 95% month-cluster CI, EXPLORATORY")
print(C[C.subset == "storm"].round(2).to_string(index=False))
print(C[C.subset == "all"].round(2).to_string(index=False))
# paired TSS at -100, h=6 (hourly exceedance)
u, cl = np.unique(mid, return_inverse=True); Cn = len(u)
W = np.random.default_rng(0).multinomial(Cn, np.full(Cn, 1.0 / Cn), size=B).astype(float)
tss = {k: onset._scores(*[W @ x for x in onset._counts(P[k][:, 5] <= -100, obs[:, 5] <= -100, cl, Cn)])["TSS"] for k in keep}
print("\nPAIRED hourly TSS (-100 nT, 6 h): first minus persistence [95% CI]")
for k in keep:
    if k != "persistence":
        d = tss[k] - tss["persistence"]
        print(f"  {k:20s} {np.nanmean(tss[k]) - np.nanmean(tss['persistence']):+.3f} [{np.nanpercentile(d, 2.5):+.3f}, {np.nanpercentile(d, 97.5):+.3f}]")
        rows.append(dict(contrast=f"TSS(-100,h6) {k} - persistence", subset="tss", h=6, diff_nT=np.nanmean(d), lo=np.nanpercentile(d, 2.5), hi=np.nanpercentile(d, 97.5), excludes_zero=bool(np.nanpercentile(d, 2.5) > 0 or np.nanpercentile(d, 97.5) < 0)))
pd.DataFrame(rows).to_csv(OUT / "contrasts.csv", index=False)
# onset AUC on test
ar = []
for thr in (-50,):
    for h in (3, 6, 12):
        for k in keep:
            if k == "persistence":
                continue
            R = onset.roc_curve(P[k], obs, d0, mid, thr, h, B=100)
            ar.append(dict(thr=thr, h=h, model=k, AUC=R["auc"], AUC_lo=R["auc_lo"], AUC_hi=R["auc_hi"], TSS_max=R["tss_max"], n_events=R["n_events"]))
A = pd.DataFrame(ar); A.to_csv(OUT / "onset_roc_test.csv", index=False)
print("\nTEST onset AUC (thr -50, window def.), [95% CI]:")
print(A.assign(AUC_txt=A.apply(lambda r: f"{r.AUC:.3f} [{r.AUC_lo:.3f},{r.AUC_hi:.3f}]", axis=1)).pivot(index="model", columns="h", values="AUC_txt").to_string())
print("TEST onset TSS_max:"); print(A.pivot(index="model", columns="h", values="TSS_max").round(3).to_string())
rep = json.loads((OUT / "test_report.json").read_text()).get("test_2021_25", {})
print("\nREPORT FIELDS:", {k: rep.get(k) for k in ("n_rows", "n_storm_hours_h6", "min_obs_dst", "dev_min", "stronger_than_training", "n_hours_le_-100", "n_hours_le_-150")})
pk = OUT / "peak_test_2021_25.csv"
if pk.exists():
    p = pd.read_csv(pk); p = p[p.model.isin(["persistence", "stack"])]
    print("\nPEAK depth/timing, test (thr, model, lead bin, n_origins, n_events, depth_bias, depth_MAE, timing_MAE_h):")
    print(p[["thr", "model", "lead_to_peak", "n_origins", "n_events", "depth_bias", "depth_MAE", "timing_MAE_h"]].round(1).to_string(index=False))
if "STORM_ROOT" not in os.environ:
    E.log_access("reanalysis", "test_contrasts.py (post-hoc paired contrasts on saved predictions)")
