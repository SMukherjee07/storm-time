"""Pure-numpy tests (no torch, no real data). Synthetic arrays live ONLY here, as unit-test fixtures."""
import sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src")); sys.path.insert(0, str(ROOT / "tools"))
from stormtime import onset, conformal as cf

H = 12


def fake(n=6000, seed=0):
    rng = np.random.default_rng(seed)
    dst = np.zeros(n + 40)
    for s in rng.integers(100, n - 50, 25):                       # storm bumps
        dst[s:s + 30] += -150 * np.exp(-((np.arange(30) - 8) ** 2) / 40)
    dst += rng.normal(0, 3, len(dst)) - 5
    idx = np.arange(n)
    obs = np.stack([dst[idx + h] for h in range(1, H + 1)], 1)
    mid = 2000 * 12 + idx // 720
    return idx, obs, dst[idx], mid


def test_perfect_forecast_onset_tss_one_persistence_zero():
    idx, obs, d0, mid = fake()
    T = onset.onset_table(dict(persistence=np.repeat(d0[:, None], H, 1), perfect=obs), obs, d0, mid, thr_list=(-50,), hs=(6,), B=20)
    p = T[(T.model == "persistence") & (T.defn == "window")].iloc[0]
    q = T[(T.model == "perfect") & (T.defn == "window")].iloc[0]
    assert p.POD == 0 and abs(q.TSS - 1) < 1e-9 and q.n_obs_events > 0


def test_peak_table_perfect_has_zero_error():
    idx, obs, d0, mid = fake()
    PK = onset.peak_table(dict(perfect=obs, persistence=np.repeat(d0[:, None], H, 1)), obs, d0, idx, -50, B=20)
    assert (PK[PK.model == "perfect"].depth_MAE < 1e-9).all() and (PK[PK.model == "perfect"].timing_MAE_h < 1e-9).all()
    assert PK[PK.model == "persistence"].depth_MAE.min() > 1


def test_aci_coverage_near_target_and_delay_respected():
    rng = np.random.default_rng(1)
    n = 40000
    idx = np.arange(n); pred = rng.normal(-20, 30, n); y = pred + rng.normal(0, 8, n) * (1 + (pred < -50))
    r = cf.run_aci(pred, y, idx, 6, alpha=0.1, gamma=0.01)
    v = r["valid"]; cov = (np.abs(y - pred) <= r["q"])[v].mean()
    assert abs(cov - 0.9) < 0.02
    cv = cf.coverage(pred, y, r["q"], v, idx // 720, B=50)
    assert abs(cv["storm"]["cov"] - 0.9) < 0.04                    # Mondrian: storm-class coverage also near target
    # state continuation == single pass
    a = cf.run_aci(pred[:20000], y[:20000], idx[:20000], 6, 0.1, 0.01)
    b = cf.run_aci(pred[20000:], y[20000:], idx[20000:], 6, 0.1, 0.01, state=a["state"])
    assert abs((np.abs(y[20000:] - pred[20000:]) <= b["q"])[b["valid"]].mean() - 0.9) < 0.03


def test_analyze_end_to_end(tmp_path):
    import evaluate_test as E
    idx, obs, d0, mid = fake(8000)
    rng = np.random.default_rng(0)
    year = np.where(idx < 5000, 2021, 2023)
    P = {"tcn:tcn": obs + rng.normal(0, 6, obs.shape), "ude:coupled": obs + rng.normal(0, 7, obs.shape)}
    sw = dict(names=["tcn:tcn", "ude:coupled", "persistence"], weights_final_per_h=[[0.5, 0.4, 0.1]] * H)
    cs = dict(alpha=0.1, gamma=0.01, states={str(h): cf.new_state() for h in range(1, 13)})
    rep = E.analyze(P, obs, d0, mid, year, idx, tmp_path, cs, dev_min=-200.0, sw=sw, B=20)
    r = rep["test_2021_25"]
    assert r["P1_stack_minus_persistence_storm"][6][0] < 0 and "conformal" in r and "label_sensitivity" in r
    assert (tmp_path / "test_report.json").exists()


def test_roc_auc_perfect_and_noise():
    idx, obs, d0, mid = fake()
    R = onset.roc_curve(obs, obs, d0, mid, -50, 6, B=20)
    assert R["auc"] > 0.98 and R["tss_max"] > 0.95
    rng = np.random.default_rng(3)
    N = onset.roc_curve(rng.normal(-10, 30, obs.shape), obs, d0, mid, -50, 6, B=20)
    assert abs(N["auc"] - 0.5) < 0.1


def test_make_figs_data_runs(tmp_path):
    import importlib.util, types, pandas as pd
    spec = importlib.util.spec_from_file_location("mfd", ROOT / "tools" / "make_figs_data.py"); m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    t = pd.date_range("2002-01-01", "2004-12-31 23:00", freq="h"); n = len(t); rng = np.random.default_rng(0)
    dst = rng.normal(-10, 15, n); dst[rng.random(n) < .01] = np.nan
    dev = types.SimpleNamespace(time=t.to_series(), dst=dst, vbs=np.abs(rng.normal(1, 1, n)), year=t.year.to_numpy(), F=rng.normal(size=(n, 3)), feat_names=["a", "b", "c"],
                                events_per_year=lambda thr: {2002: 3, 2003: 5})
    m.make(dev, tmp_path)
    assert (tmp_path / "fig_missing_by_year.png").exists() and (tmp_path / "fig_storm_2003.png").exists()


def test_stack_pred_with_unfitted_zero_weight_family():
    import evaluate_test as E
    P = {"tcn:tcn": np.ones((5, 12)), "persistence": np.zeros((5, 12))}
    sw = dict(names=["mlp:mlp", "tcn:tcn", "persistence"], weights_final_per_h=[[0.0, 0.7, 0.3]] * 12)
    assert np.allclose(E.stack_pred(P, sw), 0.7)


def test_perf_fig_and_hp_compare(tmp_path):
    import importlib.util
    spec = importlib.util.spec_from_file_location("mpf", ROOT / "tools" / "make_perf_figs.py")
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    idx, obs, d0, mid = fake(3000); rng = np.random.default_rng(0)
    P = {"persistence": np.repeat(d0[:, None], 12, 1), "stack": obs + rng.normal(0, 5, obs.shape), "tcn:tcn": obs + rng.normal(0, 6, obs.shape)}
    m.plot_rmse(P, obs, mid, tmp_path / "p.png", "t", oracle=obs + rng.normal(0, 3, obs.shape), B=20)
    assert (tmp_path / "p.png").exists()
    spec = importlib.util.spec_from_file_location("hp", ROOT / "tools" / "hp_sensitivity.py"); h = importlib.util.module_from_spec(spec); spec.loader.exec_module(h)
    mk = lambda s: {f: dict(p=obs + np.random.default_rng(f).normal(0, s, obs.shape), obs=obs, mid=mid, idx=idx) for f in (0, 2)}
    folds, rows = h.compare(mk(5.0), mk(8.0), B=20)
    assert folds == [0, 2] and rows[(False, 6)][2] > 0 and rows[(False, 6)][3] > 0      # worse variant: positive diff, CI above 0


def test_test_contrasts_script_runs(tmp_path, monkeypatch):
    import importlib.util, json as js, os
    from pathlib import Path as Pth
    idx, obs, d0, mid = fake(6000); rng = np.random.default_rng(0)
    (tmp_path / "results" / "test").mkdir(parents=True)
    year = np.where(idx < 3000, 2021, 2023)
    np.savez(tmp_path / "results" / "test" / "test_preds.npz", idx=idx, obs=obs, dst0=d0, mid=mid, year=year,
             **{"p_tcn__tcn": obs + rng.normal(0, 6, obs.shape), "p_lstm__lstm": obs + rng.normal(0, 6, obs.shape), "p_ude__coupled": obs + rng.normal(0, 7, obs.shape), "p_ude_hybrid__coupled": obs + rng.normal(0, 7, obs.shape)})
    (tmp_path / "results" / "stack_weights.json").write_text(js.dumps(dict(names=["tcn:tcn", "lstm:lstm", "ude:coupled", "ude_hybrid:coupled", "persistence"], weights_final_per_h=[[.3, .3, .2, .2, 0]] * 12)))
    (tmp_path / "results" / "test" / "test_report.json").write_text(js.dumps({"test_2021_25": {"min_obs_dst": -200}}))
    monkeypatch.setenv("STORM_ROOT", str(tmp_path))
    spec = importlib.util.spec_from_file_location("tc", ROOT / "tools" / "test_contrasts.py"); mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    assert (tmp_path / "results" / "test" / "contrasts.csv").exists() and (tmp_path / "results" / "test" / "onset_roc_test.csv").exists()
