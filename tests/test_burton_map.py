import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))   # repo/src on path
sys.path.insert(0, str(Path(__file__).resolve().parent))               # tests/ (fixtures)

import numpy as np
import pytest

from stormtime import burton_map as bm
from fixtures_burton_map import V_SET, TAU_SET, Q_SET, exact_series


def _bins_for(v):
    return bm.bin_index(V_SET, bm.EDGES)


def _estimate(obs, v, min_n=200):
    t, x, y, z, vv = bm.build_pairs(obs, v, lag=0)
    S = bm.suff_stats(x, y, z, vv, np.zeros(len(x), int), 1, bm.EDGES)
    return bm.estimate(S[0], min_n=min_n), S


def test_bin_assignment():
    k = bm.bin_index(np.array([0.0, 0.1, 0.25, 0.2500001, 0.5, 19.9, 20.0, 25.0]))
    assert list(k) == [0, 1, 1, 2, 2, 10, 10, 11]


def test_tau_from_a_and_invalid():
    assert np.isclose(bm.tau_from_a(np.exp(-1 / 7.0)), 7.0)
    assert np.isnan(bm.tau_from_a(1.01)) and np.isnan(bm.tau_from_a(-0.1))


def test_noise_free_recovery_is_exact():
    obs, v, _ = exact_series(seed=1)
    est, _ = _estimate(obs, v)
    for kk, vv in enumerate(V_SET):
        b = _bins_for(vv)[kk]
        assert est["tau_ols"][b] == pytest.approx(TAU_SET[kk], rel=1e-6)
        if Q_SET[kk] != 0:
            assert est["q_ols"][b] == pytest.approx(Q_SET[kk], rel=1e-6)


def test_iv_beats_ols_under_measurement_noise():
    obs, v, _ = exact_series(seed=2, meas_sd=2.0)
    est, _ = _estimate(obs, v)
    b = _bins_for(V_SET)[0]  # v == 0 bin
    a_true = np.exp(-1 / TAU_SET[0])
    assert abs(est["a_iv"][b] - a_true) < abs(est["a_ols"][b] - a_true)


def test_bootstrap_ci_covers_truth_and_shapes():
    obs, v, _ = exact_series(n=40000, seed=3, meas_sd=1.0)
    t, x, y, z, vv = bm.build_pairs(obs, v)
    cl = (t // 500).astype(int)
    S = bm.suff_stats(x, y, z, vv, cl, cl.max() + 1)
    bs = bm.cluster_bootstrap(S, B=200, seed=0, min_n=50)
    assert bs["tau_iv"].shape == (200, len(bm.EDGES))
    med, lo, hi, valid = bm.ci(bs["tau_iv"])
    b = _bins_for(V_SET)[0]
    assert lo[b] < TAU_SET[0] < hi[b] and valid[b] > 0.9


def test_rollout_closed_form_constant_forcing():
    phys = bm.ConstBurton(d=3.0, Ec=0.5, tau_h=10.0)
    v = np.full((1, 12), 4.0)
    out = bm.rollout(np.array([-20.0]), v, phys)[0]
    Q, tau = phys.q(4.0), 10.0
    a = np.exp(-1 / tau)
    h = np.arange(1, 13)
    assert np.allclose(out, a**h * -20.0 + Q * tau * (1 - a**h))


def test_forcing_error_propagation_formula():
    # delta D_h = tau * sum_k a^{h-k} (1-a) dQ_k   (constant tau)
    tau, H = 9.0, 12
    a = np.exp(-1 / tau)
    rng = np.random.default_rng(0)
    Q = rng.uniform(-10, 0, H)
    dQ = rng.normal(0, 1, H)

    def run(q):
        D = 0.0
        for k in range(H):
            D = a * D + q[k] * tau * (1 - a)
        return D

    pred = tau * sum(a ** (H - 1 - k) * (1 - a) * dQ[k] for k in range(H))
    assert run(Q + dQ) - run(Q) == pytest.approx(pred, rel=1e-9)


def test_driver_paths_indexing_and_modes():
    vbs = np.arange(100, dtype=float)
    o = np.array([10])
    # lag 0: step 1 uses v_i (known); later steps use records i+1.. (unknown)
    assert bm.driver_paths(vbs, o, 3, 0, "oracle")[0].tolist() == [10, 11, 12]
    assert bm.driver_paths(vbs, o, 3, 0, "frozen")[0].tolist() == [10, 10, 10]
    assert bm.driver_paths(vbs, o, 3, 0, "zero")[0].tolist() == [10, 0, 0]
    d = bm.driver_paths(vbs, o, 3, 0, "damped", T=2.0)[0]
    assert np.allclose(d, [10, 10 * np.exp(-0.5), 10 * np.exp(-1.0)])
    # lag 1: step 1 uses v_{i+1} (unknown)
    assert bm.driver_paths(vbs, o, 3, 1, "frozen")[0].tolist() == [10, 10, 10]
    assert bm.driver_paths(vbs, o, 3, 1, "oracle")[0].tolist() == [11, 12, 13]


def test_damped_limits():
    vbs = np.abs(np.random.default_rng(0).normal(3, 2, 200))
    o = np.arange(10, 150)
    big = bm.driver_paths(vbs, o, 12, 0, "damped", T=1e9)
    assert np.allclose(big, bm.driver_paths(vbs, o, 12, 0, "frozen"))
    small = bm.driver_paths(vbs, o, 12, 0, "damped", T=1e-6)
    assert np.allclose(small[:, 1:], 0.0)


def test_om2000_binned_matches_pointwise_for_single_value_bins():
    v = np.array([0.0, 0.4, 2.5, 5.0] * 50)
    r = bm.om2000_binned(v)
    b = bm.bin_index(np.array([2.5]))[0]
    assert r["tau"][b] == pytest.approx(bm.om2000_tau(2.5), rel=1e-9)
    assert r["q"][b] == pytest.approx(bm.om2000_q(2.5), rel=1e-9)


def test_valid_origins_purge():
    o = bm.valid_origins(1000, 2000, L=96, H=12)
    assert o[0] - 95 == 1000 and o[-1] + 12 == 1999


def test_ols_boot_recovers_ar2_and_timescales():
    rng = np.random.default_rng(5)
    l1, l2 = np.exp(-1 / 20.0), np.exp(-1 / 3.0)
    p1, p2 = l1 + l2, -l1 * l2                     # AR(2) with known roots
    n = 60000
    x = np.zeros(n)
    for t in range(2, n):
        x[t] = p1 * x[t - 1] + p2 * x[t - 2] + rng.normal()
    X = np.column_stack([np.ones(n - 2), x[1:-1], x[:-2]])
    cl = (np.arange(n - 2) // 600).astype(int)
    G, g = bm.gram_stats(X, x[2:], cl, cl.max() + 1)
    beta, draws = bm.ols_boot(G, g, B=200)
    assert beta[1] == pytest.approx(p1, abs=0.02) and beta[2] == pytest.approx(p2, abs=0.02)
    ts, tf = bm.ar2_timescales(beta[1], beta[2])
    assert ts == pytest.approx(20.0, rel=0.15) and tf == pytest.approx(3.0, rel=0.25)
    assert np.percentile(draws[:, 2], 2.5) < p2 < np.percentile(draws[:, 2], 97.5)
