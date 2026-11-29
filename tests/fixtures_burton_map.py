"""UNIT-TEST FIXTURES ONLY (same rule as tests/helpers.py): never imported by src/ or notebooks/.
Generates series that obey the exact Burton map so estimator math can be checked analytically."""
import numpy as np

# driver values chosen so each falls in a distinct EDGES bin: 0 | (0.25,.5] | (2,3] | (4,6]
V_SET = np.array([0.0, 0.4, 2.5, 5.0])
TAU_SET = np.array([18.0, 15.0, 8.0, 5.0])
Q_SET = np.array([0.0, 0.0, -9.0, -20.0])


def exact_series(n=60000, seed=0, meas_sd=0.0, persist=0.8):
    rng = np.random.default_rng(seed)
    k = np.empty(n, int)
    k[0] = 0
    for t in range(1, n):  # sticky random switching between driver states
        k[t] = k[t - 1] if rng.random() < persist else rng.integers(0, len(V_SET))
    v = V_SET[k]
    D = np.zeros(n)
    for t in range(n - 1):
        a = np.exp(-1.0 / TAU_SET[k[t]])
        D[t + 1] = a * D[t] + Q_SET[k[t]] * TAU_SET[k[t]] * (1 - a)
    obs = D + rng.normal(0, meas_sd, n)
    return obs, v, D
