import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from stormtime.nn import data as D, models as M, train as T


def fake_batch(B=8, nin=10):
    g = torch.Generator().manual_seed(0)
    return dict(x=torch.randn(B, D.L, nin, generator=g), dst0=-20 * torch.rand(B, generator=g), y=-30 * torch.rand(B, D.H, generator=g),
                dstar0=-20 * torch.rand(B, generator=g), sqrtp0=1.5 + torch.rand(B, generator=g), sqrtpf=1.5 + torch.rand(B, D.H, generator=g),
                vwin=3 * torch.rand(B, D.NV, generator=g), idx=torch.arange(B))


@pytest.mark.parametrize("make", [lambda n: M.MLP(n), lambda n: M.LSTM(n, hid=16), lambda n: M.TCN(n, ch=16)])
def test_blackbox_shapes_and_grad(make):
    net, b = make(10), fake_batch()
    out = net(b)
    assert out.shape == (8, D.H)
    T.loss_fn(out, b["y"]).backward()
    assert all(p.grad is not None for p in net.parameters() if p.requires_grad)


def test_physics_constraints_and_modes():
    ph = M.Physics()
    u = torch.linspace(0, 25, 100)
    Q, tau = ph.Q(u), ph.tau(u)
    assert Q[0].abs() < 1e-6 and (Q[1:] <= 1e-6).all() and (Q[1:] - Q[:-1] <= 1e-5).all()   # Q(0)=0, Q<=0, monotone
    assert ((tau >= 1.5) & (tau <= 40)).all()
    # warm start approximates OM2000
    import stormtime.burton_map as bm
    assert abs(float(ph.tau(torch.tensor([0.0])).detach()) - bm.om2000_tau(0.0)) < 3.0
    ude, b = M.UDE(10, ph, resid=True, driver=M.DriverNet(10)), fake_batch()
    for mode, kw in (("oracle", {}), ("frozen", {}), ("damped", dict(T=4.0))):
        out = ude(b, mode=mode, **kw)
        assert out.shape == (8, D.H) and torch.isfinite(out).all()
    out = ude(b, mode="learned")
    (T.loss_fn(out, b["y"]) + ude.reg(b)).backward()
    assert ude.driver.head[0].weight.grad is not None


def test_physics_closed_form_when_kernel_is_lag0():
    ph = M.Physics(offset=False)
    with torch.no_grad():
        ph.kw[:] = torch.tensor([-30.0, -30.0, -30.0, 30.0, -30.0])     # all weight on lag 0
    b = fake_batch()
    b["vwin"] = torch.full_like(b["vwin"], 2.0)
    u = torch.tensor(2.0)
    a = torch.exp(-1 / ph.tau(u))
    out = ph.rollout(b, b["vwin"], "frozen")
    D0 = b["dstar0"][0]
    expect = a * D0 + ph.Q(u) * ph.tau(u) * (1 - a)
    from stormtime import burton_map as bm
    assert float(out[0, 0] - (bm.B_P * b["sqrtp0"][0] - bm.C_P)) == pytest.approx(float(expect), abs=1e-3)


def test_split_purge_and_embargo():
    n = 20000
    dev = object.__new__(D.Dev)
    dev.n, dev.year = n, np.repeat(np.arange(10), n // 10)
    dev.origins = np.arange(D.L - 1, n - D.H)
    val, tr = dev.split_origins([3, 7])
    Z = np.isin(dev.year, [3, 7])
    for i in val[::50]:
        assert Z[i - D.L + 1:i + D.H + 1].all()                                   # span fully inside val years
    for i in tr[::50]:
        lo, hi = max(i - D.L + 1 - D.EMB, 0), min(i + D.H + D.EMB, n - 1)
        assert not Z[lo:hi + 1].any()                                             # >= 72 h embargo
    assert len(np.intersect1d(val, tr)) == 0


def test_boot_rmse_shapes():
    obs = np.random.default_rng(0).normal(-20, 20, (500, D.H))
    pr = obs + np.random.default_rng(1).normal(0, 3, obs.shape)
    cl = np.arange(500) // 25
    r = T.cluster_boot_rmse({"a": pr}, obs, cl, B=50)
    assert r["a"].shape == (50, D.H) and abs(r["a"].mean() - 3) < 0.5
