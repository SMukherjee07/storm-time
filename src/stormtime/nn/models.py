"""Models. Every model: forward(batch, **kw) -> Dst_hat (B,H) in nT.  Black boxes predict Dst_i + 50*net(x)."""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

from .. import burton_map as bm
from .data import H, L, KLAGS

OUT = 50.0


def n_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


# ------------------------------------------------------------------ black boxes
class MLP(nn.Module):
    def __init__(self, nin, hid=(512, 256), p=0.1):
        super().__init__()
        layers, d = [], nin * L
        for h in hid:
            layers += [nn.Linear(d, h), nn.GELU(), nn.Dropout(p)]
            d = h
        self.net = nn.Sequential(*layers, nn.Linear(d, H))

    def forward(self, b, **kw):
        return b["dst0"][:, None] + OUT * self.net(b["x"].flatten(1))


class LSTMCellScratch(nn.Module):
    """LSTM cell from the equations: i,f,g,o = split(W_x x + W_h h + b); c' = f*c + i*g; h' = o*tanh(c')."""

    def __init__(self, nin, hid):
        super().__init__()
        self.hid = hid
        self.Wx = nn.Linear(nin, 4 * hid)
        self.Wh = nn.Linear(hid, 4 * hid, bias=False)
        with torch.no_grad():
            self.Wx.bias.zero_()
            self.Wx.bias[hid:2 * hid] = 1.0          # forget-gate bias = 1

    def step(self, px, h, c):
        g = px + self.Wh(h)
        i, f, gg, o = g.chunk(4, -1)
        c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(gg)
        h = torch.sigmoid(o) * torch.tanh(c)
        return h, c


class LSTM(nn.Module):
    def __init__(self, nin, hid=64, layers=1, p=0.1, stride=2):
        super().__init__()
        self.stride = stride
        self.cells = nn.ModuleList([LSTMCellScratch(nin if k == 0 else hid, hid) for k in range(layers)])
        self.hid, self.drop = hid, nn.Dropout(p)
        self.head = nn.Sequential(nn.Linear(hid + 1, 64), nn.GELU(), nn.Linear(64, H))

    def forward(self, b, **kw):
        x = b["x"][:, (L - 1) % self.stride::self.stride]          # sub-sampled history (keeps the latest record)
        B = x.shape[0]
        for cell in self.cells:
            px = cell.Wx(x)                              # input projection for all steps at once
            h = c = x.new_zeros(B, self.hid)
            outs = []
            for t in range(x.shape[1]):
                h, c = cell.step(px[:, t], h, c)
                outs.append(h)
            x = self.drop(torch.stack(outs, 1))
        return b["dst0"][:, None] + OUT * self.head(torch.cat([x[:, -1], x.new_zeros(B, 1)], -1))


class CausalConv(nn.Module):
    def __init__(self, cin, cout, k, d):
        super().__init__()
        self.pad = (k - 1) * d
        self.conv = nn.Conv1d(cin, cout, k, dilation=d)

    def forward(self, x):
        return self.conv(Fn.pad(x, (self.pad, 0)))


class TCNBlock(nn.Module):
    def __init__(self, c, k, d, p):
        super().__init__()
        self.c1, self.c2 = CausalConv(c, c, k, d), CausalConv(c, c, k, d)
        self.norm, self.drop = nn.GroupNorm(1, c), nn.Dropout(p)

    def forward(self, x):
        y = self.drop(Fn.gelu(self.c1(self.norm(x))))
        y = self.drop(Fn.gelu(self.c2(y)))
        return x + y


class TCNEncoder(nn.Module):
    """Causal dilated residual TCN; receptive field = 1 + 2*(k-1)*sum(dilations) steps (127 at stride 1, 63 at stride 2 = 126 h >= L)."""

    def __init__(self, nin, ch=48, k=3, dil=None, p=0.1, stride=1):
        super().__init__()
        self.stride = stride
        dil = dil or ((1, 2, 4, 8, 16, 32) if stride == 1 else (1, 2, 4, 8, 16))
        self.inp = nn.Conv1d(nin, ch, 1)
        self.blocks = nn.Sequential(*[TCNBlock(ch, k, d, p) for d in dil])
        self.ch = ch

    def forward(self, x):                                  # (B,L,F) -> (B,ch)
        x = x[:, (L - 1) % self.stride::self.stride]
        return self.blocks(self.inp(x.transpose(1, 2)))[:, :, -1]


class TCN(nn.Module):
    def __init__(self, nin, ch=48, stride=2):
        super().__init__()
        self.enc = TCNEncoder(nin, ch, stride=stride)
        self.head = nn.Sequential(nn.Linear(ch, 64), nn.GELU(), nn.Linear(64, H))

    def forward(self, b, **kw):
        return b["dst0"][:, None] + OUT * self.head(self.enc(b["x"]))


# ------------------------------------------------------------------ physics-structured model
def _mlp1(h=16):
    return nn.Sequential(nn.Linear(1, h), nn.Tanh(), nn.Linear(h, h), nn.Tanh(), nn.Linear(h, 1))


_GL_T, _GL_W = np.polynomial.legendre.leggauss(8)
_GL_T, _GL_W = (_GL_T + 1) / 2, _GL_W / 2                    # nodes/weights on [0,1]


class Physics(nn.Module):
    """Exact-map ring-current ODE  D'_{k} = a D'_{k-1} + Q tau (1-a),  a = exp(-1/tau),  D* = D' + delta.
    u_k = sum_j softmax(w)_j v[i+k-1+j] (learned driver kernel, lags -3..+1, nb 04c);
    Q(u) = -int_0^u g(s) ds, g = softplus(MLP) >= 0  => Q <= 0, monotone, Q(0)=0 (Gauss-Legendre quadrature);
    tau(u) = tau_min + (tau_max - tau_min) sigmoid(MLP(u)); delta = learnable quiet-time offset (nT)."""

    def __init__(self, learn_tau=True, learn_q=True, kernel=True, offset=True, tail="free", umax=25.0, tau_rng=(1.5, 40.0)):
        super().__init__()
        self.gq, self.tq = _mlp1(), _mlp1()
        self.kw = nn.Parameter(torch.zeros(len(KLAGS)), requires_grad=kernel)
        with torch.no_grad():
            self.kw[:] = torch.tensor([-2.0, -1.0, 0.0, 2.0, 0.5])       # start near "driver at lag 0"
        self.delta = nn.Parameter(torch.zeros(()), requires_grad=offset)
        self.learn_tau, self.learn_q, self.tail, self.umax, self.tau_rng = learn_tau, learn_q, tail, umax, tau_rng
        self.register_buffer("gl_t", torch.tensor(_GL_T, dtype=torch.float32))
        self.register_buffer("gl_w", torch.tensor(_GL_W, dtype=torch.float32))
        self.warm_start()
        for m, flag in ((self.gq, learn_q), (self.tq, learn_tau)):
            for p in m.parameters():
                p.requires_grad = flag

    def g(self, w):                                          # injection slope (nT/h per mV/m) >= 0
        if self.tail == "linear":
            w = torch.clamp(w, max=self.umax)
        return Fn.softplus(self.gq(torch.log1p(w)[..., None])[..., 0]) * 3.0

    def Q(self, u):
        s = u[..., None] * self.gl_t                         # (...,8)
        return -u * (self.g(s) * self.gl_w).sum(-1)

    def tau(self, u):
        lo, hi = self.tau_rng
        return lo + (hi - lo) * torch.sigmoid(self.tq(torch.log1p(u)[..., None])[..., 0])

    def warm_start(self, steps=400):
        """Fit g and tau to the OM2000 curves so optimisation starts at the literature physics."""
        u = torch.linspace(0, 25, 200)
        tq_t = torch.tensor(bm.om2000_tau(u.numpy()), dtype=torch.float32)
        slope = torch.tensor(np.where(u.numpy() > bm.OM_EC, 4.4, 1e-3), dtype=torch.float32)
        opt = torch.optim.Adam(list(self.gq.parameters()) + list(self.tq.parameters()), 1e-2)
        for _ in range(steps):
            opt.zero_grad()
            loss = ((self.g(u) - slope) ** 2).mean() + (((self.tau(u) - tq_t) / 5) ** 2).mean()
            loss.backward()
            opt.step()

    def eff_driver(self, vwin):                              # (B,H+4) -> (B,H)
        w = torch.softmax(self.kw, 0)
        return (vwin.unfold(1, len(KLAGS), 1) * w).sum(-1)

    def rollout(self, b, vwin, pressure="frozen"):
        u = self.eff_driver(vwin)
        tau, Q = self.tau(u), self.Q(u)
        a = torch.exp(-1.0 / tau)
        D = b["dstar0"] - self.delta
        outs = []
        for k in range(H):
            D = a[:, k] * D + Q[:, k] * tau[:, k] * (1 - a[:, k])
            outs.append(D)
        Dp = torch.stack(outs, 1) + self.delta
        sp = b["sqrtpf"] if pressure == "true" else b["sqrtp0"][:, None]
        return Dp + bm.B_P * sp - bm.C_P


class ResidualHead(nn.Module):
    """Small NN correction on top of the physics (hybrid 'physics + neural residual'); L2-penalised."""

    def __init__(self, nin, steps=12, hid=64, scale=10.0):
        super().__init__()
        self.steps, self.scale = steps, scale
        self.net = nn.Sequential(nn.Linear(nin * steps, hid), nn.GELU(), nn.Linear(hid, H))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        return self.scale * self.net(x[:, -self.steps:].flatten(1))


class DriverNet(nn.Module):
    """Forecasts v_{i+1..i+H} (mV/m, >=0) from the history window (TCN encoder)."""

    def __init__(self, nin, ch=32, stride=2):
        super().__init__()
        self.enc = TCNEncoder(nin, ch, stride=stride)
        self.head = nn.Sequential(nn.Linear(ch + 1, 64), nn.GELU(), nn.Linear(64, H))

    def forward(self, b):
        z = self.enc(b["x"])
        v0 = b["vwin"][:, 3:4]
        out = self.head(torch.cat([z, torch.log1p(v0)], -1))
        z = (torch.log1p(v0) + out).clamp(max=5.0)       # log1p(v_hat) = persistence + learned correction
        return Fn.softplus(torch.expm1(z), beta=10.0)    # smooth ReLU: v_hat >= 0


class UDE(nn.Module):
    """Physics (+ optional residual head) with a selectable driver provider.
    mode: oracle (true future drivers; diagnostic) | frozen | damped(T) | learned (DriverNet)."""

    def __init__(self, nin, physics: Physics, resid=False, driver: DriverNet | None = None):
        super().__init__()
        self.phys = physics
        self.res = ResidualHead(nin) if resid else None
        self.driver = driver
        self.T = 5.0

    def vwin_for(self, b, mode, T=None):
        known, v0 = b["vwin"][:, :4], b["vwin"][:, 3:4]
        if mode == "oracle":
            return b["vwin"]
        k = torch.arange(1, H + 1, device=v0.device, dtype=v0.dtype)[None, :]
        if mode == "frozen":
            fut = v0.expand(-1, H)
        elif mode == "damped":
            fut = v0 * torch.exp(-k / (T or self.T))
        elif mode == "zero":
            fut = v0.new_zeros(v0.shape[0], H)                 # pure recovery: no future driving
        elif mode == "learned":
            fut = self.driver(b)
        else:
            raise ValueError(mode)
        return torch.cat([known, fut], 1)

    def forward(self, b, mode="oracle", T=None, **kw):
        pr = "true" if mode == "oracle" else "frozen"
        out = self.phys.rollout(b, self.vwin_for(b, mode, T), pr)
        if self.res is not None:
            out = out + self.res(b["x"])
        return out

    def reg(self, b):
        r = 0.0
        if self.res is not None:
            r = r + 1e-3 * (self.res(b["x"]) ** 2).mean()
        return r
