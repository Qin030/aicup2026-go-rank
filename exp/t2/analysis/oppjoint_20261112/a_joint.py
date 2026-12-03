"""對手等級共同推斷模型與多類邏輯迴歸的共用函式（由 mzse_20261120/p16x_sources.py 載入，用於對手辨識模型 D1r 的 A 分量）：
class_w（類別等權權重）、fit_lr／lr_logp（類別等權 L2 多類邏輯迴歸的擬合與 log 機率）、Joint／fit_joint（潛在對手等級模型）。
Joint：每局證據 lph＝HumanSL LR 套到對手方的 log P_h(對手等級)、lpr＝檢索的 log P_r(對手等級)、top1＝檢索最高相似度、d＝自己與對手的預期等級差；
潛在對手等級 o：log q(o) ∝ a·log P_h(o) ＋ (b0＋b1·top1)·log P_r(o) ＋ c_o；目標 P(t｜o) ∝ exp(M[o,t] ＋ β·(t−o)·d)；P(t)＝Σ_o q(o)P(t｜o)，
以類別等權 NLL（L-BFGS）擬合。載入時設 torch.set_num_threads(6)。"""
import importlib.util, json, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
from scipy.special import logsumexp
sys.path.insert(0, str(Path.cwd()))
SRC, OUT = Path("exp/t2/analysis/pid_20261110"), Path("exp/t2/analysis/oppjoint_20261112")
TOP, BETA = 50, 20.0
torch.set_num_threads(6)


def load(n, p):
    s = importlib.util.spec_from_file_location(n, p); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


J = load("pidj", SRC / "judge.py")
from src.t2_strength import r2_11_trainfit as T


def class_w(y):
    cnt = np.bincount(y, minlength=10).astype(float); return (len(y) / (10 * cnt))[y]


def fit_lr(X, y, lam, mu, sd):
    Xt = torch.from_numpy((X - mu) / sd).double(); t = torch.from_numpy(y); w = torch.from_numpy(class_w(y))
    W = torch.zeros(X.shape[1], 10, dtype=torch.float64, requires_grad=True); b = torch.zeros(10, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], max_iter=300, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad(); l = (torch.nn.functional.cross_entropy(Xt @ W + b, t, reduction="none") * w).sum() / w.sum() + lam * (W ** 2).sum(); l.backward(); return l
    opt.step(closure)
    return W.detach().numpy(), b.detach().numpy()


def lr_logp(X, Wb, mu, sd):
    z = ((X - mu) / sd) @ Wb[0] + Wb[1]; return z - logsumexp(z, axis=1, keepdims=True)


class Joint(torch.nn.Module):
    def __init__(self, use_ret=True):
        super().__init__()
        self.use_ret = use_ret
        self.a = torch.nn.Parameter(torch.tensor(1.0, dtype=torch.float64)); self.b0 = torch.nn.Parameter(torch.tensor(1.0, dtype=torch.float64))
        self.b1 = torch.nn.Parameter(torch.tensor(0.0, dtype=torch.float64)); self.c = torch.nn.Parameter(torch.zeros(10, dtype=torch.float64))
        self.M = torch.nn.Parameter(torch.zeros(10, 10, dtype=torch.float64)); self.beta = torch.nn.Parameter(torch.tensor(0.0, dtype=torch.float64))
        k = torch.arange(10, dtype=torch.float64); self.register_buffer("diff", k[None, :] - k[:, None])      # (o, t)：t − o

    def forward(self, lph, lpr, top1, d):
        z = self.a * lph + self.c
        if self.use_ret:
            z = z + (self.b0 + self.b1 * top1)[:, None] * lpr
        lq = torch.log_softmax(z, 1)                                                          # (G, o)
        lt = torch.log_softmax(self.M[None] + self.beta * self.diff[None] * d[:, None, None], 2)   # (G, o, t)
        return torch.logsumexp(lq[:, :, None] + lt, 1)                                        # (G, t)


def fit_joint(lph, lpr, top1, d, y, use_ret):
    m = Joint(use_ret); args = [torch.from_numpy(np.asarray(x, np.float64)) for x in (lph, lpr, top1, d)]
    t = torch.from_numpy(y); w = torch.from_numpy(class_w(y)); opt = torch.optim.LBFGS(m.parameters(), max_iter=500, line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad(); out = m(*args); l = -(out[torch.arange(len(t)), t] * w).sum() / w.sum() + 1e-4 * (m.M ** 2).sum(); l.backward(); return l
    opt.step(closure)
    return m
