"""融合與評分的共用函式（torch 執行緒 2）：SCORE＝官方分數表；official(lp, y)＝期望分數解碼後每題的官方分數；
fit_core(parts, y)＝非負 log-linear 融合權重（類別等權 NLL、L-BFGS-B）；fit_bias(base, y, G)＝每組 10 維級別偏移（類別等權 NLL＋L2 0.01）。
MT 把四者包成一個命名空間。由 tsf_20261119/tsf.py（分支一）與 cvmerge_20261108/deploy.py（分支二）載入，不讀任何資料檔。"""
import sys, types
from pathlib import Path
import numpy as np, torch
import torch.nn.functional as TF
from scipy.optimize import minimize
sys.path.insert(0, str(Path.cwd()))
from src.t2_strength import r2_07_ensemble as E
torch.set_num_threads(2)
SCORE = np.array([[1.0 if k == t else (E.C.NEIGHBOR_WEIGHT if abs(k - t) == 1 else 0.0) for k in range(10)] for t in range(10)])


def official(lp, yy):
    kk = np.array([E.C.decode(np.exp(r), "expected_score") for r in lp])
    return SCORE[yy, kk]


def fit_core(parts, yy):
    xs = torch.from_numpy(np.stack(parts, 0)); t = torch.from_numpy(yy.astype(np.int64))
    cnt = np.bincount(yy, minlength=10).astype(float); cw = torch.from_numpy((len(yy) / (10 * np.clip(cnt, 1, None)))[yy])

    def f(p):
        pt = torch.from_numpy(p).requires_grad_(True); zz = (pt[:, None, None] * xs).sum(0)
        v = (TF.cross_entropy(zz, t, reduction="none") * cw).sum() / cw.sum(); v.backward(); return float(v), pt.grad.numpy().astype(np.float64)
    return minimize(f, np.ones(len(parts)), jac=True, method="L-BFGS-B", bounds=[(0, None)] * len(parts)).x


def fit_bias(base, yy, groups, lam=0.01):
    b0 = torch.from_numpy(base); t = torch.from_numpy(yy.astype(np.int64)); g = torch.from_numpy(groups)
    cnt = np.bincount(yy, minlength=10).astype(float); cw = torch.from_numpy((len(yy) / (10 * np.clip(cnt, 1, None)))[yy])

    def f(p):
        pt = torch.from_numpy(p).requires_grad_(True); B = pt.view(groups.shape[1], 10)
        v = (TF.cross_entropy(b0 + g @ B, t, reduction="none") * cw).sum() / cw.sum() + lam * (pt ** 2).sum(); v.backward()
        return float(v), pt.grad.numpy().astype(np.float64)
    return minimize(f, np.zeros(groups.shape[1] * 10), jac=True, method="L-BFGS-B").x.reshape(groups.shape[1], 10)


MT = types.SimpleNamespace(SCORE=SCORE, official=official, fit_core=fit_core, fit_bias=fit_bias)
