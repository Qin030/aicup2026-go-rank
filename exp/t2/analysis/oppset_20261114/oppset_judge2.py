"""Set Transformer 推論的共用函式 tensors：把每題的棋局補齊成 20 盤的 token、對手嵌入、遮罩與 N one-hot（缺值局不放入，全缺時用全部局）。
由 comp_20261119/predict_all301.py、mzse_20261120/predict_p16x.py 載入（載入時設 torch.set_num_threads(4)）。"""
import importlib.util, json, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path.cwd())); sys.path.insert(0, "exp/t2/analysis/oppset_20261114")
import oppset_lib as L
from src.t2_strength import r2_07_ensemble as E
D = Path("exp/t2/analysis/oppset_20261114"); NUM = [5, 10, 15, 20]; torch.set_num_threads(4)


def load(n, p):
    s = importlib.util.spec_from_file_location(n, p); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


def tensors(X, Ee, ok, groups):
    Q = len(groups); x = np.zeros((Q, 20, X.shape[1]), np.float32); e = np.zeros((Q, 20, Ee.shape[1]), np.float16); m = np.zeros((Q, 20), np.float32); nh = np.zeros((Q, 4), np.float32)
    for i, g in enumerate(groups):
        g = list(g); u = [k for k in g if ok[k]] or g
        x[i, :len(u)] = X[u]; e[i, :len(u)] = Ee[u]; m[i, :len(u)] = 1; nh[i, NUM.index(len(g))] = 1
    return x, e, m, nh
