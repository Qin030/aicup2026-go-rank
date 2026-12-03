"""P16EPALL 擴大重訓（APR-20261120-02）前置：重現 export_tokens.py 的單局 HumanSL LR（d_raw 用；b3 Train 自己方 9 profile＋log 手數、rng 20261112 的玩家 5 折選 λ），
輸出 mzse_20261120/hlr.npz（Wh、mu_h、sd_h、lam），並核對 b3 的 d_raw＝train_tokens_se_ooep_ALL 第 49 欄。用法（筆電 repo 根目錄）：python exp/t2/analysis/mzse_20261120/fit_hlr.py"""
import importlib.util, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path.cwd()))
s = importlib.util.spec_from_file_location("et", "exp/t2/analysis/oppset_20261114/export_tokens.py"); X = importlib.util.module_from_spec(s); s.loader.exec_module(X)
from src.t2_strength import r2_11_trainfit as T
rng = np.random.default_rng(20261112)
tf, _ = T.load_config(Path("configs/experiments/R2-11-trainfit-b3.yaml")); tr = T._train_tables(tf); cols = [f"lp_{p}" for p in tf["profiles"]]
own = tr[[f"{c}_o" for c in cols]].to_numpy(float); opp = tr[[f"{c}_p" for c in cols]].to_numpy(float); n_own, n_opp = tr["n_o"].to_numpy(float), tr["n_p"].to_numpy(float)
y = np.array([T.RANK_TO_ID[r] for r in tr["rank_o"]]); grp = tr["player_id_o"].astype(str).to_numpy()
M = np.load("exp/t2/analysis/pid_20261110/meta.npz", allow_pickle=True); sources = list(M["sources"]); gidx = {(sources[s_], int(r)): i for i, (s_, r) in enumerate(zip(M["src"], M["row"]))}
gi = np.array([gidx[(s_, int(r))] for s_, r in zip(tr["source"], tr["row"])]); grp = M["player"][gi]
hfeat = lambda lp, n: np.concatenate([lp, np.log(np.maximum(n, 1))[:, None]], 1)
Xh = hfeat(own, n_own); mu_h, sd_h = Xh.mean(0), Xh.std(0) + 1e-6
lam, cv = X.cv_lambda(Xh, y, grp, mu_h, sd_h, rng); Wb = X.fit_lr(Xh, y, lam, mu_h, sd_h)
ev = lambda lp: (np.exp(lp) * np.arange(10)).sum(1)
d_raw = ev(X.lr_logp(Xh, Wb, mu_h, sd_h)) - ev(X.lr_logp(hfeat(opp, n_opp), Wb, mu_h, sd_h))
tok = np.load("exp/t2/analysis/oo_20261116/train_tokens_se_ooep_ALL.npz"); tgi = np.load("exp/t2/analysis/oo_20261116/tok_gi.npy"); pos = {g: i for i, g in enumerate(gi)}
ix = np.array([pos[g] for g in tgi]); diff = float(np.abs(d_raw[ix] - tok["X"][:, 49]).max()); hs = float(np.abs(np.concatenate([own, opp, np.log(np.maximum(n_own, 1))[:, None], np.log(np.maximum(n_opp, 1))[:, None]], 1)[ix] - tok["X"][:, 29:49]).max())
np.savez("exp/t2/analysis/mzse_20261120/hlr.npz", W=Wb[0], b=Wb[1], mu=mu_h, sd=sd_h, lam=lam)
print(json.dumps({"lam": lam, "cv": {k: round(v, 4) for k, v in cv.items()}, "b3_rows": len(ix), "d_raw_maxdiff": diff, "hsl_cols_maxdiff": hs}))
assert diff < 1e-4, "d_raw 未重現"
