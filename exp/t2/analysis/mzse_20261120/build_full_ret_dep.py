"""組裝全量棋局的部署版對手檢索特徵。
全部 818,685 局（games_full）的對手檢索 34 欄改用「部署版」＝build_full_ret.dep_feats（R：E 對手嵌入對全部 Train 玩家×執色原型；OO：Ens3 對 Train＋Pilot 局對手方；排除查詢本人），
與 X（SETSEOOEPALL）訓練 token、評估 token 同一定義。核對：b3 167,475 局的 34 欄對 oo_20261116/train_tokens_se_ooep_ALL 第 0～21、53～64 欄（每欄平均差、期望等級相關、top-1 等級互換率），
門檻同 build_full_ret 的評估核對（每欄平均差 <1e-3、期望等級相關 >0.9999、top-1 互換 <0.5%；fp16 平手互換容許）。輸出 /mnt/aicup/mzse/full/ret_full_dep.npz（R＝818,685×34）。
用法（H200 repo 根目錄、GPU）：python exp/t2/analysis/mzse_20261120/build_full_ret_dep.py"""
import importlib.util, json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path.cwd()))
s = importlib.util.spec_from_file_location("bfr", "exp/t2/analysis/mzse_20261120/build_full_ret.py"); B = importlib.util.module_from_spec(s); s.loader.exec_module(B)
OUT = B.FULL / "ret_full_dep.npz"; assert not OUT.exists(), "已存在"
g = pd.read_parquet(B.FULL / "games_full.parquet", columns=["source", "row"]); mi = np.array([B.gidx[(s_, int(r_))] for s_, r_ in zip(g["source"], g["row"])])
Eo = np.load(B.SRC / "emb_E_opp.npy", mmap_mode="r"); E3 = np.load(B.SRC / "emb_Ens3_opp.npy", mmap_mode="r")
R = np.zeros((len(mi), 34), np.float32)
for s0 in range(0, len(mi), 200000):                                                    # 分段（記憶體）；原型與庫每段重建（決定性）
    q = mi[s0:s0 + 200000]; R[s0:s0 + len(q)] = B.dep_feats(q, B.color[q], B.player[q], np.asarray(Eo[q]), np.asarray(E3[q])); print("段", s0, flush=True)
assert np.isfinite(R).all()
tok = np.load(B.A / "oo_20261116/train_tokens_se_ooep_ALL.npz"); tgi = np.load(B.A / "oo_20261116/tok_gi.npy"); tpos = {int(m_): i for i, m_ in enumerate(tgi)}
b3 = np.array([tpos.get(int(m_), -1) for m_ in mi]); bi = np.flatnonzero(b3 >= 0); TX = tok["X"][b3[bi]]; old = np.concatenate([TX[:, 0:22], TX[:, 53:65]], 1).astype(np.float64); new = R[bi].astype(np.float64)
ev = lambda F: F[:, :10] @ np.arange(10); d = np.abs(new - old)
diag = {"rows": int(len(mi)), "b3_rows": int(len(bi)), "col_meanabs_max": float(d.mean(0).max()), "maxabs": float(d.max()),
        "ev_corr_R": float(np.corrcoef(ev(new[:, :22]), ev(old[:, :22]))[0, 1]), "ev_corr_OO": float(np.corrcoef(ev(new[:, 22:]), ev(old[:, 22:]))[0, 1]),
        "top1_flip_R": float((new[:, 11:21].argmax(1) != old[:, 11:21].argmax(1)).mean())}
print(json.dumps(diag), flush=True)
assert diag["col_meanabs_max"] < 1e-3 and min(diag["ev_corr_R"], diag["ev_corr_OO"]) > 0.9999 and diag["top1_flip_R"] < 0.005, f"部署版未重現現行 X 訓練 token 的 R／OO：{diag}"
np.savez(OUT, R=R, diag=json.dumps(diag)); print("完成", OUT, flush=True)
