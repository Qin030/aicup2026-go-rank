"""P16EPALL 擴大重訓（APR-20261120-02）：X（SETSEOOEPALL）的 92 欄 token，涵蓋 mzse/full/games_full.parquet 的 818,685 局（HD≤1）。欄序同 train_tokens_se_ooep_ALL：
0～21 對手檢索 R（ret_full，折內隔離）｜22～28 讓子×執色 one-hot 6＋log(手數)/6（同 export_tokens.evidence 的 Fx）｜29～48 HumanSL 自己 9、對手 9、log n_own、log n_opp（hsl_full）
｜49 d_raw（hlr.npz＝重現的單局 HumanSL LR）｜50～52 SE（b3 局沿用；其餘 0,0,缺值旗標 1，同 Pilot 作法）｜53～64 OO（ret_full）｜65～87 T（traj_full）
｜88～91 勝負 R 4 欄（b3 局沿用；其餘 kwr_full 以 b3 平均／SD 標準化＋缺值旗標，同 kwr_20261117/tokens.py）；E＝emb_E_opp（同部署 token）。
核對：b3 局除 0～21、53～64（改隔離版）外各欄＝train_tokens_se_ooep_ALL（最大差 <1e-3）。
用法（H200 repo 根目錄）：python exp/t2/analysis/mzse_20261120/build_full_xtok.py [--test-b3]（--test-b3：只組 b3 局、HumanSL／T 用既有值，只做核對不寫檔）"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.special import logsumexp
A = Path("exp/t2/analysis"); SRC = A / "pid_20261110"; FULL = Path("/mnt/aicup/mzse/full"); TEST = "--test-b3" in sys.argv
M = np.load(SRC / "meta.npz", allow_pickle=True); sources = list(M["sources"]); gidx = {(sources[s], int(r)): i for i, (s, r) in enumerate(zip(M["src"], M["row"]))}


def main():
    g = pd.read_parquet(FULL / "games_full.parquet", columns=["source", "row", "level", "hd"]); mi = np.array([gidx[(s_, int(r_))] for s_, r_ in zip(g["source"], g["row"])])
    tok = np.load(A / "oo_20261116/train_tokens_se_ooep_ALL.npz"); tgi = np.load(A / "oo_20261116/tok_gi.npy"); tpos = {int(m_): i for i, m_ in enumerate(tgi)}
    b3 = np.array([tpos.get(int(m_), -1) for m_ in mi]); isb = b3 >= 0
    if TEST:
        keep = np.flatnonzero(isb); g, mi, b3, isb = g.iloc[keep].reset_index(drop=True), mi[keep], b3[keep], isb[keep]
    n = len(g); y = g["level"].to_numpy().astype(np.int64); assert (M["rank"][mi].astype(int) == y).all()
    color = M["color"][mi].astype(int); hd = g["hd"].to_numpy().astype(int); X = np.zeros((n, 92), np.float32)
    ret = np.load(FULL / "ret_full.npz")["R"]; ret = ret[keep] if TEST else ret; X[:, 0:22] = ret[:, :22]; X[:, 53:65] = ret[:, 22:]
    X[np.arange(n), 22 + np.clip(hd, 0, 2) * 2 + color] = 1; X[:, 28] = np.log(np.clip(M["n_moves"][mi].astype(float), 1, None)) / 6
    if TEST:
        S = tok["X"][b3][:, 29:49].astype(np.float64); T23 = tok["X"][b3][:, 65:88]
    else:
        S = np.load(FULL / "hsl_full.npz")["S"].astype(np.float64); T23 = np.load(FULL / "traj_full.npz")["F"]
    X[:, 29:49] = S
    h = np.load(A / "mzse_20261120/hlr.npz"); lrp = lambda Z: (lambda z_: z_ - logsumexp(z_, axis=1, keepdims=True))(((Z - h["mu"]) / h["sd"]) @ h["W"] + h["b"])
    ev = lambda lp: (np.exp(lp) * np.arange(10)).sum(1); X[:, 49] = ev(lrp(np.c_[S[:, :9], S[:, 18]])) - ev(lrp(np.c_[S[:, 9:18], S[:, 19]]))
    X[:, 50:53] = np.where(isb[:, None], tok["X"][np.where(isb, b3, 0)][:, 50:53], np.array([0, 0, 1], np.float32)[None])
    X[:, 65:88] = T23; Tdiff = float(np.abs(X[isb][:, 65:88] - tok["X"][b3[isb]][:, 65:88]).max()) if isb.any() else 0.0
    X[isb, 65:88] = tok["X"][b3[isb]][:, 65:88]                                       # 差異另報）
    old = pd.read_parquet(A / "kwr_20261117/kwr_train.parquet"); V0 = old[["r_win", "r_lead", "r_last"]].to_numpy(np.float64); ok0 = ~np.isnan(V0).any(1); mu, sd = V0[ok0].mean(0), V0[ok0].std(0) + 1e-9
    kf = pd.read_parquet(FULL / "kwr_full.parquet"); V = kf[["r_win", "r_lead", "r_last"]].to_numpy(np.float64); V = V[keep] if TEST else V; miss = np.isnan(V).any(1)
    Rn = np.c_[np.where(miss[:, None], 0.0, (V - mu) / sd), miss.astype(float)]; X[:, 88:92] = np.where(isb[:, None], tok["X"][np.where(isb, b3, 0)][:, 88:92], Rn)
    cols = list(range(22, 53)) + list(range(65, 92)); bi = np.flatnonzero(isb); d = np.abs(X[bi][:, cols] - tok["X"][b3[bi]][:, cols]); dmax = float(d.max())
    worst = [int(cols[j]) for j in np.argsort(-d.max(0))[:5]]; info = {"rows": n, "b3_rows": int(isb.sum()), "b3_maxdiff_nonret": dmax, "worst_cols": worst, "hd_counts": np.bincount(hd).tolist(), "b3_T_maxdiff_traj_full_vs_old_token": Tdiff}
    print(json.dumps(info), flush=True); assert dmax < 1e-3, f"b3 局未重現 P16EPALL token：{info}"
    if TEST:
        print("test-b3 通過（未寫檔）", flush=True); return
    E = np.load(SRC / "emb_E_opp.npy", mmap_mode="r"); Eg = np.asarray(E[mi]).astype(np.float16)
    np.savez(FULL / "train_tokens_full.tmp.npz", X=X, y=y, player=M["player"][mi], color=color, E=Eg); (FULL / "train_tokens_full.tmp.npz").rename(FULL / "train_tokens_full.npz")
    print("完成", X.shape, flush=True)


if __name__ == "__main__":
    main()
