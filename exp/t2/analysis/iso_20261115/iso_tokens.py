"""R2-11/step-197（事前登錄見 activity；完全隔離的 Train 驗證）：每個 Train 玩家折的隔離 token（筆電；輸出只含 Train）。
Train 玩家 5 折＝train_oof.py 的分法（(玩家,執色) 池 ≥5 局的玩家排序後 rng(20261115) 置換 %5；不在任何池的玩家折號 −1，一律視為訓練側）。
折 f 的 token：(1) 對手檢索 22 維（第 0～21 欄）改用『排除折 f 全部玩家』的原型庫（其餘仍排除本人）；(2) d_raw（第 49 欄）的單局 HumanSL LR 只用折 f 以外的玩家擬合（λ 沿用 export_tokens 的選擇）；其餘欄位不變。
先驗證未排除時逐位重現原 token 的檢索欄與 d_raw。輸出 iso_tokens.npz（X0～X4、fold）。用法：python exp/t2/analysis/iso_20261115/iso_tokens.py"""
import importlib.util, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path.cwd()))
from src.t2_strength import r2_11_trainfit as T
SRC = Path("exp/t2/analysis/pid_20261110"); OUT = Path("exp/t2/analysis/iso_20261115"); TOP, BETA = 50, 20.0


def load(n, p):
    s = importlib.util.spec_from_file_location(n, p); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


J = load("pidj", SRC / "judge.py"); X_ = load("expt", "exp/t2/analysis/oppset_20261114/export_tokens.py")


def main():
    M = np.load(SRC / "meta.npz", allow_pickle=True); parts = list(M["parts"]); part, player, rank, color = M["part"], M["player"], M["rank"].astype(int), M["color"].astype(int)
    sources = list(M["sources"]); gidx = {(sources[s], int(r)): i for i, (s, r) in enumerate(zip(M["src"], M["row"]))}
    Et = np.load(SRC / "emb_E_tgt.npy", mmap_mode="r"); Eo = np.load(SRC / "emb_E_opp.npy", mmap_mode="r"); trm = part == parts.index("train")
    FIX = load("hdfix", "exp/t2/analysis/hdfix_20261117/patch.py") if "--fix" in sys.argv else None   # step-254：讓子 ≥2 局修正（預設關）
    if FIX:
        Et, Eo = FIX.patch_emb(Et, Eo)
    P, PL, PC = [], [], []
    for c in (0, 1):
        ix = np.flatnonzero(trm & (color == c)); ps = player[ix]; o = np.argsort(ps, kind="stable"); ix, ps = ix[o], ps[o]
        for g in np.split(ix, np.flatnonzero(np.diff(ps)) + 1):
            P.append(np.asarray(Et[g], np.float32).mean(0)); PL.append(player[g[0]]); PC.append(c)
    P, PL, PC = J.norm(np.stack(P)), np.array(PL), np.array(PC); plev = np.zeros(PL.max() + 1, int); plev[player[trm]] = rank[trm]; PLEV = plev[PL]
    tf, _ = T.load_config(Path("configs/experiments/R2-11-trainfit-b3.yaml")); tr = T._train_tables(tf); cols = [f"lp_{p}" for p in tf["profiles"]]
    if FIX:
        tr = FIX.patch_tr(tr)
    gi = np.array([gidx[(s, int(r))] for s, r in zip(tr["source"], tr["row"])]); own = tr[[f"{c}_o" for c in cols]].to_numpy(float); opp = tr[[f"{c}_p" for c in cols]].to_numpy(float)
    n_own, n_opp = tr["n_o"].to_numpy(float), tr["n_p"].to_numpy(float); y = rank[gi]; grp = player[gi]; Eq = np.asarray(Eo[gi], np.float32); tcol = color[gi]
    SUF = ("_hdkmo" if "--km-only" in sys.argv else "_hdkm" if "--km-fix" in sys.argv else "_hdfix") if FIX else ""          # step-256：--km-fix 另輸出 _hdkm，不覆寫 _hdfix
    z = np.load(f"exp/t2/analysis/oppset_20261114/train_tokens{SUF}.npz"); X0 = z["X"]; assert (z["player"] == grp).all()
    pools = {}
    for i, (p, c) in enumerate(zip(z["player"], z["color"])):
        pools.setdefault((int(p), int(c)), []).append(i)
    keys = [k for k, v in pools.items() if len(v) >= 5]; up = np.array(sorted({p for p, _ in keys})); pf = dict(zip(up, np.random.default_rng(20261115).permutation(len(up)) % 5))
    fold = np.array([pf.get(int(p), -1) for p in grp])
    hfeat = lambda lp, n: np.concatenate([lp, np.log(np.maximum(n, 1))[:, None]], 1); ev = lambda lp: (np.exp(lp) * np.arange(10)).sum(1)
    Xh = hfeat(own, n_own); mu_h, sd_h = Xh.mean(0), Xh.std(0) + 1e-6
    lam_h, _ = X_.cv_lambda(Xh, y, grp, mu_h, sd_h, np.random.default_rng(20261112)); print("單局 LR λ", lam_h, flush=True)

    def ret(exclude):
        Fr = np.zeros((len(Eq), 22), np.float32)
        for c in (0, 1):
            keep = (PC == c) & ~np.isin(PL, list(exclude)); m = np.flatnonzero(1 - tcol == c); bank = P[keep]; bl = PL[keep]; blev = PLEV[keep]
            for s in range(0, len(m), 20000):
                b = m[s:s + 20000]; S = Eq[b] @ bank.T; S[bl[None, :] == grp[b][:, None]] = -2
                v, ix = J.topk(S, TOP); lv = blev[ix]
                Fr[b, :10] = J.dist_from(v, lv, BETA); Fr[b, 10] = v[:, 0]; Fr[b, 11 + lv[:, 0]] = 1; Fr[b, 21] = v[:, 0] - v[:, 1]
        return Fr

    def draw(train_rows):
        Wh = X_.fit_lr(Xh[train_rows], y[train_rows], lam_h, mu_h, sd_h)
        return ev(X_.lr_logp(hfeat(own, n_own), Wh, mu_h, sd_h)) - ev(X_.lr_logp(hfeat(opp, n_opp), Wh, mu_h, sd_h))
    d0 = float(np.abs(ret(set())[:, :22] - X0[:, :22]).max()); dd = float(np.abs(draw(np.ones(len(y), bool)) - X0[:, 49]).max())
    print("重現：檢索 22 欄最大差", d0, "d_raw 最大差", dd, flush=True); assert d0 < 1e-4 and dd < 1e-3
    out = {"fold": fold}
    for f in range(5):
        ex = set(up[[pf[p] == f for p in up]].tolist()); Xf = X0.copy(); Xf[:, :22] = ret(ex); Xf[:, 49] = draw(fold != f); out[f"X{f}"] = Xf.astype(np.float32)
        held = fold == f; print(f"折 {f}：排除 {len(ex)} 位玩家；留出局檢索期望等級與原 token 相關 {np.corrcoef((Xf[held, :10] @ np.arange(10)), (X0[held, :10] @ np.arange(10)))[0, 1]:.4f}", flush=True)
    np.savez_compressed((Path("exp/t2/analysis/hdfix_20261117") / f"iso_tokens{SUF}.npz") if FIX else (OUT / "iso_tokens.npz"), **out); print("完成", flush=True)


if __name__ == "__main__":
    main()
