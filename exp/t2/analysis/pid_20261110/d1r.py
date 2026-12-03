"""R2-11/step-87（事前登錄 ACT-5651bc072cbd4abc）：D1r 學習式對手辨識。
在 Train 局上學「對手方比對 → 目標等級」：每局對手方嵌入對 Train 玩家×執色原型取前 50 名（排除目標本人的原型），
特徵＝softmax(β20) 等級分布 10、top-1 cos、top-1 等級 one-hot 10、top-1 − top-2 cos、HD{0,1,≥2}×目標執色 6、log 手數 → 多類 LR（類別等權、L2，λ 以 Train 玩家分組 5 折選）。
題目項目＝各局 log P(目標等級) 的平均再 log-softmax。輸出 item_D1r_<tag>.npz（l 6,000×10、l_test 800×10 與 LR 參數）。
用法：python exp/t2/analysis/pid_20261110/d1r.py --tag C [--n-train 300000]"""
import argparse, importlib.util, json
from pathlib import Path
import numpy as np, torch
from scipy.special import logsumexp
OUT = Path("exp/t2/analysis/pid_20261110")
TOP, BETA = 50, 20.0
torch.set_num_threads(4)


def load(n, p):
    s = importlib.util.spec_from_file_location(n, p); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


J = load("pidj", OUT / "judge.py")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--tag", required=True); ap.add_argument("--n-train", type=int, default=300000)
    ap.add_argument("--bank", default="train", help="原型庫的 partition（逗號分隔），例如 train,pilot；LR 一律只在 Train 局上擬合")
    ap.add_argument("--fix", action="store_true", help="step-293：E 嵌入的讓子 ≥2 局換成還原重算版（hdfix emb_fix.npz；只限 --tag E）；輸出加 _hdr、存檔後即結束（不算描述性判定）")
    ap.add_argument("--control", default="none", choices=["none", "nomatch", "shuffle"], help="對照：nomatch＝只留 HD×執色與手數；shuffle＝原型的等級隨機打亂")
    a = ap.parse_args()
    M = np.load(OUT / "meta.npz", allow_pickle=True)
    parts = list(M["parts"]); part, player, rank, color = M["part"], M["player"], M["rank"].astype(int), M["color"].astype(int)
    hd, nmv = M["hd"].astype(int), M["n_moves"].astype(float)
    sources = list(M["sources"]); gidx = {(sources[s], int(r)): i for i, (s, r) in enumerate(zip(M["src"], M["row"]))}
    Et = np.load(OUT / f"emb_{a.tag}_tgt.npy").astype(np.float32); Eo = np.load(OUT / f"emb_{a.tag}_opp.npy").astype(np.float32)
    To = np.load(OUT / f"temb_{a.tag}_opp.npy").astype(np.float32)
    if a.fix:
        assert a.tag == "E"; zf = np.load("exp/t2/analysis/hdfix_20261117/emb_fix.npz"); Et[zf["idx"]] = zf["tgt"].astype(np.float32); Eo[zf["idx"]] = zf["opp"].astype(np.float32)
        print("[step-293] E 嵌入還原", len(zf["idx"]), "局", flush=True)
    trm = part == parts.index("train"); bkm = np.isin(part, [parts.index(x) for x in a.bank.split(",")])
    P, PL, PC = [], [], []
    for c in (0, 1):
        ix = np.flatnonzero(bkm & (color == c)); ps = player[ix]; o = np.argsort(ps, kind="stable"); ix, ps = ix[o], ps[o]
        for g in np.split(ix, np.flatnonzero(np.diff(ps)) + 1):
            P.append(Et[g].mean(0)); PL.append(player[g[0]]); PC.append(c)
    P, PL, PC = J.norm(np.stack(P)), np.array(PL), np.array(PC)
    plev = np.zeros(PL.max() + 1, int); plev[player[bkm]] = rank[bkm]; PLEV = plev[PL]
    if a.control == "shuffle":                       # 同一玩家兩色同一個打亂後的等級
        up = np.unique(PL); perm = dict(zip(up, np.random.default_rng(99).permutation(plev[up]))); PLEV = np.array([perm[p] for p in PL])

    def feats(E_opp, tcol, thd, tn, tplayer=None):
        """E_opp：(G,256) 對手方嵌入；tcol 目標執色；對手色＝1−tcol。tplayer：要排除的目標玩家（Train 局）或 None。"""
        F = np.zeros((len(E_opp), 29), np.float32)
        for c in (0, 1):
            m = np.flatnonzero(1 - tcol == c); bank = P[PC == c]; bl = PL[PC == c]; blev = PLEV[PC == c]
            for s in range(0, len(m), 20000):
                b = m[s:s + 20000]; S = E_opp[b] @ bank.T
                if tplayer is not None:
                    S[bl[None, :] == tplayer[b][:, None]] = -2
                v, ix = J.topk(S, TOP); lv = blev[ix]
                F[b, :10] = J.dist_from(v, lv, BETA)
                F[b, 10] = v[:, 0]; F[b, 11 + lv[:, 0]] = 1; F[b, 21] = v[:, 0] - v[:, 1]
        hb = np.clip(thd, 0, 2); F[np.arange(len(F)), 22 + hb * 2 + tcol] = 1
        F[:, 28] = np.log(np.clip(tn, 1, None)) / 6
        if a.control == "nomatch":
            F[:, :22] = 0
        return F
    # ---- Train 樣本 ----
    rng = np.random.default_rng(20261111); tr = np.flatnonzero(trm); samp = np.sort(rng.choice(tr, min(a.n_train, len(tr)), replace=False))
    Ftr = feats(Eo[samp], color[samp], hd[samp], nmv[samp], player[samp]); ytr = rank[samp]; gtr = player[samp]
    print("Train 樣本特徵", Ftr.shape, flush=True)
    mu, sd = Ftr.mean(0), Ftr.std(0) + 1e-6
    sfx = ("" if a.control == "none" else "_" + a.control) + ("" if a.bank == "train" else "_" + a.bank.replace(",", "+")) + ("_hdr" if a.fix else "")

    def fit(X, y, lam):
        X = torch.from_numpy((X - mu) / sd).double(); t = torch.from_numpy(y); cnt = np.bincount(y, minlength=10).astype(float)
        w = torch.from_numpy((len(y) / (10 * cnt))[y])
        Wt = torch.zeros(X.shape[1], 10, dtype=torch.float64, requires_grad=True); bt = torch.zeros(10, dtype=torch.float64, requires_grad=True)
        opt = torch.optim.LBFGS([Wt, bt], max_iter=300, line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad(); l = (torch.nn.functional.cross_entropy(X @ Wt + bt, t, reduction="none") * w).sum() / w.sum() + lam * (Wt ** 2).sum(); l.backward(); return l
        opt.step(closure)
        return Wt.detach().numpy(), bt.detach().numpy()

    def logp(X, Wb):
        z = ((X - mu) / sd) @ Wb[0] + Wb[1]; return z - logsumexp(z, axis=1, keepdims=True)
    # λ：Train 玩家分組 5 折（類別等權 NLL）
    up = np.unique(gtr); fold = np.zeros(len(gtr), int); pf = dict(zip(up, rng.permutation(len(up)) % 5)); fold = np.array([pf[g] for g in gtr])
    cv = {}
    for lam in (1e-4, 1e-3, 1e-2, 1e-1):
        nll = []
        for f in range(5):
            Wb = fit(Ftr[fold != f], ytr[fold != f], lam); lp = logp(Ftr[fold == f], Wb); yy = ytr[fold == f]
            cnt = np.bincount(yy, minlength=10).astype(float); w = (len(yy) / (10 * cnt))[yy]
            nll.append(float(-(w * lp[np.arange(len(yy)), yy]).sum() / w.sum()))
        cv[lam] = float(np.mean(nll)); print("λ", lam, "NLL", round(cv[lam], 4), flush=True)
    lam = min(cv, key=cv.get); Wb = fit(Ftr, ytr, lam)
    ptr = logp(Ftr, Wb); acc = float(np.mean(ptr.argmax(1) == ytr))
    print("選 λ", lam, "Train 樣本單局 argmax 準確率", round(acc, 4), flush=True)
    # ---- 評估集與測試題 ----
    Q = J.cv_questions()
    cvg = [[gidx[k] for k in gs] for gs, _ in Q]
    def item(games_list, E_opp_all, tcol_list, hd_all, n_all):
        flat = np.concatenate(games_list); tc = np.concatenate([[c] * len(g) for g, c in zip(games_list, tcol_list)])
        lp = logp(feats(E_opp_all[flat], tc, hd_all[flat], n_all[flat]), Wb)
        out, s = np.zeros((len(games_list), 10)), 0
        for i, g in enumerate(games_list):
            z = lp[s:s + len(g)].mean(0); out[i] = z - logsumexp(z); s += len(g)
        return out
    l_cv = item(cvg, Eo, [c for _, c in Q], hd, nmv)
    tq, tcol = M["t_q"], M["t_color"].astype(int)
    tg = [np.flatnonzero(tq == i) for i in range(tq.max() + 1)]
    l_te = item(tg, To, [int(tcol[g[0]]) for g in tg], M["t_hd"].astype(int), M["t_n"].astype(float))
    np.savez_compressed(OUT / f"item_D1r{sfx}_{a.tag}.npz", l=l_cv, l_test=l_te, W=Wb[0], b=Wb[1], mu=mu, sd=sd, lam=lam)
    print("完成", OUT / f"item_D1r{sfx}_{a.tag}.npz", "λ", lam, flush=True)


if __name__ == "__main__":
    main()
