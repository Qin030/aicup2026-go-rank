"""R2-11/step-146（事前登錄見 activity）：OPPSET 的逐局 token 匯出。沿用 a_joint.py 的 50 維逐局證據（evidence()["concat"]）與對手方 E 嵌入。
輸出 exp/t2/analysis/oppset_20261114/train_tokens.npz（只含 Train：token、等級、玩家、執色、對手 E 嵌入 fp16；可上 H200）與 eval_tokens.npz（Calibration／Validation／測試 token、E、題目分組；只留筆電）。
用法：python exp/t2/analysis/oppset_20261114/export_tokens.py"""
import importlib.util, json, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
from scipy.special import logsumexp
sys.path.insert(0, str(Path.cwd()))
SRC, OUT = Path("exp/t2/analysis/pid_20261110"), Path("exp/t2/analysis/oppset_20261114")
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


def cv_lambda(X, y, groups, mu, sd, rng):
    up = np.unique(groups); pf = dict(zip(up, rng.permutation(len(up)) % 5)); fold = np.array([pf[g] for g in groups]); cv = {}
    for lam in (1e-4, 1e-3, 1e-2, 1e-1):
        nll = []
        for f in range(5):
            Wb = fit_lr(X[fold != f], y[fold != f], lam, mu, sd); lp = lr_logp(X[fold == f], Wb, mu, sd); yy = y[fold == f]; w = class_w(yy)
            nll.append(float(-(w * lp[np.arange(len(yy)), yy]).sum() / w.sum()))
        cv[lam] = float(np.mean(nll))
    return min(cv, key=cv.get), cv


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


def main():
    rng = np.random.default_rng(20261112)
    M = np.load(SRC / "meta.npz", allow_pickle=True)
    parts = list(M["parts"]); part, player, rank, color = M["part"], M["player"], M["rank"].astype(int), M["color"].astype(int)
    hd, nmv = M["hd"].astype(int), M["n_moves"].astype(float)
    sources = list(M["sources"]); gidx = {(sources[s], int(r)): i for i, (s, r) in enumerate(zip(M["src"], M["row"]))}
    Et = np.load(SRC / "emb_E_tgt.npy", mmap_mode="r"); Eo = np.load(SRC / "emb_E_opp.npy", mmap_mode="r")
    FIX = load("hdfix", "exp/t2/analysis/hdfix_20261117/patch.py") if "--fix" in sys.argv else None   # step-254：讓子 ≥2 局修正（預設關）
    if FIX:
        Et, Eo = FIX.patch_emb(Et, Eo)
    To = np.load(SRC / "temb_E_opp.npy").astype(np.float32)
    trm = part == parts.index("train")
    P, PL, PC = [], [], []
    for c in (0, 1):
        ix = np.flatnonzero(trm & (color == c)); ps = player[ix]; o = np.argsort(ps, kind="stable"); ix, ps = ix[o], ps[o]
        for g in np.split(ix, np.flatnonzero(np.diff(ps)) + 1):
            P.append(np.asarray(Et[g], np.float32).mean(0)); PL.append(player[g[0]]); PC.append(c)
    P, PL, PC = J.norm(np.stack(P)), np.array(PL), np.array(PC)
    plev = np.zeros(PL.max() + 1, int); plev[player[trm]] = rank[trm]; PLEV = plev[PL]

    def ret(E_opp, tcol, tplayer=None):
        """(29 維 D1r 特徵的前 22 維：等級分布 10、top-1 cos、top-1 等級 one-hot 10、top1−top2)。"""
        Fr = np.zeros((len(E_opp), 22), np.float32)
        for c in (0, 1):
            m = np.flatnonzero(1 - tcol == c); bank = P[PC == c]; bl = PL[PC == c]; blev = PLEV[PC == c]
            for s in range(0, len(m), 20000):
                b = m[s:s + 20000]; S = np.asarray(E_opp[b], np.float32) @ bank.T
                if tplayer is not None:
                    S[bl[None, :] == tplayer[b][:, None]] = -2
                v, ix = J.topk(S, TOP); lv = blev[ix]
                Fr[b, :10] = J.dist_from(v, lv, BETA); Fr[b, 10] = v[:, 0]; Fr[b, 11 + lv[:, 0]] = 1; Fr[b, 21] = v[:, 0] - v[:, 1]
        return Fr

    # ---- Train 局（b3 HumanSL 雙方表）----
    tf, _ = T.load_config(Path(sys.argv[sys.argv.index("--config") + 1]) if "--config" in sys.argv else Path("configs/experiments/R2-11-trainfit-b3.yaml"))
    tr = T._train_tables(tf); cols = [f"lp_{p}" for p in tf["profiles"]]
    if FIX:
        tr = FIX.patch_tr(tr)
    gi = np.array([gidx[(s, int(r))] for s, r in zip(tr["source"], tr["row"])])
    assert trm[gi].all() and (rank[gi] == np.array([T.RANK_TO_ID[r] for r in tr["rank_o"]])).all()
    own = tr[[f"{c}_o" for c in cols]].to_numpy(float); opp = tr[[f"{c}_p" for c in cols]].to_numpy(float)
    n_own, n_opp = tr["n_o"].to_numpy(float), tr["n_p"].to_numpy(float); y = rank[gi]; grp = player[gi]
    print("Train HumanSL 局", len(gi), flush=True)

    def hfeat(lp, n):
        return np.concatenate([lp, np.log(np.maximum(n, 1))[:, None]], 1)
    Xh = hfeat(own, n_own); mu_h, sd_h = Xh.mean(0), Xh.std(0) + 1e-6
    lam_h, cv_h = cv_lambda(Xh, y, grp, mu_h, sd_h, rng); Wh = fit_lr(Xh, y, lam_h, mu_h, sd_h)
    print("HumanSL 單局 LR λ", lam_h, {k: round(v, 4) for k, v in cv_h.items()}, flush=True)
    ev = lambda lp: (np.exp(lp) * np.arange(10)).sum(1)

    def evidence(own_, n_own_, opp_, n_opp_, E_opp, tcol, thd, tn, tplayer=None):
        lph_opp = lr_logp(hfeat(opp_, n_opp_), Wh, mu_h, sd_h); lph_own = lr_logp(hfeat(own_, n_own_), Wh, mu_h, sd_h)
        Fr = ret(E_opp, tcol, tplayer)
        Fx = np.zeros((len(Fr), 7), np.float32); Fx[np.arange(len(Fr)), np.clip(thd, 0, 2) * 2 + tcol] = 1; Fx[:, 6] = np.log(np.clip(tn, 1, None)) / 6
        d_raw = ev(lph_own) - ev(lph_opp)
        return {"lph": lph_opp, "lpr": np.log(np.clip(Fr[:, :10], 1e-6, None)), "top1": Fr[:, 10].astype(np.float64), "d_raw": d_raw,
                "concat": np.concatenate([Fr, Fx, own_, opp_, np.log(np.maximum(n_own_, 1))[:, None], np.log(np.maximum(n_opp_, 1))[:, None], d_raw[:, None]], 1)}
    ev_tr = evidence(own, n_own, opp, n_opp, Eo[gi], color[gi], hd[gi], nmv[gi], tplayer=player[gi])
    d_mu, d_sd = ev_tr["d_raw"].mean(), ev_tr["d_raw"].std() + 1e-6; t_mu, t_sd = ev_tr["top1"].mean(), ev_tr["top1"].std() + 1e-6
    norm_d = lambda e: (e["d_raw"] - d_mu) / d_sd; norm_t = lambda e: (e["top1"] - t_mu) / t_sd
    # ---- 評估集（Calibration 2,000＋Validation 4,000）與測試題 ----
    tbf = sys.argv[sys.argv.index("--tables") + 1] if "--tables" in sys.argv else "exp/t2/analysis/b3_20261108/tables.npz"   # step-293：還原評估表（預設關）
    tb = dict(np.load(tbf, allow_pickle=True)); print("評估表", tbf, flush=True)
    games_tab = pd.read_parquet("exp/t2/runs/RUN-R2-04-decode-tta-20x256-s1/scores/calibration_partition_games.parquet")
    Q = J.cv_questions(); cal_pos = {(s, int(r)): i for i, (s, r) in enumerate(zip(games_tab["source"], games_tab["row"]))}
    q_c, q_v = Q[:2000], Q[2000:]
    assert all([cal_pos[k] for k in gs] == list(g) for (gs, _), g in zip(q_c, tb["g_c"]))
    vkeys = [k for gs, _ in q_v for k in gs]; assert len(vkeys) == len(tb["own_v"])
    def ev_set(sfx, gids, tcol, E_opp, thd, tn):
        ok = (tb[f"nown_{sfx}"] > 0) & (tb[f"nopp_{sfx}"] > 0) & ~np.isnan(tb[f"own_{sfx}"]).any(1) & ~np.isnan(tb[f"opp_{sfx}"]).any(1)
        e = evidence(np.nan_to_num(tb[f"own_{sfx}"]), tb[f"nown_{sfx}"].astype(float), np.nan_to_num(tb[f"opp_{sfx}"]), tb[f"nopp_{sfx}"].astype(float),
                     E_opp, tcol, thd, tn)
        return e, ok
    ci = np.array([gidx[(s, int(r))] for s, r in zip(games_tab["source"], games_tab["row"])])
    e_c, ok_c = ev_set("c", ci, color[ci], Eo[ci], hd[ci], nmv[ci])
    vi = np.array([gidx[k] for k in vkeys]); assert (color[vi] == tb["white_v"].astype(int)).all()
    e_v, ok_v = ev_set("v", vi, color[vi], Eo[vi], hd[vi], nmv[vi])
    tq = M["t_q"]; tcol = M["t_color"].astype(int)
    assert (tcol == tb["white_t"].astype(int)).all() and (np.clip(M["t_hd"].astype(int), 0, 2) == np.clip(tb["hd_t"].astype(int), 0, 2)).all()
    e_t, ok_t = ev_set("t", np.arange(len(tq)), tcol, To, M["t_hd"].astype(int), M["t_n"].astype(float))

    tok = lambda e: e["concat"].astype(np.float32)
    SUF = sys.argv[sys.argv.index("--suffix") + 1] if "--suffix" in sys.argv else ""
    np.savez_compressed(OUT / f"train_tokens{SUF}.npz", X=tok(ev_tr), y=y.astype(np.int8), player=grp.astype(np.int64), color=color[gi].astype(np.int8), E=np.asarray(Eo[gi], np.float16))
    if "--train-only" in sys.argv:                                          # step-256 前關：評估端 HD1／HD≥2 尚未修補，不寫評估 token 以免誤用
        print("匯出 Train", tok(ev_tr).shape, "（--train-only：不寫評估 token）", flush=True); return
    np.savez_compressed(OUT / f"eval_tokens{SUF}.npz", Xc=tok(e_c), okc=ok_c, Ec=np.asarray(Eo[ci], np.float16), Xv=tok(e_v), okv=ok_v, Ev=np.asarray(Eo[vi], np.float16),
                        Xt=tok(e_t), okt=ok_t, Et=To.astype(np.float16), gc=np.array([list(g) for g in tb["g_c"]], dtype=object), gv=np.array([list(g) for g in tb["g_v"]], dtype=object),
                        gt=np.array([list(g) for g in tb["g_t"]], dtype=object))
    print("匯出 Train", tok(ev_tr).shape, "c／v／t", tok(e_c).shape, tok(e_v).shape, tok(e_t).shape, flush=True)

if __name__ == "__main__":
    main()
