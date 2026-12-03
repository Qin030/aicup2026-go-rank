"""P16X（ACT-ce0417f7ba514826、ACT-3a43a7ac1f374a8c）：D1r 與 A 兩個來源以擴大資料重擬（筆電；評估端只用評估 token，不需答案）。
D1r：每局 29 欄（token 第 0～28 欄＝對手檢索 22＋讓子×執色 6＋log 手數）→ 多類 LR（類別等權、L2，λ 以玩家分組 5 折、rng 20261111，同 pid_20261110/d1r.py）；題目＝各局 log 機率平均再 log-softmax。
A：同 oppjoint_20261112/a_joint.py 的 Joint（use_ret）：lph＝單局 HumanSL LR（hlr.npz）套到對手 9 profile＋log 手數、lpr＝log 檢索分布（第 0～9 欄）、top1（第 10 欄）、d＝d_raw（第 49 欄）標準化；題目同法（ok 遮罩、全無則用全部局）。
子指令：fit --train <npz：X(列×≥50)、y、player> [--d1r-only]（擴大資料重擬 → item_D1r_X.npz〔、item_A_X.npz〕；最終流程由 p16xl2.py fit 以 --d1r-only 執行）。
用法（repo 根目錄）：python exp/t2/analysis/mzse_20261120/p16x_sources.py fit --train <xtok50 檔> [--d1r-only]"""
import importlib.util, json, sys
from pathlib import Path
import numpy as np, torch
from scipy.special import logsumexp
sys.path.insert(0, str(Path.cwd()))
A_ = Path("exp/t2/analysis"); D = A_ / "mzse_20261120"
_s = importlib.util.spec_from_file_location("aj", A_ / "oppjoint_20261112/a_joint.py"); AJ = importlib.util.module_from_spec(_s); _s.loader.exec_module(AJ)
ZE = np.load(A_ / "oo_20261116/eval_tokens_se_ooep_ALL.npz", allow_pickle=True); H = np.load(D / "hlr.npz")
ev = lambda lp: (np.exp(lp) * np.arange(10)).sum(1)
lph_of = lambda Xo: AJ.lr_logp(np.c_[Xo[:, 38:47], Xo[:, 48]], (H["W"], H["b"]), H["mu"], H["sd"])   # 對手 9 profile＋log n_opp → 單局 HumanSL LR


def d1r_fit(F, y, grp):
    rng = np.random.default_rng(20261111); mu, sd = F.mean(0), F.std(0) + 1e-6
    up = np.unique(grp); pf = dict(zip(up, rng.permutation(len(up)) % 5)); fold = np.array([pf[g] for g in grp]); cv = {}
    for lam in (1e-4, 1e-3, 1e-2, 1e-1):
        nll = []
        for f in range(5):
            Wb = AJ.fit_lr(F[fold != f], y[fold != f], lam, mu, sd); lp = AJ.lr_logp(F[fold == f], Wb, mu, sd); yy = y[fold == f]; w = AJ.class_w(yy)
            nll.append(float(-(w * lp[np.arange(len(yy)), yy]).sum() / w.sum()))
        cv[lam] = float(np.mean(nll))
    lam = min(cv, key=cv.get); return AJ.fit_lr(F, y, lam, mu, sd), mu, sd, lam, cv


def items(per_game):                                                                  # per_game(X 評估 token, part) → 每局 log 機率；回傳 (6,000×10, 800×10)
    out = {}
    for p in "cvt":
        lp = per_game(ZE[f"X{p}"].astype(np.float64), p); ok = ZE[f"ok{p}"]; L = np.zeros((len(ZE[f"g{p}"]), 10))
        for i, g in enumerate(ZE[f"g{p}"]):
            g = [x for x in g if ok[x]] or list(g); z = lp[g].mean(0); L[i] = z - logsumexp(z)
        out[p] = L
    return np.concatenate([out["c"], out["v"]]), out["t"]


def d1r_items(Wb, mu, sd, use_ok=False):
    out = {}
    for p in "cvt":
        lp = AJ.lr_logp(ZE[f"X{p}"][:, :29].astype(np.float64), Wb, mu, sd); L = np.zeros((len(ZE[f"g{p}"]), 10))
        for i, g in enumerate(ZE[f"g{p}"]):
            z = lp[list(g)].mean(0); L[i] = z - logsumexp(z)                          # 同 d1r.py：題內全部局（不篩 ok）
        out[p] = L
    return np.concatenate([out["c"], out["v"]]), out["t"]


def a_fit(X, y):
    e = {"lph": lph_of(X), "lpr": np.log(np.clip(X[:, :10], 1e-6, None)), "top1": X[:, 10].astype(np.float64), "d_raw": X[:, 49].astype(np.float64)}
    nd = (e["d_raw"].mean(), e["d_raw"].std() + 1e-6); nt = (e["top1"].mean(), e["top1"].std() + 1e-6)
    m = AJ.fit_joint(e["lph"], e["lpr"], (e["top1"] - nt[0]) / nt[1], (e["d_raw"] - nd[0]) / nd[1], y, True)

    def per_game(Xe, p):
        with torch.no_grad():
            return m(*[torch.from_numpy(np.asarray(v, np.float64)) for v in (lph_of(Xe), np.log(np.clip(Xe[:, :10], 1e-6, None)), (Xe[:, 10] - nt[0]) / nt[1], (Xe[:, 49] - nd[0]) / nd[1])]).numpy()
    return m, per_game


def fit():
    z = np.load(sys.argv[sys.argv.index("--train") + 1]); X, y, grp = z["X"].astype(np.float64), z["y"].astype(np.int64), z["player"]
    Wb, mu, sd, lam, cv = d1r_fit(X[:, :29], y, grp); l, lt = d1r_items(Wb, mu, sd)
    np.savez_compressed(D / "item_D1r_X.npz", l=l, l_test=lt, W=Wb[0], b=Wb[1], mu=mu, sd=sd, lam=lam); print("D1r 擴大", {"rows": len(y), "lam": lam, "cv": cv}, flush=True)
    if "--d1r-only" in sys.argv:                                                     # P16X-lite：只需 D1r
        return
    m, pg = a_fit(X, y); la, lta = items(pg); np.savez_compressed(D / "item_A_X.npz", l=la, l_test=lta)
    print("A 擴大", {k: round(float(getattr(m, k)), 4) for k in ("a", "b0", "b1", "beta")}, flush=True)


if __name__ == "__main__":
    {"fit": fit}[sys.argv[1]]()
