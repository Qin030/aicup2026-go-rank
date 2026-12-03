"""官方 MiniZero strength-estimator（改過特徵程式碼）的訓練／打分資料。H200、b3 原資料（hslse 174,180 局，Train 標籤）。
每局一行 SGF：(;GM[1]FF[4]SZ[19]KM[互先 6.5／讓先 0.5（日本規則）]RE[KataGo 終局勝率判定的勝方]BR[L<級>]WR[L<級>]TC[目標方 B/W]XF[整局常數 82 個] + 原棋譜著手)。
XF＝mzse Data（M59CWTSR）同一套整局常數：勝負 4（w）、整局手數＋T 23（t 的 24）、HumanSL 整局統計 20（s）、對手檢索 34（r）；目標方視角；
對手方版（打分 ＋O 用）：TC＝對手顏色、w 換對手視角、s 交換雙方（同 mzse side="opp"），t／r 維持目標方視角（同 mzse）。
輸出 /mnt/aicup/mzo/：sgf_A/train.sgf、sgf_B/train.sgf（訓練：該半邊、HD≤1、目標方至少 1 手）；score_{own,opp}.sgf＋score_games.npy（全部 174,180 局的打分列，順序＝局號）。
用法（H200 repo 根目錄）：python exp/t2/analysis/mzse_20261120/make_sgf.py"""
import csv, importlib.util, json, re, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path.cwd()))
s = importlib.util.spec_from_file_location("mzse", "exp/t2/analysis/mzse_20261120/mzse.py"); M = importlib.util.module_from_spec(s); s.loader.exec_module(M)
OUT = Path("/mnt/aicup/mzo"); csv.field_size_limit(1 << 30); RM = re.compile(r";([BW])\[([a-s]{2})\]")


def main():
    meta = pd.read_parquet(M.H.D / "games.parquet"); N = len(meta)
    kw = pd.read_parquet(M.ROOT / "exp/t2/analysis/kwr_20261117/kwr_train.parquet"); assert (kw["game"].to_numpy() == np.arange(N)).all(); hd = kw["hd"].to_numpy()
    miss = kw["r_win"].isna().to_numpy(); rw, rl, rlast = kw["r_win"].to_numpy(), kw["r_lead"].to_numpy(), kw["r_last"].to_numpy()
    w_own = np.nan_to_num(np.stack([rw, rl / 30, rlast, miss.astype(float)], 1)); w_opp = np.nan_to_num(np.stack([1 - rw, -rl / 30, 1 - rlast, miss.astype(float)], 1))
    z = np.load(M.OUT / "movenum.npz"); gl = np.log(np.clip(z["glen"].astype(np.float64), 1, 320)) / 6
    X0 = np.load(M.ROOT / "exp/t2/analysis/traj_20261119/iso_traj_T.npz")["X0"]; T = X0[:, 65:88].astype(np.float64)
    tf = np.concatenate([gl[:, None], (T - T.mean(0)) / (T.std(0) + 1e-9)], 1)                     # 同 Data（b3）
    s_own, s_opp = M.s_feats(X0[:, 29:49], "own"), M.s_feats(X0[:, 29:49], "opp"); rf = M.r_feats(np.load(M.OUT / "ret_b3.npy"))
    XO = np.concatenate([w_own, tf, s_own, rf], 1); XP = np.concatenate([w_opp, tf, s_opp, rf], 1); assert XO.shape == (N, 82) and np.isfinite(XO).all() and np.isfinite(XP).all()
    want = {}
    for i, (s_, r_) in enumerate(zip(meta["source"], meta["row"])):
        want.setdefault(s_, {})[int(r_)] = i
    sgf = [None] * N
    for s_, rows in want.items():
        with open(M.ROOT / "training" / s_, encoding="utf-8-sig", newline="") as fh:
            for j, raw in enumerate(csv.DictReader(fh), start=1):
                if j in rows:
                    sgf[rows[j]] = raw["sgf_content"]
    col = meta["color"].str.strip().str.upper().str[0].to_numpy(); lev = meta["level"].to_numpy().astype(int); half = meta["half"].to_numpy()
    fmt = lambda v: ",".join(f"{x:.5g}" for x in v)
    def line(i, tc, xf):
        mv = RM.findall(sgf[i]); assert mv and all(a != b for (a, _), (b, _) in zip(mv, mv[1:])), f"局 {i} 著手格式"
        won_t = (not miss[i]) and rw[i] >= 0.5; re_ = col[i] if won_t else ("W" if col[i] == "B" else "B")
        return (f"(;GM[1]FF[4]SZ[19]KM[{6.5 if hd[i] == 0 else 0.5}]RE[{re_}+R]PB[b]PW[w]BR[L{lev[i]}]WR[L{lev[i]}]TC[{tc}]XF[{fmt(xf)}]" + "".join(f";{c}[{p}]" for c, p in mv) + ")"), sum(c == tc for c, _ in mv)
    for d in ("sgf_A", "sgf_B"):
        (OUT / d).mkdir(parents=True, exist_ok=True)
    pl = meta["player"].astype(str).to_numpy(); dev = np.zeros(N, bool)                       # 選 checkpoint 用：各半邊 10% 玩家留作 dev（rng 20261114，同 mzse 的 dev 比例；不進訓練檔）
    for h in "AB":
        ps = sorted(set(pl[(half == h) & (hd <= 1)])); dp = set(np.random.default_rng(20261114).choice(ps, len(ps) // 10, replace=False).tolist()); dev |= (half == h) & np.isin(pl, list(dp))
    fo, fp = open(OUT / "score_own.sgf", "w"), open(OUT / "score_opp.sgf", "w"); ft = {h: open(OUT / f"sgf_{h}" / "train.sgf", "w") for h in "AB"}; cnt = {"A": 0, "B": 0}; nown = np.zeros(N, int)
    for i in range(N):
        lo, n_t = line(i, col[i], XO[i]); lp, _ = line(i, "W" if col[i] == "B" else "B", XP[i]); fo.write(lo + "\n"); fp.write(lp + "\n"); nown[i] = n_t
        if hd[i] <= 1 and n_t >= 1 and not dev[i]:
            ft[half[i]].write(lo + "\n"); cnt[half[i]] += 1
    np.save(OUT / "dev_games.npy", np.flatnonzero(dev & (hd <= 1)))
    for f in (fo, fp, *ft.values()):
        f.close()
    np.save(OUT / "score_games.npy", np.arange(N)); info = {"games": N, "train_A": cnt["A"], "train_B": cnt["B"], "xf": 82, "min_target_moves": int(nown.min())}
    (OUT / "make_sgf.json").write_text(json.dumps(info)); print(json.dumps(info), flush=True)


if __name__ == "__main__":
    main()
