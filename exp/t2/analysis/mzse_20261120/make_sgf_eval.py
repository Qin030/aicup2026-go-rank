"""官方 MZO 的評估集 SGF（Calibration／Validation／測試 108,680 列＝allp_20261119/seq_rows 列序；H200、只用特徵，BR／WR 一律佔位 L0、不讀任何等級）。
XF 與訓練（make_sgf.py）同一套：勝負 4（kwr_eval，目標方；對手版翻轉）、整局手數＋T 23（traj_eval，以 b3 平均／SD 標準化＝mzse.t_stats）、HumanSL 20（hsl_eval，mzse.s_feats）、檢索 34（ret_eval，mzse.r_feats）。
棋譜：seq_rows 的 sgf_t（測試）或訓練 CSV 的 sgf_content（src、row；只取棋譜欄）。KM：HD0 6.5、其餘 0.5。輸出 /mnt/aicup/mzo/eval_own.sgf、eval_opp.sgf（一列一局）＋make_sgf_eval.json。
用法（H200 repo 根目錄）：python exp/t2/analysis/mzse_20261120/make_sgf_eval.py"""
import csv, importlib.util, json, re, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path.cwd()))
s = importlib.util.spec_from_file_location("mzse", "exp/t2/analysis/mzse_20261120/mzse.py"); M = importlib.util.module_from_spec(s); s.loader.exec_module(M)
OUT = Path("/mnt/aicup/mzo"); csv.field_size_limit(1 << 30); RM = re.compile(r";([BW])\[([a-s]{2})\]")


def main():
    z = np.load(M.ROOT / "exp/t2/analysis/allp_20261119/seq_rows.npz", allow_pickle=True); n = len(z["part"])
    hd = np.load(M.EVD / "hd.npy"); kw = pd.read_parquet(M.ROOT / "exp/t2/analysis/kwr_20261117/kwr_eval.parquet"); assert len(kw) == n and (kw["hd"].to_numpy() == hd).all() and (kw["part"].to_numpy() == z["part"]).all()
    sgf = [str(x) if x is not None else "" for x in z["sgf_t"]]; need = {}
    for i in range(n):
        if not sgf[i]:
            need.setdefault(str(z["src"][i]), {})[int(z["row"][i])] = i
    for s_, rows in need.items():
        with open(M.ROOT / "training" / s_, encoding="utf-8-sig", newline="") as fh:
            for j, raw in enumerate(csv.DictReader(fh), start=1):
                if j in rows:
                    sgf[rows[j]] = raw["sgf_content"]
    assert all(sgf), "有評估局缺棋譜"
    miss = kw["r_win"].isna().to_numpy(); rw, rl, rlast = (np.nan_to_num(kw[c].to_numpy()) for c in ("r_win", "r_lead", "r_last"))
    w_own = np.stack([rw, rl / 30, rlast, miss.astype(float)], 1); w_opp = np.stack([1 - rw, -rl / 30, 1 - rlast, miss.astype(float)], 1)
    T = np.load(M.EVD / "traj_eval.npy").astype(np.float64); mu, sd = M.t_stats(); S_ = np.load(M.EVD / "hsl_eval.npy"); R_ = np.load(M.EVD / "ret_eval.npy")
    mv = [RM.findall(x) for x in sgf]; gl = np.log(np.clip(np.array([len(m) for m in mv], np.float64), 1, 320)) / 6
    tf = np.concatenate([gl[:, None], (T - mu) / sd], 1); rf = M.r_feats(R_)
    XO = np.concatenate([w_own, tf, M.s_feats(S_, "own"), rf], 1); XP = np.concatenate([w_opp, tf, M.s_feats(S_, "opp"), rf], 1); assert XO.shape == (n, 82) and np.isfinite(XO).all() and np.isfinite(XP).all()
    col = np.char.upper(z["color"].astype(str)); fmt = lambda v: ",".join(f"{x:.5g}" for x in v); nt = np.zeros(n, int)
    def line(i, tc, xf):
        return f"(;GM[1]FF[4]SZ[19]KM[{6.5 if hd[i] == 0 else 0.5}]RE[B+R]PB[b]PW[w]BR[L0]WR[L0]TC[{tc}]XF[{fmt(xf)}]" + "".join(f";{c}[{p}]" for c, p in mv[i]) + ")"
    with open(OUT / "eval_own.sgf", "w") as fo, open(OUT / "eval_opp.sgf", "w") as fp:
        for i in range(n):
            assert mv[i], f"評估局 {i} 無著手"; oc = "W" if col[i] == "B" else "B"
            fo.write(line(i, col[i], XO[i]) + "\n"); fp.write(line(i, oc, XP[i]) + "\n"); nt[i] = sum(c == col[i] for c, _ in mv[i])
    info = {"rows": n, "min_target_moves": int(nt.min()), "zero_target_rows": int((nt == 0).sum()), "hd_counts": np.bincount(hd.astype(int)).tolist()}
    (OUT / "make_sgf_eval.json").write_text(json.dumps(info)); print(json.dumps(info), flush=True)


if __name__ == "__main__":
    main()
