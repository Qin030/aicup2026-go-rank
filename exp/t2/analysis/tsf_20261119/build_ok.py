"""分支一題目層分類器的 Train 題遮罩 tsf_20261119/train_ok.npy（布林，長度＝tsf.py 的題數）：
題內每一盤都在 R2-11-trainfit 表內（第 1、2 批 Train HumanSL 抽取中，自己與對手兩方都有手的局；r2_11_trainfit._train_tables），
且該局玩家有五折折號（pid_20261110/player_fold.npy ≥ 0）。第 3 批玩家的題不納入。
用法（repo 根目錄）：python exp/t2/analysis/tsf_20261119/build_ok.py"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path.cwd()))
from src.t2_strength import r2_11_trainfit as T
A_ = Path("exp/t2/analysis"); OUT = A_ / "tsf_20261119"


def main():
    tf, _ = T.load_config(Path("configs/experiments/R2-11-trainfit.yaml")); tr = T._train_tables(tf)
    keys = set(zip(tr["source"], tr["row"].astype(int)))
    g = pd.read_parquet(A_ / "hslse_20261114/games.parquet", columns=["source", "row"])
    ins = np.array([k in keys for k in zip(g["source"], g["row"].astype(int))])
    pf = np.load(A_ / "pid_20261110/player_fold.npy"); player = np.load(A_ / "oo_20261116/train_tokens_se_ooep.npz")["player"].astype(np.int64); fold = pf[player]
    Q = np.load(OUT / "pulled" / "qgames_SETC297Q_s1.npz"); qg, qn = Q["q_games"], Q["q_n"]
    ok = np.array([ins[qg[i, :qn[i]]].all() and (fold[qg[i, :qn[i]]] >= 0).all() for i in range(len(qn))])
    np.save(OUT / "train_ok.npy", ok); print("Train 題", len(ok), "可用", int(ok.sum()), flush=True)


if __name__ == "__main__":
    main()
