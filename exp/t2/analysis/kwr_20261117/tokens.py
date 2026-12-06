"""KataGo 終局特徵 R 的欄位與標準化函式，由 extract_eval.py 匯入。

RF：kwr_train.parquet／kwr_eval.parquet 中 R 的三欄（終局標註方勝率、領先目數、最後一手是否為標註方）。
block(d, cols)：取表 d 的 cols 欄，以沒有缺值的列的平均與標準差標準化、缺值補 0，再接一欄缺值旗標；回傳 (陣列, 缺值列數)。
README 第 5.10 節 train_tokens_se_ooepR.npz 的 4 欄即 block(kwr_train, RF)。本檔沒有命令列入口。"""
import numpy as np

RF = ["r_win", "r_lead", "r_last"]


def block(d, cols):
    V = d[cols].to_numpy(np.float64); miss = np.isnan(V).any(1)
    mu, sd = V[~miss].mean(0), V[~miss].std(0) + 1e-9
    return np.c_[np.where(miss[:, None], 0.0, (V - mu) / sd), miss.astype(np.float64)], int(miss.sum())
