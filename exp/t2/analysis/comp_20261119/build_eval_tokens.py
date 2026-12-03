"""R2-11/step-301（事前登錄 ACT-c17c4bcefdcc4848）部署準備：評估端 token eval_tokens_se_ooep_ALL.npz（92 欄＝eval_tokens_se_ooep 65＋T 23＋R 4；只留筆電）。
列序＝allp_20261119/seq_rows.npz（c 48,680／v 50,000／t 10,000）＝eval_tokens_se_ooep 的 Xc／Xv／Xt。
T 23 欄同 traj_20261119/gate295.py tokens()：CH 9（全部局）＋LV 4×〔HD0〕＋LV 4×〔HD1 黑〕＋LV 4×〔HD1 白〕＋旗標 is_hd1、is_hd2；HD≥2 無 LV；NaN→0。
來源：traj_eval/traj_eval_{0,1}.parquet（HD≥1）＋traj_eval/traj_eval_hd0_{0,1}.parquet（HD0，komi 6.5）；R 4 欄＝oo_20261116/eval_tokens_se_ooepR 的第 65～68 欄。
自我檢查：每列恰有一筆軌跡、R 檔前 65 欄＝eval_tokens_se_ooep。用法（repo 根目錄、筆電）：python exp/t2/analysis/comp_20261119/build_eval_tokens.py"""
import os
import numpy as np, pandas as pd
A = "exp/t2/analysis"; D = f"{A}/comp_20261119/traj_eval"
CH = ["own_wl_mean", "own_wl_q90", "own_sl_mean", "own_sl_gt2", "own_sl_gt5", "opp_sl_mean", "opp_sl_gt5", "own_sl_early", "own_sl_late"]; LV = ["lv_w10", "lv_wmean", "lv_rwin", "lv_rlead"]
s = np.load(f"{A}/allp_20261119/seq_rows.npz", allow_pickle=True); n = len(s["row"]); col = (np.char.lower(np.char.strip(s["color"].astype(str))) == "w").astype(int)
d = pd.concat([pd.read_parquet(f"{D}/traj_eval{h}_{k}.parquet") for h in ("", "_hd0") for k in (0, 1)]).sort_values("row")
assert d["row"].is_unique and len(d) == n, (len(d), n); r = d["row"].to_numpy(); h_ = d["hd"].to_numpy(); c_ = col[r]
F = np.zeros((n, 23), np.float32); F[r, :9] = np.nan_to_num(d[CH].to_numpy(np.float32)); lv = np.nan_to_num(d[LV].to_numpy(np.float32))
for k, m in enumerate([h_ == 0, (h_ == 1) & (c_ == 0), (h_ == 1) & (c_ == 1)]):
    F[r[m], 9 + 4 * k:13 + 4 * k] = lv[m]
F[r[h_ == 1], 21] = 1; F[r[h_ >= 2], 22] = 1
assert np.isnan(d.loc[d["hd"] >= 2, LV].to_numpy()).all(), "HD≥2 不應有 LV"
e = dict(np.load(f"{A}/oo_20261116/eval_tokens_se_ooep.npz", allow_pickle=True)); er = np.load(f"{A}/oo_20261116/eval_tokens_se_ooepR.npz", allow_pickle=True)
off = {"c": 0, "v": len(e["Xc"]), "t": len(e["Xc"]) + len(e["Xv"])}; assert off["t"] + len(e["Xt"]) == n
for p in ("c", "v", "t"):
    a = e[f"X{p}"]; assert np.array_equal(er[f"X{p}"][:, :65], a); e[f"X{p}"] = np.concatenate([a, F[off[p]:off[p] + len(a)], er[f"X{p}"][:, 65:69]], 1).astype(a.dtype)
np.savez(f"{A}/oo_20261116/eval_tokens_se_ooep_ALL.tmp.npz", **e); os.replace(f"{A}/oo_20261116/eval_tokens_se_ooep_ALL.tmp.npz", f"{A}/oo_20261116/eval_tokens_se_ooep_ALL.npz")
print("完成", {p: e[f"X{p}"].shape for p in "cvt"}, "HD0", int((h_ == 0).sum()), "HD1", int((h_ == 1).sum()), "HD≥2", int((h_ >= 2).sum()))
