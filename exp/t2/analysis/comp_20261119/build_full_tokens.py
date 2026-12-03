"""R2-11/step-301（事前登錄 ACT-c17c4bcefdcc4848）部署準備：全 Train token train_tokens_se_ooep_ALL.npz（92 欄＝train_tokens_se_ooep 65＋T 23＋R 4，欄序同 iso_comb_RT）。
T＝traj_20261119/iso_traj_T 的 X0 第 65～87 欄（已驗證五折相同、與標籤無關）；R＝oo_20261116/train_tokens_se_ooepR 的第 65～68 欄（已驗證＝隔離 R）。其餘欄位（y、player、color、E…）照抄 train_tokens_se_ooep。
用法（H200，exp/t2/analysis 目錄下）：python comp_20261119/build_full_tokens.py"""
import os
import numpy as np
z = dict(np.load("oo_20261116/train_tokens_se_ooep.npz")); t = np.load("traj_20261119/iso_traj_T.npz"); r = np.load("oo_20261116/train_tokens_se_ooepR.npz")
assert np.array_equal(r["X"][:, :65], z["X"]) and all(np.array_equal(t["X0"][:, 65:], t[f"X{f}"][:, 65:]) for f in range(1, 5))
z["X"] = np.concatenate([z["X"], t["X0"][:, 65:88], r["X"][:, 65:69]], 1).astype(z["X"].dtype); assert z["X"].shape[1] == 92
np.savez("oo_20261116/train_tokens_se_ooep_ALL.tmp.npz", **z); os.replace("oo_20261116/train_tokens_se_ooep_ALL.tmp.npz", "oo_20261116/train_tokens_se_ooep_ALL.npz"); print("完成", z["X"].shape)
