"""step-217：組 token（筆電）。tac＝log1p(S、G)。輸出：train_tokens_setac.npz（SET-SE 53＋2，只含 Train）、iso_tokens_se.npz（隔離 X_f 50＋SE 3＝53，對照）、
iso_tokens_setac.npz（＋S、G＝55，候選）、eval_tokens_setac.npz（只留筆電）。"""
import numpy as np
from pathlib import Path
L = Path("exp/t2/analysis/tactic_20261115"); SE = Path("exp/t2/analysis/se_20261114"); ISO = Path("exp/t2/analysis/iso_20261115")
f = lambda a: np.log1p(np.nan_to_num(np.asarray(a, np.float32), nan=0.0))
tt = f(np.load(L / "tac_train.npy")); zt = dict(np.load(SE / "train_tokens_se.npz")); assert len(tt) == len(zt["X"])
se3 = zt["X"][:, 50:53]; zt["X"] = np.concatenate([zt["X"], tt], 1); np.savez_compressed(L / "train_tokens_setac.npz", **zt)
zi = dict(np.load(ISO / "iso_tokens.npz")); zc, zk = {"fold": zi["fold"]}, {"fold": zi["fold"]}
for k in range(5):
    zc[f"X{k}"] = np.concatenate([zi[f"X{k}"], se3], 1).astype(np.float32); zk[f"X{k}"] = np.concatenate([zc[f"X{k}"], tt], 1).astype(np.float32)
np.savez_compressed(L / "iso_tokens_se.npz", **zc); np.savez_compressed(L / "iso_tokens_setac.npz", **zk)
te = np.load(L / "tac_eval.npz"); ze = dict(np.load(SE / "eval_tokens_se.npz", allow_pickle=True))
for k in "cvt":
    assert len(te[k]) == len(ze[f"X{k}"]); ze[f"X{k}"] = np.concatenate([ze[f"X{k}"], f(te[k])], 1)
np.savez_compressed(L / "eval_tokens_setac.npz", **ze)
print("Train", zt["X"].shape, "iso", zc["X0"].shape, zk["X0"].shape, "；log1p 平均（Train／Cal／Val／Test）S", [round(float(x[:, -2].mean()), 4) for x in (zt["X"], ze["Xc"], ze["Xv"], ze["Xt"])],
      "G", [round(float(x[:, -1].mean()), 4) for x in (zt["X"], ze["Xc"], ze["Xv"], ze["Xt"])])
