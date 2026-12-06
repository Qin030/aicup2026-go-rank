"""組隔離 token（筆電）：五折隔離編碼器 token（iso_20261115/iso_tokens.npz 的 X_0～X_4，50 欄）接上 SE 3 欄
（se_20261114/train_tokens_se.npz 的第 50～52 欄）＝53 欄。輸出：iso_tokens_se.npz（鍵 fold、X0～X4）。"""
import numpy as np
from pathlib import Path
L = Path("exp/t2/analysis/tactic_20261115"); SE = Path("exp/t2/analysis/se_20261114"); ISO = Path("exp/t2/analysis/iso_20261115")
zt = dict(np.load(SE / "train_tokens_se.npz")); se3 = zt["X"][:, 50:53]
zi = dict(np.load(ISO / "iso_tokens.npz")); zc = {"fold": zi["fold"]}
for k in range(5):
    assert len(zi[f"X{k}"]) == len(se3)
    zc[f"X{k}"] = np.concatenate([zi[f"X{k}"], se3], 1).astype(np.float32)
np.savez_compressed(L / "iso_tokens_se.npz", **zc)
print("iso", zc["X0"].shape)
