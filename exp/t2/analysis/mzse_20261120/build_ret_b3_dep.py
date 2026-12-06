"""組裝題目分類頭所需的 b3 174,180 局（hslse_20261114/games.parquet 列序＝ret_b3.npy 列序）的對手檢索 34 欄部署版
＝ret_full_dep.npz（build_full_ret_dep.py；818,685 局 HD≤1）依 (source,row) 取列；HD≥2 局不在 games_full（題目分類頭排除含 HD≥2 局的題）→ 沿用 ret_b3 隔離值。
核對：(1) 列序：同映射取 ret_full.npz（隔離版）須重現 ret_b3.npy（每列最大差 <1e-3 的比例 ≥99%；差異只可能來自 pfold −1 的玩家）；(2) 部署版 b3 列已由 build_full_ret_dep.py 對 train_tokens_se_ooep_ALL 核對。
輸出 /mnt/aicup/mzse/ret_b3_dep.npy（float32，174,180×34）。用法（H200 repo 根目錄）：python exp/t2/analysis/mzse_20261120/build_ret_b3_dep.py"""
import json
from pathlib import Path
import numpy as np, pandas as pd
A = Path("exp/t2/analysis"); FULL = Path("/mnt/aicup/mzse/full"); OUT = Path("/mnt/aicup/mzse/ret_b3_dep.npy"); assert not OUT.exists(), "已存在"
RB = np.load("/mnt/aicup/mzse/ret_b3.npy"); og = pd.read_parquet(A / "hslse_20261114/games.parquet", columns=["source", "row"]); assert RB.shape == (len(og), 34)
g = pd.read_parquet(FULL / "games_full.parquet", columns=["source", "row"]); pof = {(s, int(r)): i for i, (s, r) in enumerate(zip(g["source"], g["row"]))}
pos = np.array([pof.get((s, int(r)), -1) for s, r in zip(og["source"], og["row"])]); hit = pos >= 0
RI = np.load(FULL / "ret_full.npz")["R"]; RD = np.load(FULL / "ret_full_dep.npz")["R"]
di = np.abs(RI[pos[hit]] - RB[hit]).max(1); ok_rate = float((di < 1e-3).mean())
out = RB.astype(np.float32).copy(); out[hit] = RD[pos[hit]]; assert np.isfinite(out).all()
dd = np.abs(out[hit] - RB[hit]); diag = {"b3": int(len(og)), "in_games_full": int(hit.sum()), "kept_iso_hd2": int((~hit).sum()), "iso_reproduce_rate": ok_rate,
                                         "dep_vs_iso_col_meanabs_max": float(dd.mean(0).max()), "dep_vs_iso_top1_R_flip": float((out[hit][:, 11:21].argmax(1) != RB[hit][:, 11:21].argmax(1)).mean())}
print(json.dumps(diag), flush=True); assert ok_rate >= 0.99, f"列序核對失敗：{diag}"
np.save(OUT, out); (OUT.parent / "ret_b3_dep.json").write_text(json.dumps(diag)); print("完成", OUT, flush=True)
