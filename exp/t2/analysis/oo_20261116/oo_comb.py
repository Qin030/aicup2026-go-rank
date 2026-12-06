"""組裝合併檢索 token：ooc＝53＋OO（Ens3 嵌入、庫 Train＋Pilot）12＋TT（E 目標方、庫 Train）12＝77 維。筆電 GPU。
輸入：oo_20261116/iso_tokens_se_oo.npz、iso_tokens_se_oott.npz，pid_20261110/meta.npz、emb_Ens3_opp.npy，R2-11-trainfit-b3.yaml 的 Train 表。
輸出：oo_20261116/iso_tokens_se_ooc.npz（fold 與各折 X0～X4）。
用法（repo 根目錄）：python exp/t2/analysis/oo_20261116/oo_comb.py"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path.cwd())); sys.path.insert(0, "exp/t2/analysis/oo_20261116")
import oo_tokens as O
from src.t2_strength import r2_11_trainfit as T
SRC, OUT = O.SRC, O.OUT
M = np.load(SRC / "meta.npz", allow_pickle=True); parts = list(M["parts"]); part, player, rank, color = M["part"], M["player"], M["rank"].astype(int), M["color"].astype(int)
sources = list(M["sources"]); gidx = {(sources[s], int(r)): i for i, (s, r) in enumerate(zip(M["src"], M["row"]))}
tf, _ = T.load_config(Path("configs/experiments/R2-11-trainfit-b3.yaml")); tr = T._train_tables(tf)
gi = np.array([gidx[(s, int(r))] for s, r in zip(tr["source"], tr["row"])]); grp = player[gi].astype(np.int64)
base = np.load(OUT / "iso_tokens_se_oo.npz"); fold = base["fold"]; pfold = np.full(int(player.max()) + 1, -1); pfold[grp] = fold
E = np.load(SRC / "emb_Ens3_opp.npy", mmap_mode="r"); bi = np.flatnonzero(np.isin(part, [parts.index("train"), parts.index("pilot")]))
B = np.asarray(E[bi]); bcol, bpl, blev = color[bi], player[bi].astype(np.int64), rank[bi]
idx, cs = O.neighbours(np.asarray(E[gi]), color[gi], grp, B, bcol, bpl); nbf = pfold[bpl][idx]
tt = np.load(OUT / "iso_tokens_se_oott.npz"); out = {"fold": fold}
for f in range(5):
    F, _ = O.feats(idx, cs, blev, nbf != f); out[f"X{f}"] = np.concatenate([base[f"X{f}"][:, :53], F, tt[f"X{f}"][:, 65:77]], 1).astype(np.float32)
np.savez_compressed(OUT / "iso_tokens_se_ooc.npz", **out); print("完成", out["X0"].shape, flush=True)
