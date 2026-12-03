"""R2-11/step-238（事前登錄見 activity）：OO 延伸三臂的隔離 token（筆電 GPU；輸出只含 Train〔A3 的庫含 Pilot 標籤，但輸出特徵只對 Train 查詢〕）。
A1 ooens：Ens3 嵌入的 OO；A2 oott：另加目標方對目標方 12 維；A3 oop：庫加 Pilot 局。用法：python exp/t2/analysis/oo_20261116/oo_ext.py"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path.cwd())); sys.path.insert(0, "exp/t2/analysis/oo_20261116")
import oo_tokens as O
from src.t2_strength import r2_11_trainfit as T
SRC, OUT = O.SRC, O.OUT
M = np.load(SRC / "meta.npz", allow_pickle=True); parts = list(M["parts"]); part, player, rank, color = M["part"], M["player"], M["rank"].astype(int), M["color"].astype(int)
sources = list(M["sources"]); gidx = {(sources[s], int(r)): i for i, (s, r) in enumerate(zip(M["src"], M["row"]))}
tf, _ = T.load_config(Path("configs/experiments/R2-11-trainfit-b3.yaml")); tr = T._train_tables(tf)
gi = np.array([gidx[(s, int(r))] for s, r in zip(tr["source"], tr["row"])]); y = rank[gi]; grp = player[gi].astype(np.int64)
base = np.load(OUT / "iso_tokens_se_oo.npz"); fold = base["fold"]; pfold = np.full(int(player.max()) + 1, -1); pfold[grp] = fold
ev = lambda F: F[:, :10] @ np.arange(10); diag = {}


def build(embf, bank_parts):
    E = np.load(SRC / embf, mmap_mode="r"); bi = np.flatnonzero(np.isin(part, [parts.index(p) for p in bank_parts]))
    B = np.asarray(E[bi]); bcol, bpl, blev = color[bi], player[bi].astype(np.int64), rank[bi]
    idx_g, cs = O.neighbours(np.asarray(E[gi]), color[gi], grp, B, bcol, bpl)      # idx_g＝庫內位置的全域索引（neighbours 回傳 bm[ix]＝B 的列號）
    nbf = pfold[bpl][idx_g]; return [O.feats(idx_g, cs, blev, nbf != f)[0] for f in range(5)]


def save(name, Fs, replace):
    out = {"fold": fold}
    for f in range(5):
        X = base[f"X{f}"]; out[f"X{f}"] = (np.concatenate([X[:, :53], Fs[f]], 1) if replace else np.concatenate([X, Fs[f]], 1)).astype(np.float32)
    np.savez_compressed(OUT / f"iso_tokens_se_{name}.npz", **out)
    h = [fold == f for f in range(5)]
    diag[name] = {"dim": int(out["X0"].shape[1]), "corr_ev_truth_held": [round(float(np.corrcoef(ev(Fs[f][h[f]]), y[h[f]])[0, 1]), 4) for f in range(5)],
                  "corr_with_oo_held": [round(float(np.corrcoef(ev(Fs[f][h[f]]), ev(base[f"X{f}"][h[f], 53:]))[0, 1]), 4) for f in range(5)], "top1_cos_median_held": [round(float(np.median(Fs[f][h[f], 10])), 4) for f in range(5)]}
    print(name, json.dumps(diag[name], ensure_ascii=False), flush=True)


save("ooens", build("emb_Ens3_opp.npy", ["train"]), True)
save("oott", build("emb_E_tgt.npy", ["train"]), False)
save("oop", build("emb_E_opp.npy", ["train", "pilot"]), True)
(OUT / "oo_ext_diag.json").write_text(json.dumps(diag, ensure_ascii=False, indent=1)); print("完成", flush=True)
