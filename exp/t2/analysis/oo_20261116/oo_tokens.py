"""R2-11/step-237（事前登錄 ACT-289838decc2145aa）：OO＝未標註對手的「對手對對手」檢索特徵（筆電 GPU；輸出只含 Train）。
查詢＝每局對手方 E 嵌入；庫＝Train 全部局（同目標執色）的對手方嵌入，鄰居標籤＝該局目標玩家的等級。前 50 名、β20 softmax → 十級分布＋top-1 cos＋top1−top2（12 維）。
一律排除查詢局目標本人的所有局；折 f 另排除以折 f 玩家為目標的局（先取前 150 名再過濾）。
輸出 oo_20261116/iso_tokens_se_oo.npz（X0～X4＝iso_tokens_se 53 維＋OO 12 維、fold）與 oo_diag.json。
用法：python exp/t2/analysis/oo_20261116/oo_tokens.py"""
import json, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path.cwd()))
from src.t2_strength import r2_11_trainfit as T
SRC, OUT = Path("exp/t2/analysis/pid_20261110"), Path("exp/t2/analysis/oo_20261116"); TOP, BETA, M_ = 50, 20.0, 150
dev = torch.device("cuda")


def neighbours(Q, qcol, qpl, B, bcol, bpl):
    """每個查詢在同執色庫中取前 M_ 名（排除同一目標玩家）。回傳庫內全域索引與 cos。"""
    idx = np.zeros((len(Q), M_), np.int64); cs = np.zeros((len(Q), M_), np.float32)
    for c in (0, 1):
        bm = np.flatnonzero(bcol == c); qm = np.flatnonzero(qcol == c)
        Bg = torch.from_numpy(B[bm].astype(np.float32)).to(dev).half(); bp = torch.from_numpy(bpl[bm]).to(dev)
        for s in range(0, len(qm), 2048):
            q = qm[s:s + 2048]; S = torch.from_numpy(Q[q].astype(np.float32)).to(dev).half() @ Bg.T
            S[torch.from_numpy(qpl[q]).to(dev)[:, None] == bp[None, :]] = -2
            v, ix = torch.topk(S.float(), M_, dim=1); idx[q] = bm[ix.cpu().numpy()]; cs[q] = v.cpu().numpy()
    return idx, cs


def feats(idx, cs, blev, valid):
    """valid（Q×M_ bool）內依序取前 TOP 名。"""
    keep = valid & (np.cumsum(valid, 1) <= TOP); w = np.exp(BETA * (cs - cs.max(1, keepdims=True))) * keep
    F = np.zeros((len(idx), 12), np.float32); lv = blev[idx]
    for k in range(10):
        F[:, k] = (w * (lv == k)).sum(1)
    F[:, :10] /= np.maximum(F[:, :10].sum(1, keepdims=True), 1e-12)
    r = np.cumsum(valid, 1); c1 = np.where(valid & (r == 1), cs, 0).sum(1); c2 = np.where(valid & (r == 2), cs, 0).sum(1)
    F[:, 10] = c1; F[:, 11] = c1 - c2; return F, int((valid.sum(1) < TOP).sum())


def main():
    M = np.load(SRC / "meta.npz", allow_pickle=True); parts = list(M["parts"]); part, player, rank, color = M["part"], M["player"], M["rank"].astype(int), M["color"].astype(int)
    sources = list(M["sources"]); gidx = {(sources[s], int(r)): i for i, (s, r) in enumerate(zip(M["src"], M["row"]))}
    Eo = np.load(SRC / "emb_E_opp.npy", mmap_mode="r"); tri = np.flatnonzero(part == parts.index("train"))
    B = np.asarray(Eo[tri]); bcol, bpl, blev = color[tri], player[tri].astype(np.int64), rank[tri]
    tf, _ = T.load_config(Path("configs/experiments/R2-11-trainfit-b3.yaml")); tr = T._train_tables(tf)
    gi = np.array([gidx[(s, int(r))] for s, r in zip(tr["source"], tr["row"])]); y = rank[gi]; grp = player[gi].astype(np.int64)
    ref = np.load("exp/t2/analysis/tactic_20261115/iso_tokens_se.npz"); fold = ref["fold"]; z0 = np.load("exp/t2/analysis/oppset_20261114/train_tokens.npz"); assert (z0["player"] == grp).all()
    pfold = np.full(int(player.max()) + 1, -1); pfold[grp] = fold; bfold = pfold[bpl]
    idx, cs = neighbours(np.asarray(Eo[gi]), color[gi], grp, B, bcol, bpl); nbf = bfold[idx]
    print("檢索完成：查詢", len(gi), "庫", len(tri), "top-1 cos 平均", round(float(cs[:, 0].mean()), 4), flush=True)
    out = {"fold": fold}; diag = {"n_query": int(len(gi)), "n_bank": int(len(tri)), "folds": {}}; ev = lambda F: F[:, :10] @ np.arange(10)
    for f in range(5):
        F, short = feats(idx, cs, blev, nbf != f); out[f"X{f}"] = np.concatenate([ref[f"X{f}"], F], 1).astype(np.float32); h = fold == f
        d = {"short_rows": short, "held_n": int(h.sum()), "top1_cos_mean_held": round(float(F[h, 10].mean()), 4), "top1_cos_q": [round(float(x), 4) for x in np.percentile(F[h, 10], [10, 50, 90, 99])],
             "corr_oo_ev_truth_held": round(float(np.corrcoef(ev(F[h]), y[h])[0, 1]), 4), "corr_ret_ev_truth_held": round(float(np.corrcoef(ev(ref[f"X{f}"][h]), y[h])[0, 1]), 4),
             "corr_oo_ret_held": round(float(np.corrcoef(ev(F[h]), ev(ref[f"X{f}"][h]))[0, 1]), 4),
             "top1_level_acc_within1_oo": round(float((np.abs(blev[idx[h][np.arange(h.sum()), (nbf[h] != f).argmax(1)]] - y[h]) <= 1).mean()), 4)}
        diag["folds"][f] = d; print("折", f, json.dumps(d, ensure_ascii=False), flush=True)
    np.savez_compressed(OUT / "iso_tokens_se_oo.npz", **out); np.savez_compressed(OUT / "oo_nb_train.npz", idx=idx.astype(np.int32), cs=cs.astype(np.float16), q50=np.percentile(cs[:, 0], 50))
    (OUT / "oo_diag.json").write_text(json.dumps(diag, ensure_ascii=False, indent=1)); print("完成", flush=True)


if __name__ == "__main__":
    main()
