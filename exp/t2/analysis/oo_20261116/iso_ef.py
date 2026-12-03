"""R2-11/step-241（事前登錄 ACT-b9a3e827391843dc）：以折內隔離編碼器 EF_f 重建完全隔離的 token（H200 GPU；只用 Train）。
折 f 的查詢與庫一律用 EF_f（訓練時沒看過折 f 玩家）的嵌入：原檢索 22 維（對手方對 Train 玩家×執色原型）、OO 12 維（對手方對對手方）、TT 12 維（目標方對目標方）。
庫一律先排除折 f 玩家與查詢本人再取前 50 名（β20）。其餘欄位沿用 iso_tokens_se（HD×執色、手數、HumanSL、隔離 d_raw、SE）。
輸出 oo_20261116/iso_ef_{base,oo,tt}.npz（X0～X4、fold；53／65／77 維）、iso_ef_E.npz（E0～E4＝EF_f 對手方嵌入，供 SET 注意力偏置）、iso_ef_diag.json。
用法（容器）：python exp/t2/analysis/oo_20261116/iso_ef.py"""
import json
from pathlib import Path
import numpy as np, torch
A = Path("exp/t2/analysis"); SRC, OUT = A / "pid_20261110", A / "oo_20261116"; TOP, BETA = 50, 20.0; dev = torch.device("cuda")
M = np.load(SRC / "meta.npz", allow_pickle=True); parts = list(M["parts"]); part, player, rank, color = M["part"], M["player"].astype(np.int64), M["rank"].astype(int), M["color"].astype(int)
gi = np.load(OUT / "tok_gi.npy"); z0 = np.load(A / "oppset_20261114/train_tokens.npz"); y = z0["y"].astype(int); grp = z0["player"].astype(np.int64); tcol = z0["color"].astype(int)
assert (player[gi] == grp).all() and (color[gi] == tcol).all() and (rank[gi] == y).all()
ref = np.load(A / "tactic_20261115/iso_tokens_se.npz"); fold = ref["fold"]; pfold = np.load(SRC / "player_fold.npy"); assert (pfold[grp] == fold).all()
trm = part == parts.index("train"); tri = np.flatnonzero(trm); plev = np.zeros(int(player.max()) + 1, int); plev[player[trm]] = rank[trm]
ev = lambda F: F[:, :10] @ np.arange(10)


def search(Q, qc, qpl, B, bcol, bpl, bex):
    idx = np.zeros((len(Q), TOP), np.int64); cs = np.zeros((len(Q), TOP), np.float32)
    for c in (0, 1):
        bm = np.flatnonzero((bcol == c) & ~bex); qm = np.flatnonzero(qc == c); Bg = torch.from_numpy(np.ascontiguousarray(B[bm])).to(dev).half(); bp = torch.from_numpy(bpl[bm]).to(dev)
        for s in range(0, len(qm), 2048):
            q = qm[s:s + 2048]; S = torch.from_numpy(np.ascontiguousarray(Q[q])).to(dev).half() @ Bg.T
            S[torch.from_numpy(qpl[q]).to(dev)[:, None] == bp[None, :]] = -2
            v, ix = torch.topk(S.float(), TOP, dim=1); idx[q] = bm[ix.cpu().numpy()]; cs[q] = v.cpu().numpy()
    return idx, cs


def f12(cs, lv):
    w = np.exp(BETA * (cs - cs[:, :1])); w /= w.sum(1, keepdims=True); F = np.zeros((len(cs), 12), np.float32)
    for k in range(10):
        F[:, k] = (w * (lv == k)).sum(1)
    F[:, 10] = cs[:, 0]; F[:, 11] = cs[:, 0] - cs[:, 1]; return F


def f22(cs, lv):
    F = np.zeros((len(cs), 22), np.float32); F[:, :12] = f12(cs, lv); F[:, 21] = F[:, 11]; F[:, 11] = 0; F[np.arange(len(cs)), 11 + lv[:, 0]] = 1; return F


def build(tag, f):
    Et = np.load(SRC / f"emb_{tag}_tgt.npy"); Eo = np.load(SRC / f"emb_{tag}_opp.npy")
    P, PL, PC = [], [], []
    for c in (0, 1):
        ix = np.flatnonzero(trm & (color == c)); ps = player[ix]; o = np.argsort(ps, kind="stable"); ix, ps = ix[o], ps[o]
        for g in np.split(ix, np.flatnonzero(np.diff(ps)) + 1):
            P.append(Et[g].astype(np.float32).mean(0)); PL.append(player[g[0]]); PC.append(c)
    P = np.stack(P); P = (P / np.linalg.norm(P, axis=1, keepdims=True).clip(1e-9)).astype(np.float16); PL, PC = np.array(PL), np.array(PC)
    i1, c1 = search(Eo[gi], 1 - tcol, grp, P, PC, PL, pfold[PL] == f); R = f22(c1, plev[PL][i1])
    bex = pfold[player[tri]] == f
    i2, c2 = search(Eo[gi], tcol, grp, Eo[tri], color[tri], player[tri], bex); OO = f12(c2, rank[tri][i2])
    i3, c3 = search(Et[gi], tcol, grp, Et[tri], color[tri], player[tri], bex); TT = f12(c3, rank[tri][i3])
    return R, OO, TT, np.ascontiguousarray(Eo[gi])


def main():
    base, oo, tt, E, diag = {"fold": fold}, {"fold": fold}, {"fold": fold}, {}, {}
    nio = np.load(OUT / "iso_tokens_se_oo.npz"); nit = np.load(OUT / "iso_tokens_se_oott.npz")
    for f in range(5):
        R, OO, TT, Ef = build(f"EF{f}", f); h = fold == f; rf = ref[f"X{f}"]
        base[f"X{f}"] = np.concatenate([R, rf[:, 22:53]], 1).astype(np.float32); oo[f"X{f}"] = np.concatenate([base[f"X{f}"], OO], 1); tt[f"X{f}"] = np.concatenate([oo[f"X{f}"], TT], 1); E[f"E{f}"] = Ef
        c = lambda a, b: round(float(np.corrcoef(a, b)[0, 1]), 4)
        diag[f] = {"held_n": int(h.sum()), "ret_ev_truth": c(ev(R[h]), y[h]), "oo_ev_truth": c(ev(OO[h]), y[h]), "tt_ev_truth": c(ev(TT[h]), y[h]),
                   "E_ret_ev_truth": c(ev(rf[h]), y[h]), "E_oo_ev_truth": c(ev(nio[f"X{f}"][h, 53:]), y[h]), "E_tt_ev_truth": c(ev(nit[f"X{f}"][h, 65:]), y[h]),
                   "oo_vs_E_oo": c(ev(OO[h]), ev(nio[f"X{f}"][h, 53:])), "tt_vs_E_tt": c(ev(TT[h]), ev(nit[f"X{f}"][h, 65:])),
                   "top1_cos_median": {"ret": round(float(np.median(R[h, 10])), 4), "oo": round(float(np.median(OO[h, 10])), 4), "tt": round(float(np.median(TT[h, 10])), 4),
                                       "E_ret": round(float(np.median(rf[h, 10])), 4), "E_oo": round(float(np.median(nio[f"X{f}"][h, 63])), 4), "E_tt": round(float(np.median(nit[f"X{f}"][h, 75])), 4)}}
        print("折", f, json.dumps(diag[f], ensure_ascii=False), flush=True)
    np.savez(OUT / "iso_ef_base.npz", **base); np.savez(OUT / "iso_ef_oo.npz", **oo); np.savez(OUT / "iso_ef_tt.npz", **tt); np.savez(OUT / "iso_ef_E.npz", **E)
    (OUT / "iso_ef_diag.json").write_text(json.dumps(diag, ensure_ascii=False, indent=1)); print("完成", flush=True)


if __name__ == "__main__":
    main()
