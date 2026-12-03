"""OO 12＝對手方對庫內對手方）
同 P16EPALL 的 token 第 0～21、53～64 欄定義（iso_ef.f22／f12：前 50、β20、同執色規則、排除查詢本人）。
隔離：Train 玩家（TSF 玩家折 f＝0～4）的局一律用折內隔離編碼器 EF_f（R）、EF_f＋EFtac_f＋EFbig_f（OO，單位向量串接／√3），庫先排除折 f 玩家（同 iso_ef／iso_ens3）；
  折 −1 的 Train 玩家（154 人、845 局）以 player%5 指定折（編碼器看過，揭露）；Pilot／Holdout 玩家（任何編碼器與庫都沒有）用部署版（R：E；OO：Ens3、庫 Train＋Pilot），排除本人。
核對（不過即停）：(1) 原 174,180 局以本程式重算＝iso_ef_oo3 的 X_f（自身折）第 0～21、53～64 欄（最大差 <1e-3）；(2) 評估集 Calibration 前 5,000 局（seq_rows 序）以部署版重算＝評估 token 同欄（mzse/eval/ret_eval.npy；修正後門檻：每欄平均差 <1e-3、期望段位相關 >0.9999、最近鄰段位互換 <0.5%）。
輸出 full/ret_full.npz（R 818,685×34，列序＝games_full）。用法（H200 repo 根目錄）：python exp/t2/analysis/mzse_20261120/build_full_ret.py"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd, torch
sys.path.insert(0, str(Path.cwd()))
A = Path("exp/t2/analysis"); SRC = A / "pid_20261110"; FULL = Path("/mnt/aicup/mzse/full"); TOP, BETA = 50, 20.0; dev = torch.device("cuda")
M = np.load(SRC / "meta.npz", allow_pickle=True); parts = list(M["parts"]); part, player, rank, color = M["part"], M["player"].astype(np.int64), M["rank"].astype(int), M["color"].astype(int)
sources = list(M["sources"]); gidx = {(sources[s], int(r)): i for i, (s, r) in enumerate(zip(M["src"], M["row"]))}
pfold = np.load(SRC / "player_fold.npy"); trm = part == parts.index("train"); tri = np.flatnonzero(trm); plev = np.zeros(int(player.max()) + 1, int); plev[player[trm]] = rank[trm]


def search(Q, qc, qpl, B, bcol, bpl, bex):                                          # 同 iso_ef.search
    idx = np.zeros((len(Q), TOP), np.int64); cs = np.zeros((len(Q), TOP), np.float32)
    for c in (0, 1):
        bm = np.flatnonzero((bcol == c) & ~bex); qm = np.flatnonzero(qc == c); Bg = torch.from_numpy(np.ascontiguousarray(B[bm])).to(dev).half(); bp = torch.from_numpy(bpl[bm]).to(dev)
        for s in range(0, len(qm), 2048):
            q = qm[s:s + 2048]; S = torch.from_numpy(np.ascontiguousarray(Q[q])).to(dev).half() @ Bg.T
            S[torch.from_numpy(qpl[q]).to(dev)[:, None] == bp[None, :]] = -2
            v, ix = torch.topk(S.float(), TOP, dim=1); idx[q] = bm[ix.cpu().numpy()]; cs[q] = v.cpu().numpy()
    return idx, cs


def f12(cs, lv):                                                                    # 同 iso_ef.f12
    w = np.exp(BETA * (cs - cs[:, :1])); w /= w.sum(1, keepdims=True); F = np.zeros((len(cs), 12), np.float32)
    for k in range(10):
        F[:, k] = (w * (lv == k)).sum(1)
    F[:, 10] = cs[:, 0]; F[:, 11] = cs[:, 0] - cs[:, 1]; return F


def f22(cs, lv):                                                                    # 同 iso_ef.f22
    F = np.zeros((len(cs), 22), np.float32); F[:, :12] = f12(cs, lv); F[:, 21] = F[:, 11]; F[:, 11] = 0; F[np.arange(len(cs)), 11 + lv[:, 0]] = 1; return F


def protos(Et):                                                                      # Train 玩家×執色原型（同 iso_ef.build）
    P, PL, PC = [], [], []
    for c in (0, 1):
        ix = np.flatnonzero(trm & (color == c)); ps = player[ix]; o = np.argsort(ps, kind="stable"); ix, ps = ix[o], ps[o]
        for g in np.split(ix, np.flatnonzero(np.diff(ps)) + 1):
            P.append(Et[g].astype(np.float32).mean(0)); PL.append(player[g[0]]); PC.append(c)
    P = np.stack(P); return (P / np.linalg.norm(P, axis=1, keepdims=True).clip(1e-9)).astype(np.float16), np.array(PL), np.array(PC)


def iso_feats(q, f):                                                                 # 折 f 的隔離 34 欄（q：meta 局號）
    Et = np.load(SRC / f"emb_EF{f}_tgt.npy", mmap_mode="r"); Eo = np.load(SRC / f"emb_EF{f}_opp.npy", mmap_mode="r"); P, PL, PC = protos(Et)
    qc, qp = color[q], player[q]; i1, c1 = search(np.asarray(Eo[q]), 1 - qc, qp, P, PC, PL, pfold[PL] == f); R = f22(c1, plev[PL][i1])
    Es = [np.load(SRC / f"emb_{t}{f}_opp.npy", mmap_mode="r") for t in ("EF", "EFtac", "EFbig")]; cat = lambda ix: np.concatenate([np.asarray(E[ix]).astype(np.float32) for E in Es], 1) / np.sqrt(3)
    i2, c2 = search(cat(q), qc, qp, cat(tri), color[tri], player[tri], pfold[player[tri]] == f); return np.concatenate([R, f12(c2, rank[tri][i2])], 1)


def dep_feats(q, qc, qp, Eo_q, Eo3_q):                                               # 部署版（Pilot／Holdout／評估）：R 用 E 原型、OO 用 Ens3、庫 Train＋Pilot；排除查詢本人
    Et = np.load(SRC / "emb_E_tgt.npy", mmap_mode="r"); P, PL, PC = protos(Et)
    i1, c1 = search(Eo_q, 1 - qc, qp, P, PC, PL, np.zeros(len(PL), bool)); R = f22(c1, plev[PL][i1])
    E3 = np.load(SRC / "emb_Ens3_opp.npy", mmap_mode="r"); bi = np.flatnonzero(np.isin(part, [parts.index("train"), parts.index("pilot")]))
    i2, c2 = search(Eo3_q, qc, qp, np.asarray(E3[bi]), color[bi], player[bi], np.zeros(len(bi), bool)); return np.concatenate([R, f12(c2, rank[bi][i2])], 1)


def main():
    g = pd.read_parquet(FULL / "games_full.parquet", columns=["source", "row", "part"]); mi = np.array([gidx[(s_, int(r_))] for s_, r_ in zip(g["source"], g["row"])])
    out = np.full((len(g), 34), np.nan, np.float32); fo = pfold[player[mi]]; trq = part[mi] == parts.index("train"); fo = np.where(trq & (fo < 0), player[mi] % 5, fo)
    iso = np.load(A / "oo_20261116/iso_ef_oo3.npz"); og = pd.read_parquet(A / "hslse_20261114/games.parquet"); b3 = {(s_, int(r_)): i for i, (s_, r_) in enumerate(zip(og["source"], og["row"]))}
    diag = {}; ck_ = FULL / "ret_full_folds.npz"                                     # 折的結果已算過就沿用（重跑時省時間；核對仍重做）
    prev = dict(np.load(ck_)) if ck_.exists() else {}
    for f in range(5):
        sel = np.flatnonzero(trq & (fo == f)); F = prev[f"F{f}"] if f"F{f}" in prev else iso_feats(mi[sel], f); out[sel] = F
        if f"F{f}" not in prev:
            prev[f"F{f}"] = F; np.savez(ck_, **prev)
        ck = [(j, b3[(g["source"][k], int(g["row"][k]))]) for j, k in enumerate(sel) if (g["source"][k], int(g["row"][k])) in b3]
        a_ = F[[j for j, _ in ck]]; b_ = np.concatenate([iso[f"X{f}"][[r for _, r in ck]][:, :22], iso[f"X{f}"][[r for _, r in ck]][:, 53:65]], 1)
        ok_f = np.array([iso["fold"][r] == f for _, r in ck]); d = float(np.abs(a_[ok_f] - b_[ok_f]).max()) if ok_f.any() else None
        diag[f"fold{f}"] = {"games": len(sel), "b3_checked": int(ok_f.sum()), "b3_maxdiff": d}; print(json.dumps(diag[f"fold{f}"]), flush=True)
        assert d is not None and d < 1e-3, f"折 {f}：未重現 iso_ef_oo3（最大差 {d}）"
    oth = np.flatnonzero(~trq); Eo = np.load(SRC / "emb_E_opp.npy", mmap_mode="r"); E3 = np.load(SRC / "emb_Ens3_opp.npy", mmap_mode="r")
    out[oth] = dep_feats(mi[oth], color[mi[oth]], player[mi[oth]], np.asarray(Eo[mi[oth]]), np.asarray(E3[mi[oth]]))
    z = np.load(A / "allp_20261119/seq_rows.npz", allow_pickle=True); cr = np.flatnonzero(z["part"] == "c")[:5000]       # 評估集核對：Calibration 前 5,000 列（seq_rows 序）
    ci = np.array([gidx[(str(z["src"][i]), int(z["row"][i]))] for i in cr]); ref = np.load(Path("/mnt/aicup/mzse/eval/ret_eval.npy"))[cr]
    Fe = dep_feats(ci, color[ci], np.full(len(ci), -1), np.asarray(Eo[ci]), np.asarray(E3[ci])); diag["eval_check_maxdiff"] = float(np.abs(Fe - ref).max())
    diag["eval_check_maxdiff_R"] = float(np.abs(Fe[:, :22] - ref[:, :22]).max()); diag["eval_check_maxdiff_OO"] = float(np.abs(Fe[:, 22:] - ref[:, 22:]).max()); print(json.dumps(diag, ensure_ascii=False), flush=True)
    ev_ = lambda F_: F_[:, :10] @ np.arange(10); d_ = np.abs(Fe - ref)                 # 核對門檻修正（ACT 見 activity）：筆電 RTX 4060 與 H200 的 fp16 進位差使近似平手的最近鄰偶爾互換
    diag["eval_check_col_meanabs_max"] = float(d_.mean(0).max()); diag["eval_check_ev_corr_R"] = float(np.corrcoef(ev_(Fe[:, :22]), ev_(ref[:, :22]))[0, 1]); diag["eval_check_ev_corr_OO"] = float(np.corrcoef(ev_(Fe[:, 22:]), ev_(ref[:, 22:]))[0, 1])
    diag["eval_check_top1_flip"] = float((Fe[:, 11:21].argmax(1) != ref[:, 11:21].argmax(1)).mean()); print(json.dumps(diag, ensure_ascii=False), flush=True)
    assert diag["eval_check_col_meanabs_max"] < 1e-3 and min(diag["eval_check_ev_corr_R"], diag["eval_check_ev_corr_OO"]) > 0.9999 and diag["eval_check_top1_flip"] < 0.005, f"部署版未重現評估 token：{diag}"
    assert np.isfinite(out).all(); diag.update({"rows": len(g), "train_iso": int(trq.sum()), "fold_minus1_assigned": int((trq & (pfold[player[mi]] < 0)).sum()), "pilot_holdout_deploy": len(oth)})
    np.savez(FULL / "ret_full.npz", R=out, diag=json.dumps(diag)); print(json.dumps(diag, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
