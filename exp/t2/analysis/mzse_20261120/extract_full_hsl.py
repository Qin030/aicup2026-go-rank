"""step-324 修訂十二：擴大資料的 HumanSL 整局統計 20 欄（＝token 第 29～48 欄：自己 9 profile、對手 9 profile 的實際落子
平均 log 機率、log n_own、log n_opp）。b3 的 174,180 局沿用 iso_traj_T 既有 C++ 值；其餘局以 HumanSL PyTorch（hslpt.positions／policies 同法：同 C++ makeBasicRankProfile、
有子點不合法、下限 log 1e-6、日本規則、貼目一律 6.5〔同既有 token〕）計算全部落子；另重算 1,000 局重疊局核對。
子指令：run --shard k/K [--workers 12]（H200；CPU 多程序特徵化＋GPU 9 profile；每 5,000 局寫一塊 full/hsl/part_<k>_<i>.npz，可中斷重跑）｜assemble（→ full/hsl_full.npz）。
用法（H200 repo 根目錄）：python exp/t2/analysis/mzse_20261120/extract_full_hsl.py run --shard 0/2"""
import json, os, sys, time
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd, torch
sys.path.insert(0, str(Path.cwd())); sys.path.insert(0, "exp/t2/analysis/hslpt_20261107")
import hslpt as P                                                                       # noqa: E402
CMD = sys.argv[1]; A = lambda k, d: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d
FULL = Path(os.environ.get("R2_HSL_FULL", "/mnt/aicup/mzse/full")); HD_ = FULL / "hsl";   # R2_HSL_FULL：筆電補抽用本機副本（預設 NFS，行為不變）
PROF = ["15k", "10k", "7k", "5k", "3k", "2k", "1k", "1d", "2d", "3d", "4d", "5d"]   # X token 用其中 9 個（P9）
P9I = [0, 1, 2, 3, 4, 6, 7, 9, 11]                                                    # P12 中 P9（15k,10k,7k,5k,3k,1k,1d,3d,5d）的位置
CH = 5000
_F = {}


def _moves(sgf):
    from src.common.sgf_parser import parse_sgf
    r = parse_sgf(sgf); return [(m.color, m.point) for m in r.game.moves]


def featurize(args):                                                                  # 回傳 (自己局面打包, 對手局面打包)；局面＝(packbits 22 層, 全域 19, 落子索引, 下一手玩家)
    sgf, color = args
    if "f" not in _F:
        _F["f"] = P.Features(torch.load(P.CKPT, map_location="cpu", weights_only=False)["config"], 19)
    mv = _moves(sgf); out = []
    for c in (color, "w" if color == "b" else "b"):
        pos, okk = P.positions(mv, c, _F["f"], komi=6.5)
        if pos:
            out.append((np.packbits(np.stack([p[0] for p in pos]).astype(np.uint8).reshape(len(pos), -1), axis=1), np.stack([p[1] for p in pos]).astype(np.float32),
                        np.array([p[2] for p in pos], np.int64), np.array([p[3] for p in pos], np.int64), bool(okk)))
        else:
            out.append(None)
    return out


def todo():
    g = pd.read_parquet(FULL / "games_full.parquet", columns=["source", "row"]); og = pd.read_parquet("exp/t2/analysis/hslse_20261114/games.parquet")
    old = {(s_, int(r_)): i for i, (s_, r_) in enumerate(zip(og["source"], og["row"]))}; oi = np.array([old.get((s_, int(r_)), -1) for s_, r_ in zip(g["source"], g["row"])])
    se = pd.concat([pd.read_parquet(f"exp/t2/analysis/oofse_20261106/train_by{h}.parquet", columns=["k1", "k2"]) for h in "AB"]); b12 = set(zip(se["k1"], se["k2"].astype(int)))   # Train 第 1＋2 批（S 的 C++ 12 profile 表）
    inb12 = np.array([(s_, int(r_)) in b12 for s_, r_ in zip(g["source"], g["row"])])
    chk = np.flatnonzero(inb12 & (oi >= 0)); chk = np.random.default_rng(20261121).choice(chk, min(1000, len(chk)), replace=False)
    return g, oi, np.sort(np.concatenate([np.flatnonzero(~inb12), chk])), chk


def lp_batch(model, metas_rows, packs, dev, B=int(os.environ.get("R2_HSL_B", "4096")), emb_rows=None, emb_out=None):                                  # packs：[(局號, 打包)]；回傳 {局號: 9 profile 平均 log 機率}（多局合批、bf16）
    if not packs:
        return {}
    seg = np.concatenate([np.full(len(pk[2]), j) for j, (_, pk) in enumerate(packs)]); bins = np.concatenate([pk[0] for _, pk in packs]); globs = np.concatenate([pk[1] for _, pk in packs])
    idx = np.concatenate([pk[2] for _, pk in packs]); pla = np.concatenate([pk[3] for _, pk in packs]); n = len(idx); NP = len(metas_rows); lp = np.zeros((NP, n))   # NP＝12（原）或 9（R2_HSL_P9）
    wh = torch.from_numpy((pla == P.Board.WHITE).astype(np.int64)).to(dev); it = torch.from_numpy(idx).to(dev)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for s in range(0, n, B):
            b = torch.from_numpy(np.unpackbits(bins[s:s + B], axis=1)[:, :22 * 361].reshape(-1, 22, 19, 19).astype(np.float32)).to(dev); gl = torch.from_numpy(globs[s:s + B]).to(dev)
            occ = (b[:, 1] + b[:, 2]).reshape(len(b), 361) > 0
            for mi in range(NP):
                o = model.postprocess_output(model(b, gl, input_meta=metas_rows[mi][wh[s:s + B]])); lg = o[0][0][:, 0, :].float()
                lg[:, :361] = lg[:, :361].masked_fill(occ, float("-inf")); v = torch.log_softmax(lg, 1).gather(1, it[s:s + B, None])[:, 0]
                lp[mi, s:s + B] = torch.clamp(v, min=float(np.log(1e-6))).cpu().numpy()
    cnt = np.bincount(seg, minlength=len(packs))
    if emb_rows is not None:                                                          # pca128 表徵：同 hslpt_20261107/embed.py
        sums = np.zeros((len(packs), 768)); ok_ = np.array([pk[4] for _, pk in packs])
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for s in range(0, n, B):
                b = torch.from_numpy(np.unpackbits(bins[s:s + B], axis=1)[:, :22 * 361].reshape(-1, 22, 19, 19).astype(np.float32)).to(dev); gl = torch.from_numpy(globs[s:s + B]).to(dev)
                ex = P.ExtraOutputs(["trunkfinal"]); model(b, gl, input_meta=emb_rows[wh[s:s + B]], extra_outputs=ex); tf = ex.returned["trunkfinal"].float(); C = tf.shape[1]; flat = tf.flatten(2)
                at = flat.gather(2, it[s:s + B].clamp(max=360)[:, None, None].expand(-1, C, 1))[:, :, 0]; vec = torch.cat([at, flat.mean(2)], 1).cpu().numpy()
                np.add.at(sums, seg[s:s + B], vec)
        for j in range(len(packs)):
            emb_out[packs[j][0]] = ((sums[j] / cnt[j]).astype(np.float16), int(cnt[j])) if ok_[j] else (np.zeros(768, np.float16), 0)   # 同 embed.py：整局有非法手則不計
    return {packs[j][0]: np.array([np.bincount(seg, weights=lp[mi], minlength=len(packs))[j] / cnt[j] for mi in range(NP)]) for j in range(len(packs))}


class _Pad(torch.nn.Module):                                                           # R2_HSL_COMPILE＝1（11/22 ACT 見 activity）：torch.compile＋固定批量（不足補零、輸出只取前 n 列），避免每個新批量重新編譯
    def __init__(self, m, B):
        super().__init__(); self.m, self.B, self.c = m, B, torch.compile(m)

    def postprocess_output(self, o):
        return self.m.postprocess_output(o)

    def _cut(self, o, n):
        if torch.is_tensor(o):
            return o[:n] if o.dim() > 0 and o.shape[0] == self.B else o
        return type(o)(self._cut(v, n) for v in o) if isinstance(o, (tuple, list)) else o

    def forward(self, x, gl, input_meta=None, **kw):
        if kw:                                                                        # 表徵抽取（extra_outputs）走未編譯路徑
            return self.m(x, gl, input_meta=input_meta, **kw)
        n = len(x)
        if n < self.B:
            x = torch.cat([x, x.new_zeros(self.B - n, *x.shape[1:])]); gl = torch.cat([gl, gl.new_zeros(self.B - n, gl.shape[1])]); input_meta = torch.cat([input_meta, input_meta[:1].expand(self.B - n, -1)])
        return self._cut(self.c(x, gl, input_meta=input_meta), n)


def run():
    k, K = map(int, A("--shard", "0/1").split("/")); g, oi, idx, chk = todo(); idx = idx[idx % K == k]; HD_.mkdir(parents=True, exist_ok=True)
    sg = pd.read_parquet(FULL / "games_full.parquet", columns=["sgf", "color"]); sgf, col = sg["sgf"].to_numpy(), sg["color"].to_numpy(); dev = "cuda"
    P9 = os.environ.get("R2_HSL_P9") == "1"
    model = P.load(dev); metas_rows = []
    if os.environ.get("R2_HSL_COMPILE") == "1":
        model = _Pad(model, int(os.environ.get("R2_HSL_B", "4096")))
    for r in ([PROF[i] for i in P9I] if P9 else PROF):                                                                    # 每個 profile：[輪黑 metadata, 輪白 metadata]
        m = P.profile(r); metas_rows.append(torch.tensor(np.stack([m.get_metadata_row(nextPlayer=P.Board.BLACK, boardArea=361), m.get_metadata_row(nextPlayer=P.Board.WHITE, boardArea=361)]), dtype=torch.float32, device=dev))
    m1 = P.profile("1d", source="kgs"); emb_rows = None if P9 else torch.tensor(np.stack([m1.get_metadata_row(nextPlayer=P.Board.BLACK, boardArea=361), m1.get_metadata_row(nextPlayer=P.Board.WHITE, boardArea=361)]), dtype=torch.float32, device=dev)   # pca128 表徵：KGS 1d（同 embed.py）
    t0 = time.time(); done = 0; SUB = 300
    with Pool(int(A("--workers", "12"))) as pool:
        CIS = list(range(0, len(idx), CH)); ONLY = os.environ.get("R2_HSL_ONLY"); BENCH = int(os.environ.get("R2_HSL_BENCH", "0"))   # 筆電：ONLY＝只做這一塊（分塊編號）；BENCH＝只做前 n 局、測速不存檔
        if ONLY is not None:
            CIS = [int(ONLY) * CH]
        if os.environ.get("R2_HSL_REV") == "1":                                       # 分塊編號與內容不變
            CIS = CIS[::-1]
        for ci in CIS:
            out = HD_ / f"part_{k}_{ci // CH:04d}.npz"
            if out.is_file():
                continue
            rows = idx[ci:ci + CH][:BENCH] if BENCH else idx[ci:ci + CH]; S = np.full((len(rows), 26), np.nan); EM = np.zeros((len(rows), 2, 768), np.float16); EN = np.zeros((len(rows), 2), np.int64); buf = []
            def flush():
                for side in (0, 1):
                    eo = {}; res = lp_batch(model, metas_rows, [(j, r[side]) for j, r in buf if r[0] is not None and r[1] is not None], dev, emb_rows=emb_rows, emb_out=eo)
                    for j, (v_, c_) in eo.items():
                        EM[j, side] = v_; EN[j, side] = c_
                    for j, v in res.items():
                        if P9:
                            S[j, [12 * side + i for i in P9I]] = v
                        else:
                            S[j, 12 * side:12 * side + 12] = v
                        S[j, 24 + side] = np.log(max(len(dict(buf)[j][side][2]), 1))
            for j, r in enumerate(pool.imap(featurize, [(sgf[i], col[i]) for i in rows], chunksize=4)):   # CPU 特徵化與 GPU 合批重疊
                buf.append((j, r))
                if len(buf) >= SUB:
                    flush(); buf = []
                    if os.environ.get("R2_HSL_PROG") == "1" and (j + 1) % 1500 == 0:
                        print(json.dumps({"progress": out.name, "games_in_part": j + 1, "elapsed_s": round(time.time() - t0)}), flush=True)
            if buf:
                flush(); buf = []
            if BENCH:
                print(json.dumps({"bench_games": len(rows), "seconds": round(time.time() - t0, 1), "games_per_s": round(len(rows) / (time.time() - t0), 3), "finite": int(np.isfinite(S[:, :9]).all(1).sum())}), flush=True); return
            np.savez(out.with_suffix(".tmp.npz"), rows=rows, S=S, EM=EM, EN=EN, p9only=P9); out.with_suffix(".tmp.npz").rename(out); done += len(rows)
            print(json.dumps({"part": out.name, "games": done, "of": len(idx), "per_s": round(done / (time.time() - t0), 2)}), flush=True)
    print(json.dumps({"shard": f"{k}/{K}", "ok": True, "seconds": round(time.time() - t0)}), flush=True)


def assemble():
    if (FULL / "hsl_full.npz").exists():                                                # 冪等：已組裝就略過（MiniZero 與 P16X 兩條流程共用）
        print("已存在，略過", flush=True); return
    g, oi, idx, chk = todo(); n = len(g); fs = sorted(HD_.glob("part_*.npz")); Z = [np.load(f) for f in fs]; rows = np.concatenate([z["rows"] for z in Z]); S = np.concatenate([z["S"] for z in Z])
    assert len(np.unique(rows)) == len(rows) and set(rows.tolist()) == set(idx.tolist()), "分塊不完整"
    P9A = any(bool(z.get("p9only", False)) for z in Z) if hasattr(Z[0], "get") else any("p9only" in z.files and bool(z["p9only"]) for z in Z)   # 縮小範圍：只組 X 用 20 欄
    OLD = np.load("exp/t2/analysis/traj_20261119/iso_traj_T.npz")["X0"][:, 29:49].astype(np.float64)
    full26 = np.full((n, 26), np.nan); full26[rows] = S                                                   # S 用：12 profile（自己 12、對手 12、log n_own、log n_opp）
    full = np.full((n, 20), np.nan); full[rows] = np.c_[S[:, P9I], S[:, [12 + i for i in P9I]], S[:, 24:26]]   # X token 用：9 profile
    ck = np.sort(chk); a, b = full[ck], OLD[oi[ck]]; ok = np.isfinite(a).all(1)
    corr = [float(np.corrcoef(a[ok, j], b[ok, j])[0, 1]) for j in range(20)]; mad = [float(np.abs(a[ok, j] - b[ok, j]).mean()) for j in range(20)]
    have = oi >= 0; full[have] = OLD[oi[have]]                                                           # X token：b3 局一律沿用 C++ 值
    if P9A:
        assert ok.sum() >= 500 and min(corr) >= 0.99, f"重疊局核對未過：games={int(ok.sum())} min_corr={min(corr):.4f}"
        assert (~np.isfinite(full).all(1)).mean() <= 0.005, "無法特徵化的局超過 0.5%，不以平均補"
        miss = ~np.isfinite(full).all(1); full[miss] = np.nanmean(full, 0)
        np.savez(FULL / "hsl_full.tmp.npz", S=full.astype(np.float32), p9only=True, check_corr=corr, check_mean_abs_diff=mad, n_filled=int(miss.sum())); (FULL / "hsl_full.tmp.npz").rename(FULL / "hsl_full.npz")
        print(json.dumps({"rows": n, "extracted": len(rows), "reused_cpp_x": int(have.sum()), "filled": int(miss.sum()), "check_games": int(ok.sum()), "check_min_corr": min(corr), "p9only": True}), flush=True); return
    z12 = np.load(FULL / "s12_b12.npz", allow_pickle=True); k12 = {(str(s_), int(r_)): i for i, (s_, r_) in enumerate(zip(z12["source"], z12["row"]))}   # S：第 1＋2 批沿用 C++ 12 profile
    gi12 = np.array([k12.get((s_, int(r_)), -1) for s_, r_ in zip(g["source"], g["row"])]); h12 = gi12 >= 0
    c12 = [float(np.corrcoef(full26[ck, j], z12["S12"][gi12[ck], j])[0, 1]) for j in range(26)]; full26[h12] = z12["S12"][gi12[h12]]
    assert ok.sum() >= 500 and min(corr) >= 0.99 and min(c12) >= 0.99, f"重疊局核對未過（硬門檻）：games={int(ok.sum())} min_corr={min(corr):.4f} min_corr12={min(c12):.4f}"
    assert (~np.isfinite(full).all(1)).mean() <= 0.005 and (~np.isfinite(full26).all(1)).mean() <= 0.005, "無法特徵化的局超過 0.5%，不以平均補"
    miss = ~np.isfinite(full).all(1); full[miss] = np.nanmean(full, 0); miss26 = ~np.isfinite(full26).all(1); full26[miss26] = np.nanmean(full26, 0)   # 無法特徵化的局（極少）以平均補
    np.savez(FULL / "hsl_full.tmp.npz", S=full.astype(np.float32), S12=full26.astype(np.float32), check_corr=corr, check_corr12=c12, check_mean_abs_diff=mad, n_filled=int(miss.sum()), n_filled12=int(miss26.sum()))
    (FULL / "hsl_full.tmp.npz").rename(FULL / "hsl_full.npz")
    EM = np.zeros((n, 2, 768), np.float16); EN = np.zeros((n, 2), np.int64)                              # pca128 表徵：新抽＋第 1＋2 批沿用原 emb_train
    for z_ in Z:
        EM[z_["rows"]] = z_["EM"]; EN[z_["rows"]] = z_["EN"]
    ecos = {}
    for side, nm in ((0, "own"), (1, "opponent")):
        zz = np.load(f"exp/t2/analysis/hslpt_20261107/emb_train_{nm}.npz", allow_pickle=True); kx = {(d["source"], int(d["row"])): i for i, d in enumerate(map(json.loads, zz["keys"]))}
        gi_ = np.array([kx.get((s_, int(r_)), -1) for s_, r_ in zip(g["source"], g["row"])]); hm = gi_ >= 0
        cc = ck[(gi_[ck] >= 0) & (EN[ck, side] > 0)]; a_ = EM[cc, side].astype(np.float32); b_ = zz["emb"][gi_[cc]].astype(np.float32)
        ecos[nm] = float((np.sum(a_ * b_, 1) / np.linalg.norm(a_, axis=1).clip(1e-9) / np.linalg.norm(b_, axis=1).clip(1e-9)).mean()) if len(cc) else None
        EM[hm, side] = zz["emb"][gi_[hm]]; EN[hm, side] = zz["n"][gi_[hm]]
    assert all(v is not None and v >= 0.98 for v in ecos.values()), f"表徵重疊核對未過：{ecos}"
    np.savez(FULL / "emb_full.tmp.npz", EM=EM, EN=EN); (FULL / "emb_full.tmp.npz").rename(FULL / "emb_full.npz")
    print(json.dumps({"emb_check_cos": ecos, "emb_zero_own": int((EN[:, 0] == 0).sum()), "emb_zero_opp": int((EN[:, 1] == 0).sum())}), flush=True)
    print(json.dumps({"rows": n, "extracted": len(rows), "reused_cpp_x": int(have.sum()), "reused_cpp_s12": int(h12.sum()), "filled": int(miss.sum()), "filled12": int(miss26.sum()),
                      "check_games": int(ok.sum()), "check_min_corr": min(corr), "check_min_corr12": min(c12), "check_corr12": [round(c_, 4) for c_ in c12]}), flush=True)


def test():                                                                          # 冒煙：重疊局前 n 局與 C++ 既有值比較＋計時（不寫檔）
    g, oi, idx, chk = todo(); ck = np.sort(chk)[:int(A("--n", "60"))]; sg = pd.read_parquet(FULL / "games_full.parquet", columns=["sgf", "color"]); dev = "cuda"; model = P.load(dev)
    mr = [torch.tensor(np.stack([P.profile(r).get_metadata_row(nextPlayer=P.Board.BLACK, boardArea=361), P.profile(r).get_metadata_row(nextPlayer=P.Board.WHITE, boardArea=361)]), dtype=torch.float32, device=dev) for r in PROF]
    t0 = time.time()
    with Pool(int(A("--workers", "12"))) as pool:
        res = pool.map(featurize, [(sg["sgf"][i], sg["color"][i]) for i in ck], chunksize=2)
    t1 = time.time(); S = np.full((len(ck), 20), np.nan)
    for side in (0, 1):
        for j, v in lp_batch(model, mr, [(j, r[side]) for j, r in enumerate(res)], dev).items():
            S[j, 9 * side:9 * side + 9] = v[P9I]; S[j, 18 + side] = np.log(len(res[j][side][2]))
    t2 = time.time(); B = np.load("exp/t2/analysis/traj_20261119/iso_traj_T.npz")["X0"][:, 29:49][oi[ck]]
    m1 = P.profile("1d", source="kgs"); er = torch.tensor(np.stack([m1.get_metadata_row(nextPlayer=P.Board.BLACK, boardArea=361), m1.get_metadata_row(nextPlayer=P.Board.WHITE, boardArea=361)]), dtype=torch.float32, device=dev)
    keys = [(g["source"][i], int(g["row"][i])) for i in ck]; cs = {}
    for side, nm in ((0, "own"), (1, "opponent")):
        eo = {}; lp_batch(model, mr, [(j, r[side]) for j, r in enumerate(res)], dev, emb_rows=er, emb_out=eo)
        z = np.load(f"exp/t2/analysis/hslpt_20261107/emb_train_{nm}.npz", allow_pickle=True); kx = {(d["source"], int(d["row"])): i for i, d in enumerate(map(json.loads, z["keys"]))}
        pairs = [(j, kx[k]) for j, k in enumerate(keys) if k in kx and eo[j][1] > 0]
        a_ = np.stack([eo[j][0] for j, _ in pairs]).astype(np.float32); b_ = z["emb"][[q for _, q in pairs]].astype(np.float32)
        cs[nm] = {"games": len(pairs), "cos_mean": float((np.sum(a_ * b_, 1) / np.linalg.norm(a_, axis=1) / np.linalg.norm(b_, axis=1)).mean()), "max_abs": float(np.abs(a_ - b_).max()),
                  "n_equal": bool(all(eo[j][1] == int(z["n"][q]) for j, q in pairs))}
    print(json.dumps({"games": len(ck), "featurize_s": round(t1 - t0, 1), "gpu_s": round(t2 - t1, 1), "positions": int(sum(len(r[0][2]) + len(r[1][2]) for r in res)),
                      "corr": [round(float(np.corrcoef(S[:, j], B[:, j])[0, 1]), 4) for j in range(20)], "mean_abs_diff": [round(float(np.abs(S[:, j] - B[:, j]).mean()), 4) for j in range(20)], "emb_check": cs}))


if __name__ == "__main__":
    {"run": run, "assemble": assemble, "test": test}[CMD]()
