"""
既有 174,180 局沿用 traj_20261119/iso_traj_T.npz（X0 第 65～87 欄）；其餘局補抽（一般 KataGo b18 s9996604416、maxVisits 1、日本規則、HD0 貼 6.5／HD1 0.5，每手落子前局面＋終局）。
另從重疊局抽 1,000 局重抽核對（KataGo 1-visit 隨機對稱使重抽非確定，以逐欄相關 ≥0.98 核對）。子指令：run --shard k/K（H200，輸出 full/traj_<k>.parquet）｜assemble（→ full/traj_full.npz，F 818,685×23，列序＝games_full）。
用法（H200 repo 根目錄）：python exp/t2/analysis/mzse_20261120/extract_full_traj.py run --shard 0/2 --katago-dir /mnt/aicup/katago --threads 64"""
import importlib.util, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path.cwd()))
CMD = sys.argv[1]; A = lambda k, d: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d
KD, TH, SH = A("--katago-dir", ""), A("--threads", "64"), A("--shard", "0/1")
sys.argv = ["extract_traj.py", "--part", "train"]
s = importlib.util.spec_from_file_location("xt", "exp/t2/analysis/traj_20261119/extract_traj.py"); X = importlib.util.module_from_spec(s); s.loader.exec_module(X)
FULL = Path("/mnt/aicup/mzse/full")


def todo():
    g = pd.read_parquet(FULL / "games_full.parquet", columns=["source", "row", "color", "hd"]); og = pd.read_parquet("exp/t2/analysis/hslse_20261114/games.parquet")
    old = {(s_, int(r_)): i for i, (s_, r_) in enumerate(zip(og["source"], og["row"]))}; oi = np.array([old.get((s_, int(r_)), -1) for s_, r_ in zip(g["source"], g["row"])])
    chk = np.flatnonzero(oi >= 0); chk = np.random.default_rng(20261120).choice(chk, min(1000, len(chk)), replace=False)
    need = np.flatnonzero(oi < 0); return g, oi, np.sort(np.concatenate([need, chk])), set(chk.tolist())


def run():
    k, K = map(int, SH.split("/")); g, oi, idx, chk = todo(); idx = idx[idx % K == k]
    sg = pd.read_parquet(FULL / "games_full.parquet", columns=["sgf"])["sgf"].to_numpy()
    run_ = X.H.load_config(Path("configs/experiments/R2-11-extract-all.yaml")); kg = dict(run_["katago"], **({"dir": KD} if KD else {})); kg["binary"] = str(Path(kg["dir"]) / kg["binary"])
    assert X.H.file_sha256(Path(kg["binary"])) == kg["binary_sha256"] and X.H.file_sha256(X.MODEL) == X.MODEL_SHA
    metas, queries = {}, []
    for i in idx:
        m, q = X.build(int(i), sg[i], g["color"][i]); metas[int(i)] = m
        if q:
            queries.append(q)
    print(json.dumps({"shard": SH, "games": len(idx), "queries": len(queries), "evals": sum(len(q["analyzeTurns"]) for q in queries)}), flush=True)
    wd = FULL / f"kg_traj_{k}"; wd.mkdir(parents=True, exist_ok=True)
    (wd / "analysis.cfg").write_text(X.H.analysis_config(dict(kg, analysis_threads=int(TH), nn_max_batch_size=64, fp16=True), wd), encoding="utf-8")
    eng = X.H.Engine([kg["binary"], "analysis", "-config", str(wd / "analysis.cfg"), "-model", str(X.MODEL)], wd / "stderr.log", 200)
    pend, rows, t0, cnt, err = {}, [], time.time(), 0, 0
    try:
        for d in eng.run(queries):
            if "error" in d:
                err += 1; continue
            gi = int(d["id"]); ri = d["rootInfo"]; pend.setdefault(gi, {})[int(d["turnNumber"])] = (ri["winrate"], ri["scoreLead"], ri["currentPlayer"]); cnt += 1
            if len(pend[gi]) == metas[gi]["T"] + 1:
                rows.append({"row": gi, "hd": metas[gi]["hd"], **X.feats(metas[gi], pend.pop(gi))})
            if cnt % 1000000 == 0:
                print(json.dumps({"evals": cnt, "per_s": round(cnt / (time.time() - t0), 1), "games_done": len(rows)}), flush=True)
    finally:
        eng.close()
    for gi, r in pend.items():
        rows.append({"row": gi, "hd": metas[gi]["hd"], **X.feats(metas[gi], r)})
    done = {r["row"] for r in rows}
    rows += [{"row": gi, "hd": m["hd"], **dict.fromkeys(X.CH + X.LV, np.nan), "n_own": 0} for gi, m in metas.items() if gi not in done]
    pd.DataFrame(rows).sort_values("row").to_parquet(FULL / f"traj_{k}.parquet", index=False); print(json.dumps({"ok": len(rows), "errors": err, "seconds": round(time.time() - t0, 1)}), flush=True)


def assemble():
    if (FULL / "traj_full.npz").exists():                                                # 冪等：已組裝就略過（MiniZero 與 P16X 兩條流程共用）
        print("已存在，略過", flush=True); return
    g, oi, idx, chk = todo(); n = len(g); d = pd.concat([pd.read_parquet(f) for f in sorted(FULL.glob("traj_[0-9]*.parquet"))]).sort_values("row")
    assert d["row"].is_unique and set(d["row"]) == set(idx.tolist()), "分片不完整"
    col = (g["color"].to_numpy() == "w").astype(int); F = np.zeros((n, 23), np.float32); r = d["row"].to_numpy(); h_ = d["hd"].to_numpy(); c_ = col[r]
    F[r, :9] = np.nan_to_num(d[X.CH].to_numpy(np.float32)); lv = np.nan_to_num(d[X.LV].to_numpy(np.float32))
    for k, m in enumerate([h_ == 0, (h_ == 1) & (c_ == 0), (h_ == 1) & (c_ == 1)]):
        F[r[m], 9 + 4 * k:13 + 4 * k] = lv[m]
    F[r[h_ == 1], 21] = 1; F[r[h_ >= 2], 22] = 1                                          # 同 gate295.tokens
    OLD = np.load("exp/t2/analysis/traj_20261119/iso_traj_T.npz")["X0"][:, 65:88].astype(np.float32)
    ck = np.array(sorted(chk)); diff = float(np.abs(F[ck] - OLD[oi[ck]]).max())
    a_, b_ = F[ck].astype(np.float64), OLD[oi[ck]].astype(np.float64); var = (a_.std(0) > 1e-9) & (b_.std(0) > 1e-9)   # KataGo maxVisits 1 的隨機盤面對稱使重抽非確定 → 以逐欄相關核對（同勝負 R 的經驗：相關 0.9998）
    corr = [float(np.corrcoef(a_[:, j], b_[:, j])[0, 1]) for j in np.flatnonzero(var)]; mincorr = min(corr) if corr else 1.0
    have = oi >= 0; F2 = F.copy(); F2[have & ~np.isin(np.arange(n), r)] = OLD[oi[have & ~np.isin(np.arange(n), r)]]
    np.savez(FULL / "traj_full.tmp.npz", F=F2, check_maxdiff=diff); print(json.dumps({"rows": n, "extracted": len(r), "reused": int((have & ~np.isin(np.arange(n), r)).sum()), "check_games": len(ck), "check_maxdiff": diff}), flush=True)
    print(json.dumps({"check_min_corr": mincorr, "check_corr": [round(c_, 4) for c_ in corr]}), flush=True)
    assert mincorr >= 0.98, f"重疊局重抽與既有 T 相關過低（最小 {mincorr}）"
    (FULL / "traj_full.tmp.npz").rename(FULL / "traj_full.npz")                    # 核對通過才改名


if __name__ == "__main__":
    {"run": run, "assemble": assemble}[CMD]()
