"""抽取全量棋局的 KataGo 終局特徵（maxVisits 1、日本規則、HD0 貼 6.5／HD1 0.5）；每局只評估終局（R 只用終局，與 extract.py 同一個 build／feats）。與既有 kwr_train 重疊的局逐值核對。
輸入：/mnt/aicup/mzse/full/games_full.parquet（擴大資料的棋局表）。輸出：/mnt/aicup/mzse/full/kwr_full.parquet（每局一列：game、hd 與 R 的 3 欄 r_win、r_lead、r_last）。
用法（H200 repo 根目錄）：python exp/t2/analysis/mzse_20261120/extract_full_r.py --katago-dir /mnt/aicup/katago --threads 48"""
import importlib.util, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path.cwd()))
KD, TH = (sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d for k, d in (("--katago-dir", ""), ("--threads", "48")))
sys.argv = ["extract.py", "--hd2-lab", "real"]
s = importlib.util.spec_from_file_location("kx", "exp/t2/analysis/kwr_20261117/extract.py"); X = importlib.util.module_from_spec(s); s.loader.exec_module(X)
FULL = Path("/mnt/aicup/mzse/full")


def main():
    run = X.H.load_config(Path("configs/experiments/R2-11-extract-all.yaml")); kg = dict(run["katago"], **({"dir": KD} if KD else {})); kg["binary"] = str(Path(kg["dir"]) / kg["binary"])
    assert X.H.file_sha256(Path(kg["binary"])) == kg["binary_sha256"] and X.H.file_sha256(X.MODEL) == X.MODEL_SHA
    g = pd.read_parquet(FULL / "games_full.parquet", columns=["source", "row", "color", "hd", "sgf"]); metas, queries = [], []
    for gi in range(len(g)):
        m, q = X.build(gi, f"{g['source'][gi]}:{int(g['row'][gi])}", g["sgf"][gi], g["color"][gi]); m["pick"] = []; metas.append(m)
        if q:
            q["analyzeTurns"] = [m["T"]]; queries.append(q)
    print(json.dumps({"games": len(g), "queries": len(queries)}), flush=True)
    wd = FULL / "kg"; wd.mkdir(parents=True, exist_ok=True)
    (wd / "analysis.cfg").write_text(X.H.analysis_config(dict(kg, analysis_threads=int(TH), nn_max_batch_size=64, fp16=True), wd), encoding="utf-8")
    eng = X.H.Engine([kg["binary"], "analysis", "-config", str(wd / "analysis.cfg"), "-model", str(X.MODEL)], wd / "stderr.log", 200)
    res, t0, cnt, err = {}, time.time(), 0, 0
    try:
        for d in eng.run(queries):
            if "error" in d:
                err += 1; continue
            ri = d["rootInfo"]; res.setdefault(int(d["id"]), {})[int(d["turnNumber"])] = (ri["winrate"], ri["scoreLead"], ri["currentPlayer"]); cnt += 1
            if cnt % 100000 == 0:
                print(json.dumps({"evals": cnt, "per_s": round(cnt / (time.time() - t0), 1)}), flush=True)
    finally:
        eng.close()
    df = pd.DataFrame([{"game": gi, "hd": m["hd"], **{k: v for k, v in X.feats(m, res.get(gi, {})).items() if k in X.RF}} for gi, m in enumerate(metas)])
    old = pd.read_parquet("exp/t2/analysis/kwr_20261117/kwr_train.parquet"); og = pd.read_parquet("exp/t2/analysis/hslse_20261114/games.parquet")
    key = dict(zip(zip(g["source"], g["row"].astype(int)), range(len(g)))); pairs = [(key[(s_, int(r_))], i) for i, (s_, r_) in enumerate(zip(og["source"], og["row"])) if (s_, int(r_)) in key]
    a = df.loc[[p for p, _ in pairs], X.RF].to_numpy(); b = old.loc[[q for _, q in pairs], X.RF].to_numpy(); diff = float(np.nanmax(np.abs(a - b)))
    df.to_parquet(FULL / "kwr_full.parquet", index=False)
    print(json.dumps({"ok": len(df), "errors": err, "r_valid": int(df["r_win"].notna().sum()), "overlap": len(pairs), "overlap_max_absdiff": diff, "seconds": round(time.time() - t0, 1)}), flush=True)


if __name__ == "__main__":
    main()
