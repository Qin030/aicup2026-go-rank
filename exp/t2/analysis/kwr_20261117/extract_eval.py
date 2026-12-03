"""R2-11/step-253b 整合準備：評估端 R 特徵（無答案 loader）。
列序與 SET 評估 token 相同（oo_20261116/eval_tokens_se_ooep.npz）：c＝Calibration 分區全部局（calibration_partition_games.parquet 序）、v＝Validation 題局（cv_questions()[2000:] 展開序）、t＝測試題局（meta t_q／t_g 序）。
抽取規則與 Train 相同（extract.py）：一般 KataGo（kata1-b18c384nbt-s9996604416）、maxVisits 1、日本規則、HD0 貼 6.5、其他 0.5、HD≥2 補星位黑子＋B/W 對調（color 欄＝實際顏色）；只分析終局 T（R 只用終局）。
標準化：只用 Train（kwr_train.parquet）的 μ／σ（tokens.block 同算法），寫入 r_norm.json；評估端套用、缺值補 0＋旗標。輸出 kwr_eval.parquet、r_tokens_eval.npz（Rc／Rv／Rt，各 4 欄）。
用法（repo 根目錄）：python exp/t2/analysis/kwr_20261117/extract_eval.py [--threads 32]"""
import csv, importlib.util, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
sys.argv += ["--hd2-lab", "real"]
sys.path.insert(0, str(Path.cwd())); sys.path.insert(0, str(Path(__file__).resolve().parent))
import extract as X
from tokens import RF
csv.field_size_limit(1 << 30)
OUT = Path("exp/t2/analysis/kwr_20261117")
def load(n, p):
    s = importlib.util.spec_from_file_location(n, p); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
J = load("pidj", "exp/t2/analysis/pid_20261110/judge.py")
M = np.load("exp/t2/analysis/pid_20261110/meta.npz", allow_pickle=True); src = list(M["sources"]); gidx = {(src[s], int(r)): i for i, (s, r) in enumerate(zip(M["src"], M["row"]))}
col = M["color"].astype(int); hdm = M["hd"].astype(int)


def rows():
    gt = pd.read_parquet("exp/t2/runs/RUN-R2-04-decode-tta-20x256-s1/scores/calibration_partition_games.parquet")
    ck = [(s, int(r)) for s, r in zip(gt["source"], gt["row"])]; vk = [k for gs, _ in J.cv_questions()[2000:] for k in gs]
    need = {}
    for s, r in ck + vk:
        need.setdefault(s, set()).add(r)
    sgf = {}
    for s in sorted(need):
        with open(f"training_v1.1/{s}", encoding="utf-8", newline="") as fh:
            for j, rec in enumerate(csv.DictReader(fh), start=1):
                if j in need[s]:
                    sgf[(s, j)] = rec["sgf_content"]; assert ("b" if col[gidx[(s, j)]] == 0 else "w") == rec["color"].strip().lower()
    out = [("c", i, sgf[k], "b" if col[gidx[k]] == 0 else "w") for i, k in enumerate(ck)] + [("v", i, sgf[k], "b" if col[gidx[k]] == 0 else "w") for i, k in enumerate(vk)]
    tq = {r["question_id"]: r for r in csv.DictReader(open("exp/t2/test_20261104/q/questions.csv", encoding="utf-8", newline=""))}
    for i, (q, g) in enumerate(zip(M["t_q"], M["t_g"])):
        r = tq[str(M["t_qids"][q])]; c = r[f"color_{g + 1}"].strip().lower(); assert (0 if c == "b" else 1) == int(M["t_color"][i])
        out.append(("t", i, r[f"sgf_{g + 1}"], c))
    assert sum(p == "c" for p, *_ in out) == 48680 and sum(p == "v" for p, *_ in out) == 50000 and sum(p == "t" for p, *_ in out) == 10000
    return out


def main():
    run = X.H.load_config(Path("configs/experiments/R2-11-extract-all.yaml")); kg = dict(run["katago"]); kg["binary"] = str(Path(kg["dir"]) / kg["binary"])
    assert X.H.file_sha256(Path(kg["binary"])) == kg["binary_sha256"] and X.H.file_sha256(X.MODEL) == X.MODEL_SHA
    R = rows(); metas, queries = [], []
    for gi, (p, i, sgf, c) in enumerate(R):
        m, q = X.build(gi, f"{p}:{i}", sgf, c); m["pick"] = []
        if q:
            q["analyzeTurns"] = [m["T"]]; queries.append(q)
        metas.append(m)
    print(json.dumps({"games": len(R), "queries": len(queries), "hd_ge2": int(sum(m["hd"] >= 2 for m in metas))}), flush=True)
    wd = OUT / "kg_eval"; wd.mkdir(parents=True, exist_ok=True)
    (wd / "analysis.cfg").write_text(X.H.analysis_config(dict(kg, analysis_threads=int(X.arg("--threads", "32")), nn_max_batch_size=64, fp16=True), wd), encoding="utf-8")
    eng = X.H.Engine([kg["binary"], "analysis", "-config", str(wd / "analysis.cfg"), "-model", str(X.MODEL)], wd / "stderr.log", 200)
    res, err, t0 = {}, 0, time.time()
    try:
        for d in eng.run(queries):
            if "error" in d:
                err += 1; continue
            ri = d["rootInfo"]; res.setdefault(int(d["id"]), {})[int(d["turnNumber"])] = (ri["winrate"], ri["scoreLead"], ri["currentPlayer"])
    finally:
        eng.close()
    df = pd.DataFrame([{"part": p, "idx": i, "hd": m["hd"], **{k: v for k, v in X.feats(m, res.get(gi, {})).items() if k in RF}} for gi, ((p, i, _, _), m) in enumerate(zip(R, metas))])
    df.to_parquet(OUT / "kwr_eval.parquet", index=False)
    tr = pd.read_parquet(OUT / "kwr_train.parquet"); V = tr[RF].to_numpy(np.float64); miss = np.isnan(V).any(1); mu, sd = V[~miss].mean(0), V[~miss].std(0) + 1e-9
    (OUT / "r_norm.json").write_text(json.dumps({"cols": RF, "mu": mu.tolist(), "sd": sd.tolist(), "n_train_valid": int((~miss).sum()), "source": "kwr_train.parquet（tokens.block 同算法）"}, indent=1))
    tok = {}
    for p in "cvt":
        E = df[df["part"] == p].sort_values("idx")[RF].to_numpy(np.float64); mm = np.isnan(E).any(1)
        tok[f"R{p}"] = np.c_[np.where(mm[:, None], 0.0, (E - mu) / sd), mm.astype(np.float64)].astype(np.float32)
    np.savez(OUT / "r_tokens_eval.npz", **tok)
    print(json.dumps({"errors": err, "seconds": round(time.time() - t0, 1), **{f"missing_{p}": int(tok[f"R{p}"][:, 3].sum()) for p in "cvt"},
                      "mean_r_win_by_part": {p: round(float(df[df["part"] == p]["r_win"].mean()), 4) for p in "cvt"}, "train_mean_r_win": round(float(tr["r_win"].mean()), 4)}), flush=True)


if __name__ == "__main__":
    main()
