"""R2-11/step-295（事前登錄 ACT-2129cc750dd64742）：讓子 ≥1 局整盤每手勝率／目數軌跡 → 每局 19 欄摘要（H200；不讀標籤）。
一般 KataGo（kata1-b18c384nbt-s9996604416，同 kwr_20261117/extract.py）、maxVisits 1、日本規則、komi 0.5；analyzeTurns＝0…T（每手落子前局面＋終局）。
HD1：原棋譜；HD≥2：補星位黑子（initialStones）＋B/W 對調（白先），color 欄＝實際顏色（同 kwr --hd2-lab real）。
視角：每個局面的 winrate／scoreLead 轉成目標方（lab）視角。本方手＝lab 的落子且全局手序 t≥10；對手手同理。損失：勝率 max(落子前−落子後,0)、目損 clip(前−後,0,40)。
欄位（CH 9 欄給所有 HD≥1；LV 4 欄只在 HD1 填、HD≥2 為 NaN）：
  CH：own_wl_mean、own_wl_q90、own_sl_mean、own_sl_gt2、own_sl_gt5、opp_sl_mean、opp_sl_gt5（對手手：目標方領先增加量）、own_sl_early（10～79 手）、own_sl_late（80 手以後）
  LV：lv_w10（第 10 手局面勝率）、lv_wmean（本方手落子前平均勝率）、lv_rwin（終局勝率）、lv_rlead（終局領先 ±30）
--part train：hslse_20261114/games.parquet（174,180 列＝train_tokens 列序）中 HD≥1 局；--part eval：allp_20261119/seq_rows.npz（108,680 列）中 HD≥1 局
（c／v 由 training_v1.1 讀棋譜、t 用清單內棋譜）。輸出 traj_20261119/traj_<part>_<k>.parquet：row（列序）、hd、欄位、n_own。
用法（H200 repo 根目錄）：python exp/t2/analysis/traj_20261119/extract_traj.py --part train|eval --shard k/K [--hd0] [--limit N] [--katago-dir /mnt/aicup/katago --threads 64]
修訂：--hd0 只抽分先 HD0 局（原棋譜、komi 6.5、日本規則），LV 4 欄也填（HD0 與 HD1 皆填）；輸出 traj_<part>_hd0_<k>.parquet。
不加 --hd0 時輸出與原版（SHA e936522e84efe6de，HD≥1）一致（只多一個日誌欄）。"""
import csv, json, re, sys, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path.cwd()))
from src.t2_strength import r2_11_humansl as H
csv.field_size_limit(1 << 30)
arg = lambda k, d: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d
PART = arg("--part", ""); assert PART in ("train", "eval"); HD0 = "--hd0" in sys.argv
WANT = (lambda h: h == 0) if HD0 else (lambda h: h >= 1)
K_, KK = map(int, arg("--shard", "0/1").split("/")); LIMIT = int(arg("--limit", "0"))
OUT = Path("exp/t2/analysis/traj_20261119"); OUT.mkdir(parents=True, exist_ok=True)
MODEL = Path("exp/t2/katago/general/kata1-b18c384nbt-s9996604416-d4316597426.bin.gz"); MODEL_SHA = "9d7a6afed8ff5b74894727e156f04f0cd36060a24824892008fbb6e0cba51f1d"
STONES = {2: "pd dp", 3: "pd dp dd", 4: "pd dp dd pp", 5: "pd dp dd pp jj", 6: "pd dp dd pp dj pj", 7: "pd dp dd pp dj pj jj", 8: "pd dp dd pp dj pj jd jp", 9: "pd dp dd pp dj pj jd jp jj"}
RHD, RMV = re.compile(r"HD\[(\d+)\]"), re.compile(r";([BW])\[([a-s]{2})?\]"); SW = {"b": "w", "w": "b"}; SKIP = 10
COL = "ABCDEFGHJKLMNOPQRST"; gtp = lambda s: "pass" if not s else f"{COL[ord(s[0]) - 97]}{19 - (ord(s[1]) - 97)}"
CH = ["own_wl_mean", "own_wl_q90", "own_sl_mean", "own_sl_gt2", "own_sl_gt5", "opp_sl_mean", "opp_sl_gt5", "own_sl_early", "own_sl_late"]
LV = ["lv_w10", "lv_wmean", "lv_rwin", "lv_rlead"]


def games():
    """回傳 [(row, sgf, color)]，只含 HD≥1 局；本分片＝row % KK == K_。"""
    want, out = {}, []
    if PART == "train":
        g = pd.read_parquet("exp/t2/analysis/hslse_20261114/games.parquet")
        for i, (s, r, c) in enumerate(zip(g["source"], g["row"].astype(int), g["color"])):
            if i % KK == K_:
                want.setdefault(s, {})[r] = (i, str(c).strip().lower())
    else:
        z = np.load("exp/t2/analysis/allp_20261119/seq_rows.npz", allow_pickle=True)
        for i in range(len(z["part"])):
            if i % KK != K_:
                continue
            if z["part"][i] == "t":
                s = str(z["sgf_t"][i]); m = RHD.search(s)
                assert m or not HD0, f"測試局缺 HD：{i}"
                if m and WANT(int(m.group(1))):
                    out.append((i, s, str(z["color"][i])))
            else:
                want.setdefault(str(z["src"][i]), {})[int(z["row"][i])] = (i, str(z["color"][i]))
    for s, rows in want.items():
        with open(f"training_v1.1/{s}", encoding="utf-8", newline="") as fh:
            for j, rec in enumerate(csv.DictReader(fh), start=1):
                if j in rows:
                    m = RHD.search(rec["sgf_content"]); assert m or not HD0, f"缺 HD：{s}:{j}"
                    if m and WANT(int(m.group(1))):
                        assert rec["color"].strip().lower() == rows[j][1]; out.append((rows[j][0], rec["sgf_content"], rows[j][1]))
    out.sort(); return out[:LIMIT] if LIMIT else out


def build(row, sgf, color):
    hd = int(RHD.search(sgf).group(1)); mv = RMV.findall(sgf); tags = [t.lower() for t, _ in mv]
    assert all(tags[i] != tags[i + 1] for i in range(len(tags) - 1)) and (not tags or tags[0] == "b")
    real = [SW[t] for t in tags] if hd >= 2 else tags; T = len(mv)
    moves = [[c.upper(), gtp(p)] for c, (_, p) in zip(real, mv)]; init = [["B", gtp(s)] for s in STONES[hd].split()] if hd >= 2 else []
    meta = {"hd": hd, "lab": color, "T": T, "who": real, "pas": [not p for _, p in mv]}
    q = None if T < SKIP + 2 else {"id": str(row), "moves": moves, "initialStones": init, "rules": "japanese", "komi": 6.5 if hd == 0 else 0.5, "boardXSize": 19, "boardYSize": 19,
                                     "analyzeTurns": list(range(T + 1)), "maxVisits": 1}
    return meta, q


def feats(meta, res):
    lab, T = meta["lab"], meta["T"]
    v = {t: ((wr if cur.lower()[0] == lab else 1 - wr), (lead if cur.lower()[0] == lab else -lead)) for t, (wr, lead, cur) in res.items()}
    o = dict.fromkeys(CH + LV, np.nan); o["n_own"] = 0
    if len(v) < T + 1:
        return o
    own = [t for t in range(SKIP, T) if meta["who"][t] == lab and not meta["pas"][t]]; opp = [t for t in range(SKIP, T) if meta["who"][t] != lab and not meta["pas"][t]]
    if own:
        wl = np.array([max(v[t][0] - v[t + 1][0], 0.0) for t in own]); sl = np.array([float(np.clip(v[t][1] - v[t + 1][1], 0, 40)) for t in own])
        e = [s for s, t in zip(sl, own) if t < 80]; l_ = [s for s, t in zip(sl, own) if t >= 80]
        o.update(own_wl_mean=wl.mean(), own_wl_q90=float(np.quantile(wl, 0.9)), own_sl_mean=sl.mean(), own_sl_gt2=(sl > 2).mean(), own_sl_gt5=(sl > 5).mean(),
                 own_sl_early=float(np.mean(e)) if e else np.nan, own_sl_late=float(np.mean(l_)) if l_ else np.nan, n_own=len(own))
        if meta["hd"] <= 1:
            o.update(lv_w10=v[SKIP][0], lv_wmean=float(np.mean([v[t][0] for t in own])), lv_rwin=v[T][0], lv_rlead=float(np.clip(v[T][1], -30, 30)))
    if opp:
        so = np.array([float(np.clip(v[t + 1][1] - v[t][1], 0, 40)) for t in opp]); o.update(opp_sl_mean=so.mean(), opp_sl_gt5=(so > 5).mean())   # 對手手的目損＝目標方領先在對手落子後增加的量
    return o


def main():
    run = H.load_config(Path("configs/experiments/R2-11-extract-all.yaml"))
    kg = dict(run["katago"], **({"dir": arg("--katago-dir", "")} if arg("--katago-dir", "") else {})); kg["binary"] = str(Path(kg["dir"]) / kg["binary"])
    assert H.file_sha256(Path(kg["binary"])) == kg["binary_sha256"] and H.file_sha256(MODEL) == MODEL_SHA
    gl = games(); metas, queries = {}, []
    for row, sgf, c in gl:
        m, q = build(row, sgf, c); metas[row] = m
        if q:
            queries.append(q)
    print(json.dumps({"part": PART, "shard": f"{K_}/{KK}", "hd0": HD0, "games": len(gl), "queries": len(queries), "evals": sum(len(q["analyzeTurns"]) for q in queries)}), flush=True)
    H0 = "_hd0" if HD0 else ""; wd = OUT / f"kg_{PART}{H0}_{K_}"; wd.mkdir(parents=True, exist_ok=True)
    (wd / "analysis.cfg").write_text(H.analysis_config(dict(kg, analysis_threads=int(arg("--threads", "64")), nn_max_batch_size=64, fp16=True), wd), encoding="utf-8")
    eng = H.Engine([kg["binary"], "analysis", "-config", str(wd / "analysis.cfg"), "-model", str(MODEL)], wd / "stderr.log", 200)
    pend, rows, t0, cnt, err = {}, [], time.time(), 0, 0
    try:
        for d in eng.run(queries):
            if "error" in d:
                err += 1; continue
            gi = int(d["id"]); ri = d["rootInfo"]; pend.setdefault(gi, {})[int(d["turnNumber"])] = (ri["winrate"], ri["scoreLead"], ri["currentPlayer"]); cnt += 1
            if len(pend[gi]) == metas[gi]["T"] + 1:
                rows.append({"row": gi, "hd": metas[gi]["hd"], **feats(metas[gi], pend.pop(gi))})
            if cnt % 500000 == 0:
                print(json.dumps({"evals": cnt, "per_s": round(cnt / (time.time() - t0), 1), "games_done": len(rows)}), flush=True)
    finally:
        eng.close()
    for gi, r in pend.items():
        rows.append({"row": gi, "hd": metas[gi]["hd"], **feats(metas[gi], r)})
    done = {r["row"] for r in rows}
    for row, m in metas.items():
        if row not in done:
            rows.append({"row": row, "hd": m["hd"], **dict.fromkeys(CH + LV, np.nan), "n_own": 0})
    df = pd.DataFrame(rows).sort_values("row"); tag = f"_lim{LIMIT}" if LIMIT else ""
    df.to_parquet(OUT / f"traj_{PART}{H0}_{K_}{tag}.parquet", index=False)
    print(json.dumps({"ok": len(df), "valid": int(df["own_sl_mean"].notna().sum()), "errors": err, "seconds": round(time.time() - t0, 1)}), flush=True)


if __name__ == "__main__":
    main()
