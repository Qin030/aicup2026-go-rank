"""R／W 兩臂的 KataGo 抽取。
一般 KataGo（kata1-b18c384nbt-s9996604416，maxVisits 1，日本規則），對象＝SET token 的 174,180 局 Train
（hslse_20261114/games.parquet 順序＝train_tokens 列順序）。讓子與貼目處理：
  HD0：貼 6.5；HD1：不貼、和棋白勝（komi 0.5）；HD≥2：同 0.5，依星位表補黑子（initialStones），並把棋譜 B/W 標記對調（白先）。
  標註玩家的實際顏色：HD≤1＝color 欄；HD≥2 依 --hd2-lab（real＝color 欄已是實際顏色；tag＝color 欄跟著原標記，需一起對調）。
每局一個查詢：analyzeTurns＝{終局 T} ∪ {t, t+1：t 為整局第 11 手以後〔全局手序 t≥10〕標註方的落子，依局鍵固定亂數取 12 手}。
R（3）：終局標註方勝率、領先目數（截 ±30）、最後一手是否為標註方。
W（7；取手＝整局第 11 手以後〔全局手序 ≥10〕中標註方的手，依局鍵固定亂數取 12 手）：落子後標註方勝率平均（下一手勝率）、勝率損失正部平均與 90 分位、目損（截 0～40）平均、目損 >2／>5 比例、落子前 |領先| 平均（截 30）。
輸出：exp/t2/analysis/kwr_20261117/kwr_train.parquet，每局一列（game＝games.parquet 列號、hd，以及上述 R 3 欄、W 7 欄與取到的手數 n_pick）。
用法（repo 根目錄）：python exp/t2/analysis/kwr_20261117/extract.py --hd2-lab real|tag [--limit N] [--katago-dir /mnt/aicup/katago --threads 48]"""
import csv, json, re, sys, time, zlib
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path.cwd()))
from src.t2_strength import r2_11_humansl as H

csv.field_size_limit(1 << 30)
arg = lambda k, d: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d
HD2LAB = arg("--hd2-lab", "")
assert HD2LAB in ("real", "tag"), "--hd2-lab real|tag 必填"
LIMIT = int(arg("--limit", "0"))
OUT = Path("exp/t2/analysis/kwr_20261117")
MODEL = Path("exp/t2/katago/general/kata1-b18c384nbt-s9996604416-d4316597426.bin.gz")
MODEL_SHA = "9d7a6afed8ff5b74894727e156f04f0cd36060a24824892008fbb6e0cba51f1d"
STONES = {2: "pd dp", 3: "pd dp dd", 4: "pd dp dd pp", 5: "pd dp dd pp jj", 6: "pd dp dd pp dj pj",
          7: "pd dp dd pp dj pj jj", 8: "pd dp dd pp dj pj jd jp", 9: "pd dp dd pp dj pj jd jp jj"}
RHD, RMV = re.compile(r"HD\[(\d+)\]"), re.compile(r";([BW])\[([a-s]{2})?\]")
SW = {"b": "w", "w": "b"}
NPICK, SKIP = 12, 10
COL = "ABCDEFGHJKLMNOPQRST"
gtp = lambda s: "pass" if not s else f"{COL[ord(s[0]) - 97]}{19 - (ord(s[1]) - 97)}"
RF = ["r_win", "r_lead", "r_last"]
WF = ["w_wr_after", "w_wr_loss", "w_wr_loss_q90", "w_score_loss", "w_gt2", "w_gt5", "w_abs_lead"]


def load_games():
    g = pd.read_parquet("exp/t2/analysis/hslse_20261114/games.parquet")
    need = {}
    for i, (s, r) in enumerate(zip(g["source"], g["row"].astype(int))):
        need.setdefault(s, {})[r] = i
    sgf = [None] * len(g)
    for s, rows in need.items():
        with open(f"training_v1.1/{s}", encoding="utf-8", newline="") as fh:
            for j, rec in enumerate(csv.DictReader(fh), start=1):
                if j in rows:
                    sgf[rows[j]] = rec["sgf_content"]
    assert all(x is not None for x in sgf)
    return g, sgf


def build(gi, key, sgf, color):
    hd = int(RHD.search(sgf).group(1)); mv = RMV.findall(sgf)
    tags = [t.lower() for t, _ in mv]
    assert all(tags[i] != tags[i + 1] for i in range(len(tags) - 1)) and (not tags or tags[0] == "b")
    real = [SW[t] for t in tags] if hd >= 2 else tags
    lab = SW[color] if (hd >= 2 and HD2LAB == "tag") else color
    moves = [[c.upper(), gtp(p)] for c, (_, p) in zip(real, mv)]
    init = [["B", gtp(s)] for s in STONES[hd].split()] if hd >= 2 else []
    own = [t for t, (c, (_, p)) in enumerate(zip(real, mv)) if c == lab and p and t >= SKIP]
    rng = np.random.default_rng(zlib.crc32(key.encode()) ^ 20261117)
    pick = sorted(int(t) for t in rng.choice(own, min(NPICK, len(own)), replace=False)) if own else []
    T = len(moves)
    turns = sorted({T} | {t for t in pick} | {t + 1 for t in pick}) if T else []
    meta = {"hd": hd, "lab": lab, "T": T, "pick": pick, "last_lab": float(real[-1] == lab) if T else np.nan}
    q = None if not T else {"id": str(gi), "moves": moves, "initialStones": init, "rules": "japanese", "komi": 6.5 if hd == 0 else 0.5,
                            "boardXSize": 19, "boardYSize": 19, "analyzeTurns": turns, "maxVisits": 1}
    return meta, q


def feats(meta, res):
    lab, T = meta["lab"], meta["T"]
    def v(t):
        wr, lead, cur = res[t]
        s = 1.0 if cur.lower()[0] == lab else -1.0
        return (wr if s > 0 else 1 - wr), s * lead
    out = dict.fromkeys(RF + WF, np.nan); out["n_pick"] = 0
    if T and T in res:
        w, l = v(T); out.update(r_win=w, r_lead=float(np.clip(l, -30, 30)), r_last=meta["last_lab"])
    ok = [t for t in meta["pick"] if t in res and t + 1 in res]
    if ok:
        b = np.array([v(t) for t in ok]); a = np.array([v(t + 1) for t in ok])
        wl = b[:, 0] - a[:, 0]; sl = np.clip(b[:, 1] - a[:, 1], 0, 40)
        out.update(w_wr_after=a[:, 0].mean(), w_wr_loss=np.maximum(wl, 0).mean(), w_wr_loss_q90=float(np.quantile(np.maximum(wl, 0), 0.9)),
                   w_score_loss=sl.mean(), w_gt2=(sl > 2).mean(), w_gt5=(sl > 5).mean(), w_abs_lead=np.clip(np.abs(b[:, 1]), 0, 30).mean(), n_pick=len(ok))
    return out


def main():
    run = H.load_config(Path("configs/experiments/R2-11-extract-all.yaml"))
    kg = dict(run["katago"], **({"dir": arg("--katago-dir", "")} if arg("--katago-dir", "") else {}))      # H200：/mnt/aicup/katago
    kg["binary"] = str(Path(kg["dir"]) / kg["binary"])
    assert H.file_sha256(Path(kg["binary"])) == kg["binary_sha256"] and H.file_sha256(MODEL) == MODEL_SHA
    g, sgf = load_games()
    n = LIMIT or len(g)
    metas, queries = [], []
    for gi in range(n):
        key = f"{g['source'][gi]}:{int(g['row'][gi])}"
        m, q = build(gi, key, sgf[gi], g["color"][gi].strip().lower()); metas.append(m)
        if q:
            queries.append(q)
    print(json.dumps({"games": n, "queries": len(queries), "evals": sum(len(q["analyzeTurns"]) for q in queries), "hd2_lab": HD2LAB}), flush=True)
    wd = OUT / "kg"; wd.mkdir(parents=True, exist_ok=True)
    (wd / "analysis.cfg").write_text(H.analysis_config(dict(kg, analysis_threads=int(arg("--threads", "64")), nn_max_batch_size=64, fp16=True), wd), encoding="utf-8")
    eng = H.Engine([kg["binary"], "analysis", "-config", str(wd / "analysis.cfg"), "-model", str(MODEL)], wd / "stderr.log", 200)
    res, t0, cnt, err = {}, time.time(), 0, 0
    try:
        for d in eng.run(queries):
            if "error" in d:
                err += 1; continue
            ri = d["rootInfo"]; res.setdefault(int(d["id"]), {})[int(d["turnNumber"])] = (ri["winrate"], ri["scoreLead"], ri["currentPlayer"])
            cnt += 1
            if cnt % 200000 == 0:
                print(json.dumps({"evals": cnt, "per_s": round(cnt / (time.time() - t0), 1)}), flush=True)
    finally:
        eng.close()
    rows = [{"game": gi, "hd": m["hd"], **feats(m, res.get(gi, {}))} for gi, m in enumerate(metas)]
    df = pd.DataFrame(rows); tag = f"_lim{n}" if LIMIT else ""
    df.to_parquet(OUT / f"kwr_train{tag}.parquet", index=False)
    print(json.dumps({"ok": len(df), "errors": err, "r_valid": int(df["r_win"].notna().sum()), "w_valid": int(df["w_wr_after"].notna().sum()),
                      "seconds": round(time.time() - t0, 1)}), flush=True)


if __name__ == "__main__":
    main()
