"""R2-11/step-324。
MiniZero 主幹（r2_04_se.SENet 20×256，從頭訓練、不載 HumanSL 權重）＋SE 多等級排序損失；2×2 臂：
  輸入 M18＝MiniZero 18 層（r2_04_se.score_state，同 SE9m）｜M41＝HumanSL 的 22 層盤面特徵＋19 維全域特徵（廣播成平面）
  蒸餾 無｜D＝另加 λ·MSE(1×1 conv(學生主幹輸出), 標準化的 HumanSL 預訓練主幹 trunkfinal)，λ＝1；HumanSL 凍結、metadata 固定 KGS 1d（同 HSL-SE）
盤面＝HSL-SE（step-194）同一批：Train 第 3 批 174,180 局、每局固定 16 個目標方落子後局面（/mnt/aicup/hslse 快取）；M18 另建對齊的 18 層快取並逐位元核對棋子層。
取樣同 HSL-SE（先均勻抽玩家再抽局；每組 10 級各 1 盤、每盤 7 局面平均），每步 G 組（預設 8＝SE 配方）；每個局面隨機 D4 對稱（學生與 HumanSL 輸入同一對稱）。
優化＝SE 配方 SGD lr 0.01、動量 0.9、wd 1e-4，500 步暖身、bf16、梯度裁切 5（防爆）；每 1,000 步 dev（訓練側玩家 10%，同 HSL-SE 的 dev 玩家）排序損失，patience 5，上限 30,000 步。
打分＝TTA 8 平均。修訂（任何結果之前）：M59（ACT-8b1759e36ffc4c32）；M59C／M59CW／M59CWH1（ACT-2d56436ac4e74d9b：貼目修正、訓練刪讓子≥2、勝負 4 層、讓先局微調的讓子模型）；M59CWT（ACT-74dc8ac0712d4669：＋手數、整局手數、逐手勝率軌跡 T）；M59CWTH1（修訂七）；M59CWTJ／M59CWTJH1（修訂八 ACT-cddabeee151c4328：目標方＋對手一起訓練）。子指令：prep18｜prepk｜prepm｜prepo（對手局面）｜prepe --side own|opp（評估集）｜train --arm <ARMS 之一> --half <A|B|all>｜score --arm --model <A|B|all> --who <A|B|all> [--side opp]｜gate
用法（H200 容器、repo 根目錄 /mnt/aicup/repo）：python exp/t2/analysis/mzse_20261120/mzse.py <子指令> …"""
import csv, importlib.util, json, math, os, sys, time, zlib
from pathlib import Path
import numpy as np, pandas as pd, torch
import torch.nn as nn
ROOT = Path(__file__).resolve().parents[4]; D = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
_s = importlib.util.spec_from_file_location("hslse", ROOT / "exp/t2/analysis/hslse_20261114/hslse.py"); H = importlib.util.module_from_spec(_s); _s.loader.exec_module(H)
from src.t2_strength import r2_04_se as SE                                           # noqa: E402
CACHE = H.CACHE; OUT = Path(os.environ.get("MZSE_OUT", "/mnt/aicup/mzse")); OUT.mkdir(parents=True, exist_ok=True)
NPOS, P_PER, LEVELS = 16, 7, 10; G = int(os.environ.get("MZSE_G", "8")); B18 = (18 * 361 + 7) // 8
KCACHE = Path(os.environ.get("MZSE_KCACHE", "/mnt/aicup/hslse_k"))                 # step-253 K：依 HD 貼目（HD0 6.5、其餘 0.5）的 HumanSL 快取
# m18＝MiniZero 18 層｜komi＝貼目層＋改用 KCACHE｜kg＝KataGo 22＋19｜w＝勝負 4 層｜t＝手數 6＋整局手數 1＋T 23｜d＝蒸餾｜nohd2＝訓練排除讓子≥2｜h1＝只用讓先局（init 起點微調）
ARMS = {"M18": dict(m18=1), "M18D": dict(m18=1, d=1), "M41": dict(kg=1), "M41D": dict(kg=1, d=1),
        "M59": dict(m18=1, kg=1),
        "M59C": dict(m18=1, komi=1, kg=1, nohd2=1), "M59CW": dict(m18=1, komi=1, kg=1, nohd2=1, w=1),   # ACT-2d56436ac4e74d9b：貼目修正、刪讓子≥2、勝負
        "M59CWH1": dict(m18=1, komi=1, kg=1, nohd2=1, w=1, h1=1, init="M59CW"),           # 讓子模型：M59CW 起點、只用讓先局微調
        "M59CWT": dict(m18=1, komi=1, kg=1, nohd2=1, w=1, t=1),                          # ACT-74dc8ac0712d4669：＋手數 6＋整局手數 1＋逐手勝率軌跡 T 23
        "M59CWTH1": dict(m18=1, komi=1, kg=1, nohd2=1, w=1, t=1, h1=1, init="M59CWT"),  # 修訂七：全部加在一起的讓子模型（M59CWT 起點、只用讓先局微調）
        "M59CWTJ": dict(m18=1, komi=1, kg=1, nohd2=1, w=1, t=1, j=1),                    # 修訂八：目標方＋對手局面一起訓練（＋走子方標記層）
        "M59CWTJH1": dict(m18=1, komi=1, kg=1, nohd2=1, w=1, t=1, j=1, h1=1, init="M59CWTJ"),   # 修訂八：一起訓練版的讓子模型
        "M59CWTS": dict(m18=1, komi=1, kg=1, nohd2=1, w=1, t=1, s=1),                    # 修訂十二：＋HumanSL 整局統計 20 層（token 第 29～48 欄）
        "M59CWTJS": dict(m18=1, komi=1, kg=1, nohd2=1, w=1, t=1, j=1, s=1),              # 修訂十二：一起訓練版＋HumanSL 整局統計
        "M59CWTSR": dict(m18=1, komi=1, kg=1, nohd2=1, w=1, t=1, s=1, r=1),              # 修訂十三：＋對手檢索 34 層（折內隔離 R 22＋OO 12）
        "M59CWTJSR": dict(m18=1, komi=1, kg=1, nohd2=1, w=1, t=1, j=1, s=1, r=1),        # 修訂十三：一起訓練版＋HumanSL 整局統計＋對手檢索
        "M59CWTSH1": dict(m18=1, komi=1, kg=1, nohd2=1, w=1, t=1, s=1, h1=1, init="M59CWTS"),            # 修訂十四：S 類臂的讓子模型
        "M59CWTJSH1": dict(m18=1, komi=1, kg=1, nohd2=1, w=1, t=1, j=1, s=1, h1=1, init="M59CWTJS"),
        "M59CWTSRH1": dict(m18=1, komi=1, kg=1, nohd2=1, w=1, t=1, s=1, r=1, h1=1, init="M59CWTSR"),
        "M59CWTJSRH1": dict(m18=1, komi=1, kg=1, nohd2=1, w=1, t=1, j=1, s=1, r=1, h1=1, init="M59CWTJSR"),
        "M59CWTSRK": dict(m18=1, komi=1, kg=1, nohd2=1, w=1, t=1, s=1, r=1, k7=1),    # 改良：同人多局取樣（每級同一玩家 7 局各 1 局面，每步局面數不變）
        "M59CWTSRP": dict(m18=1, komi=1, kg=1, nohd2=1, w=1, t=1, s=1, r=1, pol=1),   # 改良：恢復 policy 輔助損失（對手方局面→目標方實際落點，同原 SE 語義；每步 280 局面，權重 1）
        "M59CWTSRM": dict(m18=1, komi=1, kg=1, nohd2=1, w=1, t=1, s=1, r=1, mq=1)}    # 改良：每手落子品質 25 層（prep_mq.py；b3 原資料限定）
for _b in ("M59C", "M59CW", "M59CWT", "M59CWTJ", "M59CWTS", "M59CWTJS", "M59CWTSR", "M59CWTJSR"):                                    # step-325（ACT-65e7384d79a945d5）：評分規則版微調，特徵同主模型
    ARMS[_b + "Q"] = {k: v for k, v in ARMS[_b].items() if k not in ("h1", "init")}
CIN = {k: 18 * a.get("m18", 0) + a.get("komi", 0) + 41 * a.get("kg", 0) + 4 * a.get("w", 0) + 30 * a.get("t", 0) + a.get("j", 0) + 20 * a.get("s", 0) + 34 * a.get("r", 0) + 25 * a.get("mq", 0) for k, a in ARMS.items()}
LAMBDA, LR, WARM, CLIP, PATIENCE = 1.0, 0.01, 500, 5.0, 5
EVERY, MAXSTEP = int(os.environ.get("MZSE_EVERY", "1000")), int(os.environ.get("MZSE_MAXSTEP", "30000"))   # 環境變數只供冒煙測試（另設 MZSE_OUT）；正式＝1,000／30,000
arg = H.arg; csv.field_size_limit(1 << 30)


# ---------- 18 層快取（與 HSL-SE 快取逐局面對齊） ----------
def _f18(args):
    from src.common.sgf_parser import parse_sgf
    sgf, color, key, n = args
    r = parse_sgf(sgf); mv = [(m.color, m.point) for m in r.game.moves]
    cand = [t for t, (c, p) in enumerate(mv) if c == color and p is not None]
    rng = np.random.default_rng(zlib.crc32(key.encode()) ^ 20261114)                 # 同 hslse.featurize 的抽樣
    want = sorted(rng.choice(cand, min(NPOS, len(cand)), replace=False).tolist())[:n]  # hslse 遇非法手即停：只取快取中已有的前 n 個
    st = np.asarray(SE.replay(r.game).states, dtype=np.int8)
    return np.stack([np.packbits(SE.score_state(st, t + 1, color).reshape(-1)) for t in want])  # 全局第 t 手（0 起）之後＝states[t+1]


def _fmv(args):                                                                       # 修訂三：同 _f18 的抽樣，回傳各局面「已下手數」（＝t+1）與整局手數
    from src.common.sgf_parser import parse_sgf
    sgf, color, key, n = args
    r = parse_sgf(sgf); mv = [(m.color, m.point) for m in r.game.moves]
    cand = [t for t, (c, p) in enumerate(mv) if c == color and p is not None]
    rng = np.random.default_rng(zlib.crc32(key.encode()) ^ 20261114)
    want = sorted(rng.choice(cand, min(NPOS, len(cand)), replace=False).tolist())[:n]
    return [t + 1 for t in want], len(mv)


def prepm():
    from src.common.parallel import parallel_map
    meta = pd.read_parquet(H.D / "games.parquet"); _, _, game = H.load_cache(); t0 = time.time()
    cnt = np.bincount(game, minlength=len(meta)); start = np.concatenate([[0], np.cumsum(cnt)[:-1]])
    want = {}
    for i, (s, r) in enumerate(zip(meta["source"], meta["row"])):
        want.setdefault(s, {})[int(r)] = i
    sgf = [None] * len(meta)
    for s, rows in want.items():
        with open(ROOT / "training" / s, encoding="utf-8-sig", newline="") as fh:
            for j, raw in enumerate(csv.DictReader(fh), start=1):
                if j in rows:
                    sgf[rows[j]] = raw["sgf_content"]
    idx = np.flatnonzero(cnt > 0)
    res = parallel_map(_fmv, [(sgf[i], meta["color"][i], f"{meta['source'][i]}:{meta['row'][i]}", int(cnt[i])) for i in idx], workers=int(arg("--workers", "14")), chunksize=64)
    mvp = np.zeros(len(game), np.int16); glen = np.zeros(len(meta), np.int16)
    for i, (ts, L) in zip(idx, res):
        assert len(ts) == cnt[i], f"局 {i} 局面數不同"; mvp[start[i]:start[i] + cnt[i]] = ts; glen[i] = L
    assert (mvp >= 1).all() and (mvp <= glen[game]).all(), "局面手數超過整局手數"
    np.savez(OUT / "movenum.npz", mv=mvp, glen=glen); print("手數", mvp.min(), mvp.max(), "整局", int(glen[idx].min()), int(glen[idx].max()), round(time.time() - t0), "秒", flush=True)


OPP = OUT / "opp"                                                                       # 修訂四：對手方局面快取（修正貼目的 KataGo 特徵＋18 層＋手數）


def _fo(args):
    from src.common.sgf_parser import parse_sgf
    sgf, tcolor, key, komi = args
    oc = "w" if tcolor == "b" else "b"; r = H.featurize((sgf, oc, key + ":opp", komi))   # 對手落子後局面（輪到目標方）
    if r is None:
        return None
    bins, globs = r; n = len(bins); g = parse_sgf(sgf).game; mv = [(m.color, m.point) for m in g.moves]
    cand = [t for t, (c, p) in enumerate(mv) if c == oc and p is not None]
    rng = np.random.default_rng(zlib.crc32((key + ":opp").encode()) ^ 20261114); want = sorted(rng.choice(cand, min(NPOS, len(cand)), replace=False).tolist())[:n]
    st = np.asarray(SE.replay(g).states, dtype=np.int8)
    p18 = np.stack([np.packbits(SE.score_state(st, t + 1, oc).reshape(-1)) for t in want])
    return bins, globs, p18, np.array([t + 1 for t in want], np.int16)


def prepo():
    from src.common.parallel import parallel_map
    meta = pd.read_parquet(H.D / "games.parquet"); OPP.mkdir(exist_ok=True); t0 = time.time()
    hd = pd.read_parquet(ROOT / "exp/t2/analysis/kwr_20261117/kwr_train.parquet")["hd"].to_numpy()
    want = {}
    for i, (s_, r_) in enumerate(zip(meta["source"], meta["row"])):
        want.setdefault(s_, {})[int(r_)] = i
    sgf = [None] * len(meta)
    for s_, rows in want.items():
        with open(ROOT / "training" / s_, encoding="utf-8-sig", newline="") as fh:
            for j, raw in enumerate(csv.DictReader(fh), start=1):
                if j in rows:
                    sgf[rows[j]] = raw["sgf_content"]
    CH = 20000; lim = int(arg("--limit", "0")) or len(meta)
    for c0 in range(0, lim, CH):
        out = OPP / f"cache_{c0 // CH:03d}.npz"
        if out.is_file():
            continue
        idx = range(c0, min(c0 + CH, lim))
        res = parallel_map(_fo, [(sgf[i], meta["color"][i], f"{meta['source'][i]}:{meta['row'][i]}", 6.5 if hd[i] == 0 else 0.5) for i in idx], workers=int(arg("--workers", "10")), chunksize=16)
        B, Gl, P18, MV, gi = [], [], [], [], []
        for i, r in zip(idx, res):
            if r:
                B.append(r[0]); Gl.append(r[1]); P18.append(r[2]); MV.append(r[3]); gi.append(np.full(len(r[0]), i, np.int32))
        B, P18 = np.concatenate(B), np.concatenate(P18)
        kb = np.unpackbits(B, axis=1)[:, :22 * 361].reshape(-1, 22, 361); mb = np.unpackbits(P18, axis=1)[:, :18 * 361].reshape(-1, 18, 361)
        bad = int((kb[:, 1] != mb[:, 0]).any(1).sum() + (kb[:, 2] != mb[:, 1]).any(1).sum()); assert bad == 0, f"{out.name}：{bad} 個局面棋子層不一致"
        np.savez(out.with_suffix(".tmp.npz"), bins=B, globs=np.concatenate(Gl), p18=P18, mv=np.concatenate(MV), game=np.concatenate(gi)); out.with_suffix(".tmp.npz").rename(out)
        print("對手快取", out.name, len(B), "局面（棋子層一致）", round(time.time() - t0), "秒", flush=True)
    if lim == len(meta):
        n = sum(len(np.load(f)["game"]) for f in sorted(OPP.glob("cache_*.npz"))); (OPP / "ready").write_text(str(n)); print("對手快取完成", n, "局面", flush=True)


EVD = OUT / "eval"                                                                     # own／opp）


def _fe(args):                                                                        # 評估局：目標方或對手方 16 個落子後局面（修正貼目 KataGo＋18 層＋手數）
    from src.common.sgf_parser import parse_sgf
    sgf, tcolor, key, komi, side = args
    c = tcolor if side == "own" else ("w" if tcolor == "b" else "b"); k2 = key if side == "own" else key + ":opp"
    r = H.featurize((sgf, c, k2, komi))
    if r is None:
        return None
    bins, globs = r; n = len(bins); g = parse_sgf(sgf).game; mv = [(m.color, m.point) for m in g.moves]
    cand = [t for t, (cc, pp) in enumerate(mv) if cc == c and pp is not None]
    rng = np.random.default_rng(zlib.crc32(k2.encode()) ^ 20261114); want = sorted(rng.choice(cand, min(NPOS, len(cand)), replace=False).tolist())[:n]
    st = np.asarray(SE.replay(g).states, dtype=np.int8)
    return bins, globs, np.stack([np.packbits(SE.score_state(st, t + 1, c).reshape(-1)) for t in want]), np.array([t + 1 for t in want], np.int16), len(mv)


def prepe():
    import re
    from src.common.parallel import parallel_map
    z = np.load(ROOT / "exp/t2/analysis/allp_20261119/seq_rows.npz", allow_pickle=True); part, src, row, color, sgft = z["part"], z["src"], z["row"], z["color"], z["sgf_t"]
    n = len(part); sgf = [None] * n; need = {}
    for i in range(n):
        if part[i] == "t":
            sgf[i] = sgft[i]
        else:
            need.setdefault(str(src[i]), {}).setdefault(int(row[i]), []).append(i)
    for s_, rows in need.items():
        with open(ROOT / "training_v1.1" / s_, encoding="utf-8-sig", newline="") as fh:
            for j, raw in enumerate(csv.DictReader(fh), start=1):
                for i in rows.get(j, ()):
                    sgf[i] = raw["sgf_content"]; assert raw["color"].strip().lower() == color[i]
    assert all(x for x in sgf)
    hd = np.array([int(m.group(1)) if (m := re.search(r"HD\[(\d+)\]", x)) else 0 for x in sgf])
    kw = pd.read_parquet(ROOT / "exp/t2/analysis/kwr_20261117/kwr_eval.parquet"); assert (kw["part"].to_numpy() == part).all() and (kw["hd"].to_numpy() == hd).all(), "評估列序或 HD 與 kwr_eval 不一致"
    side = arg("--side", "own"); d = EVD / side; d.mkdir(parents=True, exist_ok=True); t0 = time.time(); CH = 20000
    for c0 in range(0, n, CH):
        out = d / f"cache_{c0 // CH:03d}.npz"
        if out.is_file():
            continue
        idx = range(c0, min(c0 + CH, n))
        res = parallel_map(_fe, [(sgf[i], str(color[i]), f"{part[i]}:{i}", 6.5 if hd[i] == 0 else 0.5, side) for i in idx], workers=int(arg("--workers", "12")), chunksize=16)
        B, Gl, P18, MV, gi, GL = [], [], [], [], [], np.zeros(len(idx), np.int16)
        for j, (i, r) in enumerate(zip(idx, res)):
            if r:
                B.append(r[0]); Gl.append(r[1]); P18.append(r[2]); MV.append(r[3]); gi.append(np.full(len(r[0]), i, np.int32)); GL[j] = r[4]
        B, P18 = np.concatenate(B), np.concatenate(P18)
        kb = np.unpackbits(B, axis=1)[:, :22 * 361].reshape(-1, 22, 361); mb = np.unpackbits(P18, axis=1)[:, :18 * 361].reshape(-1, 18, 361)
        bad = int((kb[:, 1] != mb[:, 0]).any(1).sum() + (kb[:, 2] != mb[:, 1]).any(1).sum()); assert bad == 0, f"{out.name}：{bad} 個局面棋子層不一致"
        np.savez(out.with_suffix(".tmp.npz"), bins=B, globs=np.concatenate(Gl), p18=P18, mv=np.concatenate(MV), game=np.concatenate(gi), glen=GL, rows=np.array(idx)); out.with_suffix(".tmp.npz").rename(out)
        print("評估快取", side, out.name, len(B), "局面（棋子層一致）", round(time.time() - t0), "秒", flush=True)
    np.save(EVD / "hd.npy", hd); (d / "ready").write_text(str(n)); print("評估快取完成", side, flush=True)


FULL = OUT / "full"


def prepx_table():
    """擴大資料棋局表 games_full.parquet：source,row,color,player,level,part,hd,sgf（v1.1 棋譜，手順與 v1.0 逐字相同）；只留 HD≤1。"""
    import re
    from tools.dataset_audit import load_partition, read_partition_games, resolve_inputs
    files = resolve_inputs(["training"]); rows = []
    for part in ("train", "pilot", "holdout"):
        _, wanted, _ = load_partition(Path("data/splits/r2"), task="r2", data_kind="real", partition=part, files=files)
        recs, _ = read_partition_games(files, wanted, game_key=False)
        rows += [(r["source"], int(r["row"]), r["color"].strip().lower(), r["player_id"], SE.RANK_TO_ID[r["rank"]], part) for r in recs]
    g = pd.DataFrame(rows, columns=["source", "row", "color", "player", "level", "part"]); sg = {}
    need = {}
    for i, (s_, r_) in enumerate(zip(g["source"], g["row"])):
        need.setdefault(s_, {})[int(r_)] = i
    sgf = [None] * len(g)
    for s_, rr in need.items():
        with open(ROOT / "training_v1.1" / s_, encoding="utf-8-sig", newline="") as fh:
            for j, raw in enumerate(csv.DictReader(fh), start=1):
                if j in rr:
                    sgf[rr[j]] = raw["sgf_content"]; assert raw["color"].strip().lower() == g["color"][rr[j]]
    assert all(x for x in sgf)
    g["hd"] = [int(m.group(1)) if (m := re.search(r"HD\[(\d+)\]", x)) else 0 for x in sgf]; g["sgf"] = sgf
    print("全部局", len(g), "各切分", g["part"].value_counts().to_dict(), "HD≥2", int((g["hd"] >= 2).sum()), flush=True)
    g = g[g["hd"] <= 1].reset_index(drop=True); FULL.mkdir(exist_ok=True); g.to_parquet(FULL / "games_full.parquet", index=False)
    print("HD≤1 局", len(g), "玩家", g["player"].nunique(), "各級", g["level"].value_counts().sort_index().tolist(), flush=True)


def prepx():
    """擴大資料特徵快取：--side own|opp --shard k/K（以 20,000 局為一塊，第 i 塊由 i % K == k 的程序處理；可多機並行、可中斷重跑）。"""
    from src.common.parallel import parallel_map
    g = pd.read_parquet(FULL / "games_full.parquet"); side = arg("--side", "own"); k, K = map(int, arg("--shard", "0/1").split("/"))
    d = FULL / side; d.mkdir(parents=True, exist_ok=True); t0 = time.time(); CH = 20000; n = len(g)
    sgf, color, src, row, hd = g["sgf"].to_numpy(), g["color"].to_numpy(), g["source"].to_numpy(), g["row"].to_numpy(), g["hd"].to_numpy()
    for ci, c0 in enumerate(range(0, n, CH)):
        out = d / f"cache_{ci:03d}.npz"
        if ci % K != k or out.is_file():
            continue
        idx = range(c0, min(c0 + CH, n))
        res = parallel_map(_fe, [(sgf[i], str(color[i]), f"{src[i]}:{row[i]}", 6.5 if hd[i] == 0 else 0.5, side) for i in idx], workers=int(arg("--workers", "12")), chunksize=16)
        B, Gl, P18, MV, gi, GL = [], [], [], [], [], np.zeros(len(idx), np.int16)
        for j, (i, r) in enumerate(zip(idx, res)):
            if r:
                B.append(r[0]); Gl.append(r[1]); P18.append(r[2]); MV.append(r[3]); gi.append(np.full(len(r[0]), i, np.int32)); GL[j] = r[4]
        B, P18 = np.concatenate(B), np.concatenate(P18)
        kb = np.unpackbits(B, axis=1)[:, :22 * 361].reshape(-1, 22, 361); mb = np.unpackbits(P18, axis=1)[:, :18 * 361].reshape(-1, 18, 361)
        bad = int((kb[:, 1] != mb[:, 0]).any(1).sum() + (kb[:, 2] != mb[:, 1]).any(1).sum()); assert bad == 0, f"{out.name}：{bad} 個局面棋子層不一致"
        np.savez(out.with_suffix(".tmp.npz"), bins=B, globs=np.concatenate(Gl), p18=P18, mv=np.concatenate(MV), game=np.concatenate(gi), glen=GL, rows=np.array(idx)); out.with_suffix(".tmp.npz").rename(out)
        print("擴大快取", side, out.name, len(B), "局面（棋子層一致）", round(time.time() - t0), "秒", flush=True)
    nch = (n + CH - 1) // CH
    if all((d / f"cache_{i:03d}.npz").is_file() for i in range(nch)):
        (d / "ready").write_text(str(nch)); print("擴大快取完成", side, nch, "塊", flush=True)


def prep18():
    from src.common.parallel import parallel_map
    meta = pd.read_parquet(H.D / "games.parquet"); bins, globs, game = H.load_cache(); t0 = time.time()
    assert (np.diff(game) >= 0).all(), "HSL-SE 快取不是依局序排列"
    cnt = np.bincount(game, minlength=len(meta)); start = np.concatenate([[0], np.cumsum(cnt)[:-1]])
    want = {}
    for i, (s, r) in enumerate(zip(meta["source"], meta["row"])):
        want.setdefault(s, {})[int(r)] = i
    sgf = [None] * len(meta)
    for s, rows in want.items():
        with open(ROOT / "training" / s, encoding="utf-8-sig", newline="") as fh:
            for j, raw in enumerate(csv.DictReader(fh), start=1):
                if j in rows:
                    sgf[rows[j]] = raw["sgf_content"]
    idx = np.flatnonzero(cnt > 0)
    res = parallel_map(_f18, [(sgf[i], meta["color"][i], f"{meta['source'][i]}:{meta['row'][i]}", int(cnt[i])) for i in idx], workers=int(arg("--workers", "14")), chunksize=64)
    out = np.zeros((len(game), B18), np.uint8)
    for i, r in zip(idx, res):
        assert len(r) == cnt[i], f"局 {i} 局面數不同"; out[start[i]:start[i] + cnt[i]] = r
    bad = 0                                                                            # 核對：KataGo 第 1／2 層（輪到方／另一方棋子）＝MiniZero 第 0／1 層（最新盤面）
    for c0 in range(0, len(game), 200000):
        kb = np.unpackbits(bins[c0:c0 + 200000], axis=1)[:, :22 * 361].reshape(-1, 22, 361); mb = np.unpackbits(out[c0:c0 + 200000], axis=1)[:, :18 * 361].reshape(-1, 18, 361)
        bad += int((kb[:, 1] != mb[:, 0]).any(1).sum() + (kb[:, 2] != mb[:, 1]).any(1).sum())
    assert bad == 0, f"{bad} 個局面的棋子層與 HSL-SE 快取不一致"
    np.save(OUT / "cache18.npy", out); print("18 層快取", out.shape, "棋子層與 HSL-SE 快取逐位元一致", round(time.time() - t0), "秒", flush=True)


# ---------- 模型 ----------
class Student(nn.Module):
    def __init__(self, cin, distill):
        super().__init__(); self.net = SE.SENet(256, 20, 1, in_channels=cin); self.ad = nn.Conv2d(256, 384, 1) if distill else None

    def forward(self, x):
        h = self.net.trunk(x); return self.net.score_head(h), (self.ad(h) if self.ad is not None else None)


class Teacher:
    def __init__(self, dev):
        import hslpt as P
        self.P = P; self.body = P.load(dev).eval(); [q.requires_grad_(False) for q in self.body.parameters()]
        self.meta = {pl: torch.tensor(P.profile("1d").get_metadata_row(nextPlayer=pl, boardArea=361), dtype=torch.float32, device=dev) for pl in (P.Board.BLACK, P.Board.WHITE)}

    @torch.no_grad()
    def __call__(self, bins, globs, plb):
        meta = torch.where(plb[:, None], self.meta[self.P.Board.BLACK][None], self.meta[self.P.Board.WHITE][None])
        eo = self.P.ExtraOutputs(["trunkfinal"]); self.body(bins, globs, input_meta=meta, extra_outputs=eo); return eo.returned["trunkfinal"].float()


def sym(x, k):                                                                        # x (N,C,19,19)，k (N,) ∈ 0..7：旋轉 k mod 4 次、k≥4 再左右翻
    out = torch.empty_like(x)
    for j in range(8):
        m = k == j
        if m.any():
            y = torch.rot90(x[m], j % 4, (2, 3)); out[m] = y.flip(3) if j >= 4 else y
    return out


def load_dir(d):
    fs = sorted(d.glob("cache_*.npz")); B, Gl, gi = [], [], []
    for f in fs:
        z = np.load(f); B.append(z["bins"]); Gl.append(z["globs"]); gi.append(z["game"])
    return np.concatenate(B), np.concatenate(Gl), np.concatenate(gi)


def prepk():
    """修訂二：核對修正貼目的快取（KCACHE）與 HSL-SE 快取同局面——game 序列相同、22 層盤面逐位元相同；全域特徵只在 HD≠0 局不同 → prepk.json。"""
    b0, g0, i0 = H.load_cache(); b1, g1, i1 = load_dir(KCACHE)
    hd = pd.read_parquet(ROOT / "exp/t2/analysis/kwr_20261117/kwr_train.parquet")["hd"].to_numpy()
    r = {"n0": int(len(i0)), "n1": int(len(i1)), "game_equal": bool(len(i0) == len(i1) and np.array_equal(i0, i1))}
    if r["game_equal"]:
        r["bins_equal"] = bool(np.array_equal(b0, b1)); dg = (g0 != g1).any(1); r["globs_diff_cols"] = np.flatnonzero((g0 != g1).any(0)).tolist()
        r["globs_diff_positions_hd0"] = int(dg[hd[i0] == 0].sum()); r["globs_diff_positions_hd1plus"] = int(dg[hd[i0] != 0].sum()); r["positions_hd1plus"] = int((hd[i0] != 0).sum())
    r["ok"] = bool(r["game_equal"] and r.get("bins_equal") and r.get("globs_diff_positions_hd0") == 0)
    (OUT / "prepk.json").write_text(json.dumps(r, ensure_ascii=False, indent=1)); print(json.dumps(r, ensure_ascii=False), flush=True)
    assert r["ok"], "修正貼目快取與 HSL-SE 快取不對齊"


_TB = None
_SB = None


def s_stats():                                                                        # 修訂十二：HumanSL 整局統計 20 欄（自己 9、對手 9、log n_own、log n_opp）以 b3 平均／SD 標準化
    global _SB
    if _SB is None:
        S_ = np.load(ROOT / "exp/t2/analysis/traj_20261119/iso_traj_T.npz")["X0"][:, 29:49].astype(np.float64); _SB = (S_.mean(0), S_.std(0) + 1e-9)
    return _SB


_RB = None


def r_feats(R_):                                                                      # 修訂十三：對手檢索 34 欄（R 22＋OO 12）以 b3 隔離版平均／SD 標準化；兩方局面同值（目標方視角，揭露）
    global _RB
    if _RB is None:
        B_ = np.load(OUT / "ret_b3.npy").astype(np.float64); _RB = (B_.mean(0), B_.std(0) + 1e-9)
    return ((R_.astype(np.float64) - _RB[0]) / _RB[1]).astype(np.float32)


def s_feats(S_, side):                                                                # 對手局面：自己／對手兩組互換（走子方視角）
    S_ = S_.astype(np.float64)
    if side == "opp":
        S_ = np.concatenate([S_[:, 9:18], S_[:, 0:9], S_[:, 19:20], S_[:, 18:19]], 1)
    mu, sd = s_stats(); return ((S_ - mu) / sd).astype(np.float32)


def t_stats():                                                                        # T 23 欄的標準化一律用原 174,180 局（b3）的平均／SD（訓練、擴大、評估一致）
    global _TB
    if _TB is None:
        T = np.load(ROOT / "exp/t2/analysis/traj_20261119/iso_traj_T.npz")["X0"][:, 65:88].astype(np.float64); _TB = (T.mean(0), T.std(0) + 1e-9)
    return _TB


class Data:
    def __init__(self, arm, dev, side="own", uni="b3"):
        self.a = a = ARMS[arm]; self.cin, self.distill = CIN[arm], bool(a.get("d")); self.dev = dev; self.side = side; self.uni = uni
        if uni != "b3":                                                                # ACT-a6f887a227c5487f：full＝擴大訓練資料；eval＝評估集（seq_rows 列序）
            self._init_uni(a, side, uni); return
        self.meta = pd.read_parquet(H.D / "games.parquet")
        if side == "opp":                                                              # 修訂四：對手方局面（輪到目標方）
            assert (OPP / "ready").exists(), "對手快取未完成"
            Z = [np.load(f) for f in sorted(OPP.glob("cache_*.npz"))]
            self.bins, self.globs, self.game = (np.concatenate([z[k] for z in Z]) for k in ("bins", "globs", "game"))
            self.c18, self.mvp_opp = np.concatenate([z["p18"] for z in Z]), np.concatenate([z["mv"] for z in Z]).astype(np.int64)
            if not a.get("komi"):                                                      # 未修正貼目臂：全域第 5 欄換回貼目 6.5 的值（只取決於輪到誰；輪到目標方）
                tw = (self.meta["color"].to_numpy() == "w")[self.game]; self.globs = self.globs.copy(); self.globs[:, 5] = np.where(tw, np.float16(0.375), np.float16(-0.325))
        elif a.get("komi"):
            assert json.loads((OUT / "prepk.json").read_text())["ok"], "prepk 未通過"
            self.bins, self.globs, self.game = load_dir(KCACHE)
        else:
            self.bins, self.globs, self.game = H.load_cache()
        if side != "opp":
            self.c18 = np.load(OUT / "cache18.npy", mmap_mode="r") if a.get("m18") else None
        if self.c18 is not None:
            assert len(self.c18) == len(self.game); self.c18 = np.ascontiguousarray(self.c18)
        self.white = (self.meta["color"].to_numpy() == "w")
        kw = pd.read_parquet(ROOT / "exp/t2/analysis/kwr_20261117/kwr_train.parquet"); assert (kw["game"].to_numpy() == np.arange(len(self.meta))).all()
        self.hd = kw["hd"].to_numpy(); self.komi = (np.where(self.hd == 0, 6.5, 0.5) / 7.5).astype(np.float32)   # 日本規則：互先 6.5；讓先、讓子不貼目、和棋白勝（KataGo 0.5）
        miss = kw["r_win"].isna().to_numpy()
        self.wf = np.nan_to_num(np.stack([kw["r_win"].to_numpy(), kw["r_lead"].to_numpy() / 30, kw["r_last"].to_numpy(), miss.astype(float)], 1)).astype(np.float32)
        if side == "opp":                                                              # 勝負改走子方（對手）視角
            self.wf = np.nan_to_num(np.stack([1 - kw["r_win"].to_numpy(), -kw["r_lead"].to_numpy() / 30, 1 - kw["r_last"].to_numpy(), miss.astype(float)], 1)).astype(np.float32)
        if a.get("t"):                                                                 # 修訂三：手數溫度計 6、整局手數 1、T 23（全部局平均／SD 標準化，不用標籤）
            z = np.load(OUT / "movenum.npz"); self.mvp = self.mvp_opp if side == "opp" else z["mv"].astype(np.int64); assert len(self.mvp) == len(self.game)   # T 23 欄維持目標方視角（無法換視角，揭露）
            gl = np.log(np.clip(z["glen"].astype(np.float64), 1, 320)) / 6
            T = np.load(ROOT / "exp/t2/analysis/traj_20261119/iso_traj_T.npz")["X0"][:, 65:88].astype(np.float64); assert T.shape == (len(self.meta), 23) and np.isfinite(T).all()
            self.tf = np.concatenate([gl[:, None], (T - T.mean(0)) / (T.std(0) + 1e-9)], 1).astype(np.float32)
            self.thr = np.array(SE.MOVE_THRESHOLDS)
        if a.get("s"):
            self.sf = s_feats(np.load(ROOT / "exp/t2/analysis/traj_20261119/iso_traj_T.npz")["X0"][:, 29:49], side); assert len(self.sf) == len(self.meta)
        if a.get("r"):                                                                 # b3：iso_ef_oo3 各局自身折的隔離值（ret_b3.npy）
            self.rf = r_feats(np.load(OUT / "ret_b3.npy")); assert len(self.rf) == len(self.meta)
        if a.get("mq"):                                                                # 每手落子品質（局面級；prep_mq.py）
            self.mqf = np.load(OUT / ("mq_opp.npy" if side == "opp" else "mq_own.npy")); assert len(self.mqf) == len(self.game)

    def _init_uni(self, a, side, uni):
        assert a.get("komi") and a.get("m18") and not a.get("d"), "擴大／評估資料只支援修正貼目的 MiniZero 臂（M59C 系列）"
        assert not a.get("mq"), "每手落子品質只有 b3 原資料"
        if uni == "full":
            self.meta = pd.read_parquet(FULL / "games_full.parquet", columns=["source", "row", "color", "player", "level", "part", "hd"]); d = FULL / side
        else:
            z = np.load(ROOT / "exp/t2/analysis/allp_20261119/seq_rows.npz", allow_pickle=True)
            self.meta = pd.DataFrame({"part": z["part"], "color": z["color"].astype(str), "hd": np.load(EVD / "hd.npy")}); d = EVD / side
        assert (d / "ready").exists(), f"{d} 未完成"
        Z = [np.load(f) for f in sorted(d.glob("cache_*.npz"))]
        self.bins, self.globs, self.game, self.c18 = (np.concatenate([z[k] for z in Z]) for k in ("bins", "globs", "game", "p18"))
        self.mvp = np.concatenate([z["mv"] for z in Z]).astype(np.int64); glen = np.zeros(len(self.meta), np.int64)
        for z in Z:
            glen[z["rows"]] = z["glen"]
        self.white = (self.meta["color"].to_numpy() == "w"); self.hd = self.meta["hd"].to_numpy(); self.komi = (np.where(self.hd == 0, 6.5, 0.5) / 7.5).astype(np.float32)
        kw = pd.read_parquet(FULL / "kwr_full.parquet") if uni == "full" else pd.read_parquet(ROOT / "exp/t2/analysis/kwr_20261117/kwr_eval.parquet")
        assert len(kw) == len(self.meta) and (kw["hd"].to_numpy() == self.hd).all(), "勝負表與棋局表不對齊"
        miss = kw["r_win"].isna().to_numpy(); sg = -1 if side == "opp" else 1
        rw, rl, rlast = kw["r_win"].to_numpy(), kw["r_lead"].to_numpy(), kw["r_last"].to_numpy()
        self.wf = np.nan_to_num(np.stack([(1 - rw) if sg < 0 else rw, sg * rl / 30, (1 - rlast) if sg < 0 else rlast, miss.astype(float)], 1)).astype(np.float32)
        if a.get("t"):
            T = np.load(FULL / "traj_full.npz")["F"] if uni == "full" else np.load(EVD / "traj_eval.npy")
            T = T.astype(np.float64); assert T.shape == (len(self.meta), 23) and np.isfinite(T).all(); mu, sd = t_stats()
            self.tf = np.concatenate([(np.log(np.clip(glen.astype(np.float64), 1, 320)) / 6)[:, None], (T - mu) / sd], 1).astype(np.float32); self.thr = np.array(SE.MOVE_THRESHOLDS)
        if a.get("s"):
            S_ = np.load(FULL / "hsl_full.npz")["S"] if uni == "full" else np.load(EVD / "hsl_eval.npy"); assert S_.shape == (len(self.meta), 20) and np.isfinite(S_).all()
            self.sf = s_feats(S_, side)
        if a.get("r"):
            R_ = np.load(FULL / "ret_full.npz")["R"] if uni == "full" else np.load(EVD / "ret_eval.npy"); assert R_.shape == (len(self.meta), 34) and np.isfinite(R_).all()
            self.rf = r_feats(R_)

    def x(self, pos, k):                                                              # 依臂串接：18 層｜貼目層｜KataGo 22＋19｜勝負 4 層（M18／M41／M59 的輸入與修訂前相同）
        parts = []; a = self.a; gi = self.game[pos]
        if a.get("m18"):
            parts.append(torch.from_numpy(np.unpackbits(self.c18[pos], axis=1)[:, :18 * 361].reshape(-1, 18, 19, 19).astype(np.float32)).to(self.dev))
        if a.get("komi"):
            parts.append(torch.from_numpy(self.komi[gi]).to(self.dev)[:, None, None, None].expand(-1, 1, 19, 19))
        if a.get("kg"):
            b = H.unpack(self.bins[pos], self.dev); g = torch.from_numpy(self.globs[pos].astype(np.float32)).to(self.dev)
            parts += [b, g[:, :, None, None].expand(-1, -1, 19, 19)]
        if a.get("w"):
            parts.append(torch.from_numpy(self.wf[gi]).to(self.dev)[:, :, None, None].expand(-1, -1, 19, 19))
        if a.get("t"):
            mt = (self.mvp[pos][:, None] >= self.thr[None]).astype(np.float32)
            parts.append(torch.from_numpy(np.concatenate([mt, self.tf[gi]], 1)).to(self.dev)[:, :, None, None].expand(-1, -1, 19, 19))
        if a.get("s"):
            parts.append(torch.from_numpy(self.sf[gi]).to(self.dev)[:, :, None, None].expand(-1, -1, 19, 19))
        if a.get("r"):
            parts.append(torch.from_numpy(self.rf[gi]).to(self.dev)[:, :, None, None].expand(-1, -1, 19, 19))
        if a.get("mq"):
            parts.append(torch.from_numpy(self.mqf[pos].astype(np.float32)).to(self.dev)[:, :, None, None].expand(-1, -1, 19, 19))
        if a.get("j"):                                                                 # 修訂八：走子方標記（目標方 0、對手 1）
            parts.append(torch.full((len(pos), 1, 19, 19), 1.0 if self.side == "opp" else 0.0, device=self.dev))
        x = parts[0] if len(parts) == 1 else torch.cat(parts, 1); assert x.shape[1] == self.cin
        return sym(x, k)

    def teacher_in(self, pos, k):
        return sym(H.unpack(self.bins[pos], self.dev), k), torch.from_numpy(self.globs[pos].astype(np.float32)).to(self.dev), torch.tensor(self.white[self.game[pos]], device=self.dev)


def train():
    arm, half, UNI = arg("--arm", "M18"), arg("--half", "A"), arg("--uni", "b3"); dev = "cuda"; t0 = time.time(); torch.manual_seed(1)
    SFX = "" if UNI == "b3" else f"_{UNI}"; assert UNI in ("b3", "full") and (UNI == "b3" or half == "all"), "擴大資料只用於全資料訓練"
    name = f"{arm}_{half}{SFX}"; assert not (OUT / f"model_{name}.pt").exists(), f"model_{name}.pt 已存在，不覆寫"
    dt = Data(arm, dev, uni=UNI); meta, game = dt.meta, dt.game; JNT = bool(dt.a.get("j"))
    pos_of = {}
    for j, g in enumerate(game):
        pos_of.setdefault(int(g), []).append(j)
    pos_of = {g: np.array(v) for g, v in pos_of.items()}
    if JNT:                                                                            # 修訂八：同局對手局面
        dto = Data(arm, dev, "opp", UNI); pos_oo = {}
        for j, g in enumerate(dto.game):
            pos_oo.setdefault(int(g), []).append(j)
        pos_oo = {g: np.array(v) for g, v in pos_oo.items()}; pos_of = {g: v for g, v in pos_of.items() if g in pos_oo}
    sel = np.ones(len(meta), bool) if half == "all" else (meta["half"].to_numpy() == half)
    if dt.a.get("nohd2"):
        sel &= dt.hd <= 1                                                              # 修訂二：訓練排除讓子 ≥2 局（測試集沒有、SGF 黑白標記相反）
    if dt.a.get("h1"):
        sel &= dt.hd == 1                                                              # 讓子模型：只用讓先局
    lr0, warm, every, maxstep, patience = (1e-3, 1, 500, 8000, 4) if dt.a.get("h1") else (LR, WARM, EVERY, MAXSTEP, PATIENCE)
    every, maxstep = int(os.environ.get("MZSE_EVERY", every)), int(os.environ.get("MZSE_MAXSTEP", maxstep))   # 環境變數只供冒煙
    players = sorted(set(meta["player"][sel]) & set(meta["player"][[g for g in pos_of]]))
    rng0 = np.random.default_rng(20261114); devp = set(rng0.choice(players, len(players) // 10, replace=False).tolist())   # 同 HSL-SE 的 dev 玩家
    pl, lv = meta["player"].to_numpy(), meta["level"].to_numpy()

    def index(ps):
        by = {v: {} for v in range(LEVELS)}
        for g in pos_of:
            if sel[g] and pl[g] in ps:
                by[int(lv[g])].setdefault(pl[g], []).append(g)
        return {v: list(d.items()) for v, d in by.items()}
    tr_idx = index(set(players) - devp); dv_idx = index(devp)
    K7, POL = bool(dt.a.get("k7")), bool(dt.a.get("pol")); assert not ((K7 or POL) and JNT) and (UNI == "b3" or not POL), "k7／pol 只用於非 J 臂；pol 只有 b3"
    if POL:                                                                        # policy 輔助：對手方局面（輪到目標方）→ 目標方實際落點（prep_mq.py；只用訓練側玩家、該半邊、非 dev）
        dtp = Data(arm, dev, "opp", UNI); plab = np.load(OUT / "pol_opp.npy").astype(np.int64); assert len(plab) == len(dtp.game)
        trp = np.array(sorted(set(players) - devp)); ppool = np.flatnonzero((plab >= 0) & sel[dtp.game] & np.isin(pl[dtp.game], trp)); NPOL = 280
        print(f"[{name}] policy 輔助局面 {len(ppool)}", flush=True)
    assert all(len(tr_idx[v]) and len(dv_idx[v]) for v in range(LEVELS)), "有等級沒有訓練或 dev 玩家"

    def batch(ix, rng, aug):
        pos, po = [], []
        for _ in range(G):
            for v in range(LEVELS):
                p, gl = ix[v][rng.integers(len(ix[v]))]
                if K7:                                                             # 同人多局：同一玩家抽 7 局（不足則重複）各 1 局面
                    for gi_ in rng.choice(len(gl), P_PER, replace=len(gl) < P_PER):
                        ps = pos_of[gl[gi_]]; pos.append(int(ps[rng.integers(len(ps))]))
                    continue
                g_ = gl[rng.integers(len(gl))]; ps = pos_of[g_]
                pos.extend(rng.choice(ps, P_PER, replace=len(ps) < P_PER).tolist())
                if JNT:
                    qs = pos_oo[g_]; po.extend(rng.choice(qs, P_PER, replace=len(qs) < P_PER).tolist())
        pos = np.array(pos); k = torch.from_numpy(rng.integers(0, 8, len(pos)) if aug else np.zeros(len(pos), np.int64)).to(dev)
        if not JNT:
            return pos, k
        po = np.array(po); ko = torch.from_numpy(rng.integers(0, 8, len(po)) if aug else np.zeros(len(po), np.int64)).to(dev)
        return pos, k, po, ko

    def fwd(b):                                                                        # 回傳（每組×10 級的棋局分數, 蒸餾特徵）；一起訓練版＝目標方 7 局面平均＋對手 7 局面平均（同一批前向）
        if not JNT:
            s_, f_ = model(dt.x(b[0], b[1])); return s_.float().view(G, LEVELS, P_PER).mean(2), f_
        s_ = model(torch.cat([dt.x(b[0], b[1]), dto.x(b[2], b[3])]))[0].float(); n_ = len(b[0])
        return s_[:n_].view(G, LEVELS, P_PER).mean(2) + s_[n_:].view(G, LEVELS, P_PER).mean(2), None
    model = Student(dt.cin, dt.distill).to(dev); teacher = Teacher(dev) if dt.distill else None
    if dt.a.get("init"):                                                               # 讓子模型：以同半邊 M59CW 最佳權重為起點
        src = OUT / f"model_{dt.a['init']}_{half}{SFX}.pt"; model.load_state_dict(torch.load(src, weights_only=False, map_location="cpu")["state"]); print(f"[{name}] 起點 {src.name}", flush=True)
    mu = sd = None
    if teacher is not None:                                                            # HumanSL 主幹輸出的每通道標準化（訓練側 16 批固定局面）
        srng = np.random.default_rng(3); acc = []
        for _ in range(16):
            pos, k = batch(tr_idx, srng, True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                acc.append(teacher(*dt.teacher_in(pos, k)).float())
        a = torch.cat(acc); mu = a.mean((0, 2, 3), keepdim=True)[0]; sd = a.std((0, 2, 3), keepdim=True)[0] + 1e-4; del acc, a
    opt = torch.optim.SGD(model.parameters(), lr=lr0, momentum=0.9, weight_decay=1e-4)
    vrng = np.random.default_rng(7); vb = [batch(dv_idx, vrng, False) for _ in range(24)]

    def dev_loss():
        model.eval(); tot = []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for b in vb:
                tot.append(H.rank_loss(fwd(b)[0]).item())
        model.train(); return float(np.mean(tot))
    rng = np.random.default_rng(1000); best, bad, hist = dev_loss(), 0, []; best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}; hist.append((0, round(best, 4), None, None))
    print(f"[{name}] 訓練玩家 {len(players) - len(devp)}、dev {len(devp)}、局面 {len(game)}、每步 {G * LEVELS * P_PER * (2 if JNT else 1)} 局面；第 0 步 dev {best:.4f}", flush=True)
    lr_sum = ld_sum = 0.0; n_sum = 0
    for step in range(1, maxstep + 1):
        b = batch(tr_idx, rng, True); pos, k = b[0], b[1]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            sb, f = fwd(b); lr_ = H.rank_loss(sb); loss = lr_
            if teacher is not None:
                ht = (teacher(*dt.teacher_in(pos, k)) - mu) / sd; ld = ((f.float() - ht) ** 2).mean(); loss = lr_ + LAMBDA * ld; ld_sum += ld.item()
            if POL:                                                                    # 記在「蒸餾」欄位（policy CE）
                ib = ppool[rng.integers(len(ppool), size=NPOL)]; kp = torch.from_numpy(rng.integers(0, 8, NPOL)).to(dev); lab = torch.from_numpy(plab[ib]).to(dev)
                labk = sym(nn.functional.one_hot(lab, 361).float().view(-1, 1, 19, 19), kp).flatten(1).argmax(1)
                ld = nn.functional.cross_entropy(model.net.policy_head(model.net.trunk(dtp.x(ib, kp))).float(), labk); loss = loss + ld; ld_sum += ld.item()
        if not torch.isfinite(loss):
            raise RuntimeError(f"[{name}] 第 {step} 步損失非有限值")
        for gp in opt.param_groups:
            gp["lr"] = lr0 * min(1.0, step / warm)
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP); opt.step(); lr_sum += lr_.item(); n_sum += 1
        if step % every == 0:
            vl = dev_loss(); hist.append((step, round(vl, 4), round(lr_sum / n_sum, 4), round(ld_sum / n_sum, 4) if (teacher is not None or POL) else None)); lr_sum = ld_sum = 0.0; n_sum = 0
            if vl < best - 1e-4:
                best, bad, best_state = vl, 0, {k_: v.detach().cpu().clone() for k_, v in model.state_dict().items()}
            else:
                bad += 1
            print(f"[{name}] 第 {step} 步 訓練排序 {hist[-1][2]} 蒸餾 {hist[-1][3]} dev {vl:.4f}（最佳 {best:.4f}）{round(time.time() - t0)} 秒", flush=True)
            if bad >= patience:
                break
    torch.save({"state": best_state, "hist": hist, "arm": arm, "half": half, "best_dev": best, "G": G, "lambda": LAMBDA}, OUT / f"model_{name}.pt")
    print("完成", name, best, round(time.time() - t0), "秒", flush=True)


KMAT = np.where(np.abs(np.arange(10)[:, None] - np.arange(10)[None]) == 0, 1.0, np.where(np.abs(np.arange(10)[:, None] - np.arange(10)[None]) == 1, math.exp(-1), 0.0))
RHO_B = np.array([0.335, 0.3225, 0.1925, 0.15])                                       # Private 讓先四分箱（＝tsf.RHO）


def _hbin(k1, n):                                                                     # 讓先局比例分箱：0｜(0,0.2]｜(0.2,0.5]｜(0.5,1]（同 tsf 修正分箱）
    f = round(k1 / n * 20) / 20; return 0 if f <= 1e-12 else (1 if f <= 0.2 + 1e-12 else (2 if f <= 0.5 + 1e-12 else 3))


def qtune():
    """step-325：評分規則版微調。--base <主模型臂> --half A|B [--opp 1：＋O 二維]。輸出 model_<base>Q_<half>.pt。"""
    base, half, opp2, UNI = arg("--base", "M59CWT"), arg("--half", "A"), arg("--opp", "0") == "1", arg("--uni", "b3"); dev = "cuda"; t0 = time.time(); torch.manual_seed(1)
    SFX = "" if UNI == "b3" else f"_{UNI}"; assert UNI in ("b3", "full") and (UNI == "b3" or half == "all")
    qarm = base + "Q"; name = f"{qarm}_{half}{SFX}"; assert not (OUT / f"model_{name}.pt").exists(), f"model_{name}.pt 已存在，不覆寫"
    dt = Data(base, dev, uni=UNI); meta, hd = dt.meta, dt.hd; J = bool(dt.a.get("j")); NEEDO = J or opp2; Dm = 2 if opp2 else 1
    dto = Data(base, dev, "opp", UNI) if NEEDO else None
    def posmap(game):
        m = {}
        for j, g in enumerate(game):
            m.setdefault(int(g), []).append(j)
        return {g: np.array(v) for g, v in m.items()}
    pos_of = posmap(dt.game); pos_oo = posmap(dto.game) if NEEDO else None
    if J:
        pos_of = {g: v for g, v in pos_of.items() if g in pos_oo}
    sel = (np.ones(len(meta), bool) if half == "all" else (meta["half"].to_numpy() == half)) & (hd <= 1)   # 同主模型訓練的 nohd2 範圍 → dev 玩家與主模型相同
    players = sorted(set(meta["player"][sel]) & set(meta["player"][[g for g in pos_of]]))
    devp = set(np.random.default_rng(20261114).choice(players, len(players) // 10, replace=False).tolist())
    pl, lv, col = meta["player"].to_numpy(), meta["level"].to_numpy(), meta["color"].to_numpy()
    ok_g = np.zeros(len(meta), bool); ok_g[[g for g in pos_of if (not NEEDO or g in pos_oo)]] = True; ok_g &= sel
    pools = {"tr": {c: [] for c in range(LEVELS)}, "dv": {c: [] for c in range(LEVELS)}}
    df = pd.DataFrame({"g": np.flatnonzero(ok_g)}); df["p"] = pl[df["g"]]; df["c"] = col[df["g"]]
    for (p_, c_), gg in df.groupby(["p", "c"]):
        if len(gg) >= 5:
            pools["dv" if p_ in devp else "tr"][int(lv[gg["g"].iloc[0]])].append(gg["g"].to_numpy())
    assert all(len(pools[k][c]) for k in pools for c in range(LEVELS)), "有等級沒有可用題池"
    NS_ = (5, 10, 15, 20); QPL = 4; PP = 2
    def sample_q(rng, kind, c):
        while True:
            n = NS_[rng.integers(4)]; cand = [p for p in pools[kind][c] if len(p) >= n]
            if cand:
                gs = rng.choice(cand[rng.integers(len(cand))], n, replace=False); return gs, n
    def build(qs, rng, aug):                                                          # qs：[(局陣列, n, y)]；回傳前向所需索引
        own, opp, gq, gid = [], [], [], []
        for qi, (gs, n, y) in enumerate(qs):
            for g in gs:
                own.append(rng.choice(pos_of[g], PP, replace=len(pos_of[g]) < PP))
                if NEEDO:
                    opp.append(rng.choice(pos_oo[g], PP, replace=len(pos_oo[g]) < PP))
                gq.append(qi)
        own = np.concatenate(own); opp = np.concatenate(opp) if NEEDO else None
        kk = lambda m: torch.from_numpy(rng.integers(0, 8, m) if aug else np.zeros(m, np.int64)).to(dev)
        return own, kk(len(own)), opp, (kk(len(opp)) if NEEDO else None), np.array(gq)
    def qrep(model, b, nq):                                                           # 題表示（nq, Dm）：局分數平均（J：目標方＋對手；＋O：兩維）
        own, ko, opp, kp, gq = b
        xs = [dt.x(own, ko)] + ([dto.x(opp, kp)] if NEEDO else []); s_ = model(torch.cat(xs))[0].float()
        so = s_[:len(own)].view(-1, PP).mean(1); sp = s_[len(own):].view(-1, PP).mean(1) if NEEDO else None
        gqt = torch.from_numpy(gq).to(dev); cnt = torch.bincount(gqt, minlength=nq).float()
        go = so + sp if J else so
        r1 = torch.zeros(nq, device=dev).index_add_(0, gqt, go) / cnt
        if not opp2:
            return r1[:, None]
        r2 = torch.zeros(nq, device=dev).index_add_(0, gqt, sp) / cnt; return torch.stack([r1, r2], 1)
    model = Student(dt.cin, False).to(dev); model.load_state_dict(torch.load(OUT / f"model_{base}_{half}{SFX}.pt", weights_only=False, map_location="cpu")["state"]); print(f"[{name}] 起點 model_{base}_{half}{SFX}.pt", flush=True)
    K_ = torch.tensor(KMAT, dtype=torch.float32, device=dev)
    def mk(kind, seed, nper):
        rng = np.random.default_rng(seed); qs = []
        for c in range(LEVELS):
            for _ in range(nper):
                gs, n = sample_q(rng, kind, c); qs.append((gs, n, c))
        return qs
    def reps(qs, seed, bs=200):
        rng = np.random.default_rng(seed); out = []
        model.eval()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for i in range(0, len(qs), bs):
                ch = qs[i:i + bs]; out.append(qrep(model, build(ch, rng, False), len(ch)))
        model.train(); return torch.cat(out).float()
    meta_q = lambda qs: (torch.tensor([q[2] for q in qs], device=dev), torch.tensor([NS_.index(q[1]) for q in qs], device=dev),
                         np.array([_hbin(int((hd[q[0]] == 1).sum()), q[1]) for q in qs]))
    init_q = mk("tr", 11, 300); R0 = reps(init_q, 12); y0, n0, _ = meta_q(init_q)                 # 判級起點：訓練側題目擬合
    mu = torch.nn.Parameter(torch.stack([R0[y0 == c].mean(0) for c in range(LEVELS)]))
    ls = torch.nn.Parameter(torch.stack([torch.log(torch.stack([(R0[(y0 == c) & (n0 == k)] - mu[c].detach()).pow(2).mean(0) for c in range(LEVELS)]).mean(0).sqrt() + 1e-6) for k in range(4)]))
    bins_tr = np.array([_hbin(int((hd[gs] == 1).sum()), n) for gs, n, _ in mk("tr", 13, 200)]); emp = np.bincount(bins_tr, minlength=4) / len(bins_tr); WB = torch.tensor(RHO_B / np.maximum(emp, 1e-6), dtype=torch.float32, device=dev)
    def logits(R, nidx):
        sg = ls[nidx].exp(); return (-0.5 * ((R[:, None, :] - mu[None]) / sg[:, None, :]) ** 2 - torch.log(sg)[:, None, :]).sum(2)
    dev_q = mk("dv", 21, 200); yd, nd, bd = meta_q(dev_q)
    def dev_score():
        with torch.no_grad():
            p = torch.softmax(logits(reps(dev_q, 22), nd), 1).cpu().numpy()
        pred = (p @ KMAT).argmax(1); y_ = yd.cpu().numpy(); o = KMAT[y_, pred]
        return float(np.mean([sum(RHO_B[b] * o[(y_ == c) & (bd == b)].mean() for b in range(4) if ((y_ == c) & (bd == b)).any()) / sum(RHO_B[b] for b in range(4) if ((y_ == c) & (bd == b)).any()) for c in range(LEVELS)]))
    opt = torch.optim.SGD(model.parameters(), lr=1e-3, momentum=0.9, weight_decay=1e-4); opt2 = torch.optim.Adam([mu, ls], lr=1e-2)
    every, maxstep, patience = int(os.environ.get("MZSE_EVERY", 250)), int(os.environ.get("MZSE_MAXSTEP", 4000)), 6
    best = dev_score(); bad = 0; hist = [(0, round(best, 4), None)]; keep = lambda: ({k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, mu.detach().cpu().clone(), ls.detach().cpu().clone())
    best_state = keep(); print(f"[{name}] 題池 tr {sum(len(v) for v in pools['tr'].values())}、dv {sum(len(v) for v in pools['dv'].values())}；讓先箱經驗比例 {np.round(emp, 3).tolist()}；第 0 步 dev 官方分 {best:.4f}", flush=True)
    rng = np.random.default_rng(1000); acc = []
    for step in range(1, maxstep + 1):
        qs = []
        for c in range(LEVELS):
            for _ in range(QPL):
                gs, n = sample_q(rng, "tr", c); qs.append((gs, n, c))
        y_, n_, b_ = meta_q(qs); w_ = WB[torch.from_numpy(b_).to(dev)]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            R = qrep(model, build(qs, rng, True), len(qs))
        lg = logits(R.float(), n_); lp = torch.log_softmax(lg, 1); pr = lp.exp()
        lq = -lp[torch.arange(len(qs), device=dev), y_] + 1.0 * (1 - (pr * K_[y_]).sum(1)); loss = (w_ * lq).sum() / w_.sum()
        if not torch.isfinite(loss):
            raise RuntimeError(f"[{name}] 第 {step} 步損失非有限值")
        opt.zero_grad(); opt2.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP); opt.step(); opt2.step(); acc.append(loss.item())
        if step % every == 0:
            v = dev_score(); hist.append((step, round(v, 4), round(float(np.mean(acc)), 4))); acc = []
            if v > best + 1e-4:
                best, bad, best_state = v, 0, keep()
            else:
                bad += 1
            print(f"[{name}] 第 {step} 步 訓練損失 {hist[-1][2]} dev 官方分 {v:.4f}（最佳 {best:.4f}）{round(time.time() - t0)} 秒", flush=True)
            if bad >= patience:
                break
    torch.save({"state": best_state[0], "mu": best_state[1], "logsig": best_state[2], "hist": hist, "base": base, "half": half, "opp2": opp2, "best_dev_official": best}, OUT / f"model_{name}.pt")
    print("完成", name, best, round(time.time() - t0), "秒", flush=True)


def _pos_scores(model, dt, who, dev):
    sel = np.ones(len(dt.meta), bool) if who == "all" else (dt.meta["half"].to_numpy() == who); js = np.flatnonzero(sel[dt.game])
    lim = int(os.environ.get("MZSE_SCORE_LIMIT", "0"))                                # 只供冒煙：只打前 lim 個局面
    js = js[:lim] if lim else js; out = np.zeros(len(js), np.float64)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for s0 in range(0, len(js), 4096):
            j = js[s0:s0 + 4096]
            out[s0:s0 + 4096] = np.mean([model(dt.x(j, torch.full((len(j),), t, device=dev)))[0].float().cpu().numpy() for t in range(8)], 0)   # TTA 8
    return pd.DataFrame({"game": dt.game[js], "s": out}).groupby("game")["s"].agg(["mean", "std", "count"]).reset_index()


def score():
    arm, name, who, side = arg("--arm", "M18"), arg("--model", "A"), arg("--who", "B"), arg("--side", "own"); dev = "cuda"
    dt = Data(arm, dev, side)
    model = Student(dt.cin, dt.distill).to(dev); model.load_state_dict(torch.load(OUT / f"model_{arm}_{name}.pt", weights_only=False)["state"]); model.eval()
    df = _pos_scores(model, dt, who, dev)
    if dt.a.get("j"):                                                                  # 修訂八：棋局分數＝目標方局面平均＋對手局面平均（同訓練）
        assert side == "own"; do = _pos_scores(model, Data(arm, dev, "opp"), who, dev).set_index("game")["mean"]
        if os.environ.get("MZSE_SCORE_LIMIT"):
            df = df[df["game"].isin(do.index)].reset_index(drop=True)
        assert set(do.index) >= set(df["game"]), "有局缺對手局面"; df["mean"] = df["mean"].to_numpy() + do.loc[df["game"]].to_numpy()
    sfx = "_opp" if side == "opp" else ""
    df.to_parquet(OUT / f"score_{arm}_{name}_on_{who}{sfx}.parquet", index=False); print("打分", arm, name, "→", who, side, len(df), "局", flush=True)


def score_eval():
    """評估集打分（seq_rows 108,680 列：Calibration／Validation 題局／測試）：--arm <臂> --model <模型名，例 all_full> [--opp 1 另打對手局面]。
    輸出 /mnt/aicup/mzse/eval/evalscore_<臂>_<模型>.parquet：row、own（目標方 TTA 8 平均）、［opp］；J 臂另給 j＝own＋opp（同訓練）。"""
    arm, mname, wo = arg("--arm", "M59CWT"), arg("--model", "all_full"), arg("--opp", "0") == "1"; dev = "cuda"
    a = ARMS[arm]; model = Student(CIN[arm], False).to(dev); model.load_state_dict(torch.load(OUT / f"model_{arm}_{mname}.pt", weights_only=False)["state"]); model.eval()
    do = _pos_scores(model, Data(arm, dev, "own", "eval"), "all", dev).rename(columns={"game": "row", "mean": "own"})[["row", "own"]]
    if wo or a.get("j"):
        dp = _pos_scores(model, Data(arm, dev, "opp", "eval"), "all", dev).rename(columns={"game": "row", "mean": "opp"})[["row", "opp"]]; do = do.merge(dp, on="row", how="left")
        if a.get("j"):
            do["j"] = do["own"] + do["opp"]
    out = EVD / f"evalscore_{arm}_{mname}.parquet"; do.to_parquet(out, index=False); print("評估集打分", arm, mname, len(do), "列", flush=True)


def gate():
    """單獨（描述，不判）：同 hslse.gate 的同一批 Train 題目與 A／B 半邊各自高斯判級；各臂 vs 既有 OOF SE、vs HSL-SE。"""
    meta = pd.read_parquet(H.D / "games.parquet"); K = np.where(np.abs(np.arange(10)[:, None] - np.arange(10)[None]) == 0, 1.0, np.where(np.abs(np.arange(10)[:, None] - np.arange(10)[None]) == 1, math.exp(-1), 0.0))
    h = pd.concat([pd.read_parquet(CACHE / "score_A_on_B.parquet"), pd.read_parquet(CACHE / "score_B_on_A.parquet")]).set_index("game")["mean"]
    se = pd.concat([pd.read_parquet(ROOT / "exp/t2/analysis/oofse_20261106/train_byA.parquet"), pd.read_parquet(ROOT / "exp/t2/analysis/oofse_20261106/train_byB.parquet")])
    sek = {(a, int(b)): v for a, b, v in zip(se["k1"], se["k2"], se["se_mean"])}
    meta["hsl"] = [h.get(i, np.nan) for i in range(len(meta))]; meta["se"] = [sek.get((s, int(r)), np.nan) for s, r in zip(meta["source"], meta["row"])]
    arms = [a for a in ARMS if (OUT / f"score_{a}_A_on_B.parquet").exists() and (OUT / f"score_{a}_B_on_A.parquet").exists()]
    for a in arms:
        v = pd.concat([pd.read_parquet(OUT / f"score_{a}_A_on_B.parquet"), pd.read_parquet(OUT / f"score_{a}_B_on_A.parquet")]).set_index("game")["mean"]; meta[a] = [v.get(i, np.nan) for i in range(len(meta))]
    m = meta.dropna(subset=["hsl", "se"]).reset_index(drop=True); assert not m[arms].isna().any().any(), "有題目局缺 MZ 分數"
    rng = np.random.default_rng(20261116); qs = []
    for (p, c), g in m.groupby(["player", "color"]):
        ix = g.index.to_numpy()
        for n in (5, 10, 15, 20):
            if len(ix) >= n:
                q = rng.choice(ix, n, replace=False); qs.append((p, int(m["level"][q[0]]), n, m["half"][q[0]], *[m[c_][q].mean() for c_ in ["hsl", "se"] + arms]))
    Q = pd.DataFrame(qs, columns=["player", "y", "n", "half", "hsl", "se"] + arms); ups = Q["player"].unique(); pf = dict(zip(ups, np.random.default_rng(1).permutation(len(ups)) % 5)); fo = Q["player"].map(pf).to_numpy()
    y = Q["y"].to_numpy(); out = {}
    for col in ["hsl", "se"] + arms:
        o = np.zeros(len(Q))
        for f in range(5):
            tr, te = fo != f, fo == f; lp = np.zeros((te.sum(), 10))
            for n, hv in [(n, hv) for n in (5, 10, 15, 20) for hv in ("A", "B")]:
                hm = Q["half"].to_numpy() == hv; a_ = tr & hm & (Q["n"].to_numpy() == n); b_ = te & hm & (Q["n"].to_numpy() == n)
                mu = np.array([Q[col][a_ & (y == k)].mean() for k in range(10)]); var = np.mean([Q[col][a_ & (y == k)].var() for k in range(10)])
                x = Q[col].to_numpy()[b_]; lp[b_[te]] = -(x[:, None] - mu[None]) ** 2 / (2 * var)
            p = np.exp(lp - lp.max(1, keepdims=True)); p /= p.sum(1, keepdims=True); pr = (p @ K).argmax(1); yt = y[te]
            o[te] = np.where(pr == yt, 1.0, np.where(np.abs(pr - yt) == 1, math.exp(-1), 0.0))
        out[col] = o
    sc = lambda v, s: float(np.mean([v[s & (y == k)].mean() for k in range(10)])); allm = np.ones(len(y), bool)
    res = {"n_questions": int(len(Q)), "n_players": int(len(ups)), "score": {c_: round(sc(out[c_], allm), 4) for c_ in out}, "arms": {}}
    for a in arms:
        res["arms"][a] = {ref: {"delta": round(sc(out[a] - out[ref], allm), 4), "folds": [round(sc(out[a] - out[ref], fo == f), 4) for f in range(5)]} for ref in ("se", "hsl")}
        res["arms"][a]["corr_game"] = {ref: round(float(np.corrcoef(m[a], m[ref])[0, 1]), 4) for ref in ("se", "hsl")}
    res["hist"] = {f"{a}_{h_}": torch.load(OUT / f"model_{a}_{h_}.pt", weights_only=False, map_location="cpu")["hist"] for a in arms for h_ in ("A", "B")}
    (OUT / "gate324.json").write_text(json.dumps(res, ensure_ascii=False, indent=1)); print(json.dumps({k: res[k] for k in ("n_questions", "score", "arms")}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    {"prep18": prep18, "prepk": prepk, "prepm": prepm, "prepo": prepo, "prepe": prepe, "prepx_table": prepx_table, "prepx": prepx, "train": train, "qtune": qtune, "score": score, "score_eval": score_eval, "gate": gate}[sys.argv[1]]()
