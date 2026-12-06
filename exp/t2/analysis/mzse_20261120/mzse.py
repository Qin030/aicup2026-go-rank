"""MiniZero 分支（分支一）的資料準備與每盤特徵函式（H200 執行）。

子指令：
  prepm：Train 每盤所取局面的已下手數，與 hslse_20261114 的盤面快取逐局面對齊 → /mnt/aicup/mzse/movenum.npz（mv、glen）。
  prepe --side own|opp：評估集與測試題棋局的局面快取（目標方或對手方）→ /mnt/aicup/mzse/eval/<side>/、eval/hd.npy。
  prepx_table：擴大資料的棋局表（v1.1 棋譜，只留 HD≤1）→ /mnt/aicup/mzse/full/games_full.parquet。
供其他程式匯入：``r_feats``（對手檢索 34 欄）、``s_feats``（HumanSL 整局統計 20 欄；對手方時自己與對手兩組互換）、
``t_stats``（T 23 欄的標準化參數，一律用 b3 的 174,180 局），由 make_sgf.py、make_sgf_eval.py、qhead_deploy5h.py 使用。
用法（H200 repo 根目錄）：python exp/t2/analysis/mzse_20261120/mzse.py prepm｜prepe --side own｜prepx_table"""
import csv, importlib.util, os, sys, time, zlib
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT))
_s = importlib.util.spec_from_file_location("hslse", ROOT / "exp/t2/analysis/hslse_20261114/hslse.py"); H = importlib.util.module_from_spec(_s); _s.loader.exec_module(H)
from src.t2_strength import r2_04_se as SE                                           # noqa: E402
OUT = Path(os.environ.get("MZSE_OUT", "/mnt/aicup/mzse")); OUT.mkdir(parents=True, exist_ok=True)
NPOS = 16
arg = H.arg; csv.field_size_limit(1 << 30)


# ---------- 每個局面的已下手數（與 hslse_20261114 的盤面快取逐局面對齊） ----------


def _fmv(args):                                                                       # 依棋局鍵固定取樣，回傳各局面「已下手數」（＝t+1）與整局手數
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


EVD = OUT / "eval"                                                                     # 可分別處理目標方與對手方。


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


# ---------- 每盤特徵（供 make_sgf.py、make_sgf_eval.py、qhead_deploy5h.py 使用） ----------


_TB = None
_SB = None


def s_stats():                                                                        # HumanSL 整局統計 20 欄（自己 9、對手 9、log n_own、log n_opp）以 b3 平均／SD 標準化
    global _SB
    if _SB is None:
        S_ = np.load(ROOT / "exp/t2/analysis/traj_20261119/iso_traj_T.npz")["X0"][:, 29:49].astype(np.float64); _SB = (S_.mean(0), S_.std(0) + 1e-9)
    return _SB


_RB = None


def r_feats(R_):                                                                      # 對手檢索 34 欄（R 22＋OO 12）以 b3 隔離版平均／SD 標準化；兩方局面同值（目標方視角）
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


if __name__ == "__main__":
    {"prepm": prepm, "prepe": prepe, "prepx_table": prepx_table}[sys.argv[1]]()
