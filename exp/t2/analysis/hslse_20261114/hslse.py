"""Train 棋局的 HumanSL 盤面特徵快取（H200 執行）。
每局依棋局鍵固定亂數取目標方 16 手，記錄落子後、輪到對手時的 22 層盤面特徵（packbits）與 19 維全域特徵；metadata 固定為 KGS 1d profile。
輸出 ``HSLSE_CACHE``（預設 /mnt/aicup/hslse）下的 cache_*.npz（bins、globs、game）；``load_cache()`` 讀回，供 ``mzse_20261120/mzse.py`` 使用。
``--komi-hd``：依 v1.1 的 HD 設貼目（HD0 6.5、其他 0.5），棋步不變。
用法：python exp/t2/analysis/hslse_20261114/hslse.py prep [--komi-hd]"""
import csv, sys, time, zlib
from pathlib import Path
import numpy as np, pandas as pd, torch
ROOT = Path(__file__).resolve().parents[4]; D = Path(__file__).resolve().parent; CACHE = Path(__import__("os").environ.get("HSLSE_CACHE", "/mnt/aicup/hslse")); CACHE.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "exp/t2/analysis/hslpt_20261107"))
csv.field_size_limit(1 << 30)
NPOS = 16
arg = lambda k, d: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d
_F = {}


def featurize(args):
    import hslpt as P
    from src.common.sgf_parser import parse_sgf
    sgf, color, key, *rest = args
    komi = rest[0] if rest else 6.5                                          # 貼目設定：prep --komi-hd 才傳入（HD0 6.5、其他 0.5）
    if "f" not in _F:
        _F["f"] = P.Features(torch.load(P.CKPT, map_location="cpu", weights_only=False)["config"], 19)
    r = parse_sgf(sgf)
    if not r.ok:
        return None
    mv = [(m.color, m.point) for m in r.game.moves]
    cand = [t for t, (c, p) in enumerate(mv) if c == color and p is not None]
    if not cand:
        return None
    rng = np.random.default_rng(zlib.crc32(key.encode()) ^ 20261114); want = set(rng.choice(cand, min(NPOS, len(cand)), replace=False).tolist())
    gs = P.GameState(19, dict(P.GameState.RULES_JAPANESE, whiteKomi=komi)); bins, globs = [], []
    opp = P.Board.WHITE if color == "b" else P.Board.BLACK
    for t, (c, p) in enumerate(mv):
        pla = P.Board.BLACK if c == "b" else P.Board.WHITE
        if gs.board.pla != pla:
            gs.board.pla = pla
        loc = P.Board.PASS_LOC if p is None else gs.board.loc(p[0], p[1])
        if p is not None and not gs.board.would_be_legal(pla, loc):
            break
        gs.play(pla, loc)
        if t in want:
            gs.board.pla = opp; b, g = gs.get_input_features(_F["f"])
            assert b.min() >= 0 and b.max() <= 1
            bins.append(np.packbits(b[0].astype(np.uint8).reshape(-1))); globs.append(g[0].astype(np.float16))
    if not bins:
        return None
    return np.stack(bins), np.stack(globs)


def prep():
    from src.common.parallel import parallel_map
    meta = pd.read_parquet(D / "games.parquet"); t0 = time.time()
    want = {}
    for i, (s, r) in enumerate(zip(meta["source"], meta["row"])):
        want.setdefault(s, {})[int(r)] = i
    sgf = [None] * len(meta)
    for s, rows in want.items():
        with open(ROOT / "training" / s, encoding="utf-8-sig", newline="") as fh:
            for j, raw in enumerate(csv.DictReader(fh), start=1):
                if j in rows:
                    sgf[rows[j]] = raw["sgf_content"]
    assert all(x is not None for x in sgf)
    komi = None
    if "--komi-hd" in sys.argv:                                              # 貼目設定：依 v1.1 的 HD 設貼目（HD0 6.5、其他 0.5；官方 Q&A），棋步不變
        import re
        hd = [None] * len(meta)
        for s, rows in want.items():
            with open(ROOT / "training_v1.1" / s, encoding="utf-8-sig", newline="") as fh:
                for j, raw in enumerate(csv.DictReader(fh), start=1):
                    if j in rows:
                        hd[rows[j]] = int(re.search(r"HD\[(\d+)\]", raw["sgf_content"]).group(1))
        assert all(x is not None for x in hd)
        komi = [6.5 if h == 0 else 0.5 for h in hd]; print("komi-hd：0.5 局數", sum(k == 0.5 for k in komi), flush=True)
    WK = int(arg("--workers", "14"))
    CH = 20000
    for c0 in range(0, len(meta), CH):
        out = CACHE / f"cache_{c0 // CH:03d}.npz"
        if out.is_file():
            continue
        idx = range(c0, min(c0 + CH, len(meta)))
        args = [(sgf[i], meta["color"][i], f"{meta['source'][i]}:{meta['row'][i]}") + ((komi[i],) if komi else ()) for i in idx]
        res = parallel_map(featurize, args, workers=WK, chunksize=16)
        B, Gl, gi = [], [], []
        for i, r in zip(idx, res):
            if r:
                B.append(r[0]); Gl.append(r[1]); gi.append(np.full(len(r[0]), i, np.int32))
        np.savez(out, bins=np.concatenate(B), globs=np.concatenate(Gl), game=np.concatenate(gi)); print("快取", out.name, round(time.time() - t0), "秒", flush=True)


def load_cache():
    fs = sorted(CACHE.glob("cache_*.npz")); B, Gl, gi = [], [], []
    for f in fs:
        z = np.load(f); B.append(z["bins"]); Gl.append(z["globs"]); gi.append(z["game"])
    return np.concatenate(B), np.concatenate(Gl), np.concatenate(gi)


if __name__ == "__main__":
    {"prep": prep}[sys.argv[1]]()
