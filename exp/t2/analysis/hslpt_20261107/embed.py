"""HumanSL 主幹最後一層（trunkfinal，C×19×19）當表徵：每手取實際落子點的向量與全盤平均向量（共 2C），
目標方（或對手方）全部的手平均成每局一個向量。metadata 固定一個 profile（預設 KGS rank_1d）。
輸入：--part train 為 hsl_train_20261104 的 own、own2 局表中的 Train 棋局；calibration 為 Calibration 分區全部棋局；validation、test 為各題目的棋局
（題目目錄 data/splits/r2/questions_validation、exp/t2/test_20261104/q）。opponent 改取對手方的手。
輸出：exp/t2/analysis/hslpt_20261107/emb_<part>_<own|opponent>.npz，鍵 emb（每局向量）、n（每局取到的手數）、keys（每局的 source、row，或 question_id 與題內局序 game，JSON 字串）、profile（使用的段位設定）。
用法（repo 根目錄）：python exp/t2/analysis/hslpt_20261107/embed.py <own|opponent> [--part calibration|train|validation|test] [--device cuda] [--workers 16] [--limit N]"""
import json, sys, time
from multiprocessing import get_context
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path.cwd()))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import hslpt as P
from src.common.sgf_parser import parse_sgf
from src.t2_strength import r2_11_humansl as H
from tools.dataset_audit import file_sha256
SIDE = sys.argv[1]
assert SIDE in ("own", "opponent")
arg = lambda k, d: type(d)(sys.argv[sys.argv.index(k) + 1]) if k in sys.argv else d
PART, DEV, WORKERS, BATCH, LIMIT = arg("--part", "calibration"), arg("--device", "cuda"), arg("--workers", 16), arg("--batch", 1024), arg("--limit", 0)
RANK, SRC = arg("--rank", "1d"), arg("--source", "kgs")
OUT = Path("exp/t2/analysis/hslpt_20261107")
_FEATS = None


def _init(cfg):
    global _FEATS
    torch.set_num_threads(1)
    _FEATS = P.Features(cfg, 19)


def work(item):
    gi, sgf, color = item
    g = parse_sgf(sgf).game
    if g is None:
        return gi, None
    pos, ok = P.positions([(m.color, m.point) for m in g.moves], color.strip().lower(), _FEATS)
    if not ok or not pos:
        return gi, None
    return gi, (np.stack([p[0] for p in pos]).astype(np.uint8), np.stack([p[1] for p in pos]).astype(np.float32),
                np.array([p[2] for p in pos]), np.array([p[3] for p in pos]))


def load_games():
    """依 PART／SIDE 載入要抽的棋局。"""
    run = H.load_config(Path("configs/experiments/R2-11-extract-32.yaml"))
    if PART == "train":                    # Train 抽樣第 1＋2 批（hsl_train_20261104 的 own、own2 局表；只有局鍵與執色）
        import pandas as pd
        from tools.dataset_audit import load_partition, read_partition_games, resolve_inputs
        files = resolve_inputs([run["input"]])
        _, wanted, _ = load_partition(Path(run["split_dir"]), task="r2", data_kind=run["data_kind"], partition="train", files=files)
        tk = pd.concat([pd.read_parquet(f"exp/t2/analysis/hsl_train_20261104/{d}/games.parquet", columns=["source", "row", "color"]) for d in ("own", "own2")])
        keys = [(s, int(r)) for s, r in zip(tk["source"], tk["row"])]
        _, sgf = read_partition_games(files, {k: wanted[k] for k in keys}, game_key=False)
        games = [{"sgf": sgf[k], "color": c, "key": f"{k[0]}|{k[1]}", "out": {"source": k[0], "row": k[1]}} for k, c in zip(keys, tk["color"])]
    elif PART == "test":                   # 官方測試題的每一局（只有題目，沒有答案）
        qd = next(q for q in (Path("/mnt/aicup/test_20261104/q"), Path("exp/t2/test_20261104/q")) if (q / "questions.csv").is_file())
        games, meta = H.part_games({k: run[k] for k in ("input", "split_dir", "data_kind", "questions_dir")}, "questions", qd)
    elif PART == "validation":             # Validation 題目的每一局（依題號、局序）
        games, meta = H.part_games({k: run[k] for k in ("input", "split_dir", "data_kind", "questions_dir")}, "questions",
                                   Path("data/splits/r2/questions_validation"))
    else:
        games, meta = H.part_games({k: run[k] for k in ("input", "split_dir", "data_kind", "questions_dir")}, PART)
    if SIDE == "opponent":
        games = H.opponent_games(games)
    return games[:LIMIT] if LIMIT else games


def main():
    assert file_sha256(P.CKPT) == P.CKPT_SHA256
    games = load_games()
    print(json.dumps({"side": SIDE, "part": PART, "games": len(games), "profile": f"{SRC}:{RANK}"}), flush=True)
    dev = torch.device(DEV)
    model = P.load(DEV)
    m = P.profile(RANK, source=SRC)
    mrow = {pl: torch.tensor(m.get_metadata_row(nextPlayer=pl, boardArea=361), dtype=torch.float32, device=dev) for pl in (P.Board.BLACK, P.Board.WHITE)}
    C = None
    sums, cnt, t0, done = None, np.zeros(len(games), np.int64), time.time(), 0
    buf = []

    def flush():
        nonlocal buf, sums, C
        if not buf:
            return
        bins = torch.from_numpy(np.concatenate([b[1] for b in buf])).to(dev).float()
        globs = torch.from_numpy(np.concatenate([b[2] for b in buf])).to(dev)
        idx = torch.from_numpy(np.concatenate([b[3] for b in buf])).to(dev)
        isb = torch.from_numpy(np.concatenate([b[4] for b in buf]) == P.Board.BLACK).to(dev)
        owner = np.concatenate([np.full(len(b[3]), b[0]) for b in buf])
        meta_t = torch.where(isb[:, None], mrow[P.Board.BLACK][None], mrow[P.Board.WHITE][None])
        ex = P.ExtraOutputs(["trunkfinal"])
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            model(bins, globs, input_meta=meta_t, extra_outputs=ex)
        tf = ex.returned["trunkfinal"].float()                         # (N, C, 19, 19)
        if C is None:
            C = tf.shape[1]; sums = np.zeros((len(games), 2 * C), np.float64)
        flat = tf.flatten(2)                                           # (N, C, 361)
        at = flat.gather(2, idx.clamp(max=360)[:, None, None].expand(-1, C, 1))[:, :, 0]
        vec = torch.cat([at, flat.mean(2)], 1).cpu().numpy()
        np.add.at(sums, owner, vec)
        np.add.at(cnt, owner, 1)
        buf = []

    items = ((gi, g["sgf"], g["color"]) for gi, g in enumerate(games))
    with get_context("forkserver").Pool(WORKERS, initializer=_init, initargs=(model.config,)) as pool:
        nb = 0
        for gi, r in pool.imap(work, items, chunksize=8):
            if r is not None:
                buf.append((gi, *r)); nb += len(r[2])
                if nb >= BATCH:
                    flush(); nb = 0
            done += 1
            if done % 2000 == 0:
                print(json.dumps({"done": done, "of": len(games), "pos_per_s": round(cnt.sum() / (time.time() - t0), 1)}), flush=True)
        flush()
    emb = (sums / np.maximum(cnt, 1)[:, None]).astype(np.float16)
    np.savez_compressed(OUT / f"emb_{PART}_{SIDE}{'_lim' if LIMIT else ''}.npz", emb=emb, n=cnt,
                        keys=np.array([json.dumps(g["out"], ensure_ascii=False) for g in games]), profile=f"{SRC}:{RANK}")
    print("ok", len(games), "有效", int((cnt > 0).sum()), "維度", None if C is None else 2 * C, "秒", round(time.time() - t0, 1), flush=True)


if __name__ == "__main__":
    main()
