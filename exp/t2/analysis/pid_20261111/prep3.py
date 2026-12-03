"""R2-11/step-99 前處理 3（戰術摘要）：與 pid_20261110/prep2.py 同一套重播、同樣截在 320 手、
同一棋局順序（training/train_*.csv 依檔名排序，再接測試題），每手落子後以落子方角度記：
grp（落子所在棋塊子數 1／2／3-4／5-8／9+ → 1..5）、cap5（提子數 0／1／2／3-5／6+ → 1..5）、
own1／opp1（全盤己方／對方「只剩一氣」的子數 0／1／2-3／4+ → 1..4）、own2／opp2（全盤己方／對方「剩兩氣」的子數 0／1-2／3-5／6+ → 1..4）；
各欄位 0 保留給截斷填充與 pass（grp 另含非法落子）。
所有欄位對 D4 對稱不變（與 3×3 標準化型一致）。用法：python exp/t2/analysis/pid_20261111/prep3.py [--workers 18] [--limit N]"""
import argparse, csv, re, sys, time
from pathlib import Path
import numpy as np
from scipy import ndimage
sys.path.insert(0, str(Path.cwd()))
from src.common.board import Board
from src.common.parallel import parallel_map
csv.field_size_limit(1 << 30)
L = 320
MV = re.compile(r';([BW])\[([a-t]{0,2})\]')
OUT = Path("exp/t2/analysis/pid_20261110")
FIELDS = ("grp", "cap5", "own1", "opp1", "own2", "opp2")
CARD = {"grp": 6, "cap5": 6, "own1": 5, "opp1": 5, "own2": 5, "opp2": 5}
UPPERS = {"grp": (1, 2, 4, 8), "cap5": (0, 1, 2, 5), "own1": (0, 1, 3), "opp1": (0, 1, 3), "own2": (0, 2, 5), "opp2": (0, 2, 5)}


def bk(v, uppers):
    """第一個 v ≤ 上界的組（1 起算）；超過全部上界＝最後一組。"""
    for i, u in enumerate(uppers):
        if v <= u:
            return i + 1
    return len(uppers) + 1


def board_stats(arr, me):
    """arr：19×19 uint8（0 空、1 黑、255 白）；me：落子方格值。回傳 {(side, libs): 子數}，side 0＝己方、1＝對方，libs∈{1,2}；
    以及 (labels_me, libs_me_per_label, sizes_me)。"""
    empty = arr == 0; eidx = np.flatnonzero(empty)
    out = {}
    keep = None
    for side, v in enumerate((me, 1 if me == 255 else 255)):
        lab, n = ndimage.label(arr == v)
        if n == 0:
            out[(side, 1)] = out[(side, 2)] = 0
            if side == 0:
                keep = (lab, np.zeros(1, np.int64), np.zeros(1, np.int64))
            continue
        pad = np.pad(lab, 1); codes = []
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nb = pad[1 + dy:1 + dy + 19, 1 + dx:1 + dx + 19].ravel()[eidx]
            codes.append(nb[nb > 0].astype(np.int64) * 361 + eidx[nb > 0])
        libs = np.bincount(np.unique(np.concatenate(codes)) // 361, minlength=n + 1)
        sizes = np.bincount(lab.ravel(), minlength=n + 1); sizes[0] = 0
        out[(side, 1)] = int(sizes[libs == 1].sum()); out[(side, 2)] = int(sizes[libs == 2].sum())
        if side == 0:
            keep = (lab, libs, sizes)
    return out, keep


def feats(sgf):
    b = Board(19); cells = b._cells
    res = {f: np.zeros(L, np.uint8) for f in FIELDS}
    n = 0
    for c, xy in MV.findall(sgf):
        if n >= L:
            break
        col = c.lower()
        if len(xy) == 2 and xy != "tt" and ord(xy[0]) - 97 < 19 and ord(xy[1]) - 97 < 19:
            x, y = ord(xy[0]) - 97, ord(xy[1]) - 97
            me = 1 if col == "b" else 255
            out = b.play(col, (x, y))
            res["cap5"][n] = bk(out.captured, UPPERS["cap5"])
            arr = np.frombuffer(bytes(cells), dtype=np.uint8).reshape(19, 19)
            st, (lab, libs, sizes) = board_stats(arr, me)
            res["own1"][n] = bk(st[(0, 1)], UPPERS["own1"]); res["opp1"][n] = bk(st[(1, 1)], UPPERS["opp1"])
            res["own2"][n] = bk(st[(0, 2)], UPPERS["own2"]); res["opp2"][n] = bk(st[(1, 2)], UPPERS["opp2"])
            if (out.illegal is None or out.illegal == "ko") and arr[y, x] == me:
                res["grp"][n] = bk(int(sizes[lab[y, x]]), UPPERS["grp"])
        else:
            b.play(col, None)
        n += 1
    return tuple(res[f] for f in FIELDS)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=18); ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    sgfs = []
    for f in sorted(Path("training").glob("train_*.csv")):
        with f.open(encoding="utf-8", newline="") as fh:
            sgfs.extend(r["sgf_content"] for r in csv.DictReader(fh))
        print("讀完", f.name, len(sgfs), flush=True)
    qcsv = next(p for p in (Path("/mnt/aicup/test_20261104/q/questions.csv"), Path("exp/t2/test_20261104/q/questions.csv")) if p.exists())
    tsg = []
    with qcsv.open(encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            tsg.extend(r[f"sgf_{k + 1}"] for k in range(int(r["num_games"])))
    if a.limit:
        t0 = time.perf_counter(); r = [feats(s) for s in sgfs[:a.limit]]
        print("每局秒數", round((time.perf_counter() - t0) / a.limit, 4), {f: np.bincount(np.concatenate([x[i] for x in r]), minlength=CARD[f]).tolist() for i, f in enumerate(FIELDS)})
        return
    t0 = time.perf_counter()
    res = parallel_map(feats, sgfs + tsg, workers=a.workers, chunksize=500)
    n = len(sgfs)
    st = {f: np.stack([r[i] for r in res]) for i, f in enumerate(FIELDS)}
    np.savez(OUT / "moves3.npz", **{f: st[f][:n] for f in FIELDS}, **{"t_" + f: st[f][n:] for f in FIELDS},
             card=np.array([CARD[f] for f in FIELDS]), fields=np.array(FIELDS))
    print("完成", n, len(tsg), "秒", round(time.perf_counter() - t0), flush=True)


if __name__ == "__main__":
    main()
