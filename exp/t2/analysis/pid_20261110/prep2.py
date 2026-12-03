"""R2-11/step-86 前處理 2（盤面感知）：重播每局，記每手的局部特徵，與 moves.npz 的手逐一對齊（同樣截在 320 手）：
pat（落子點 3×3 八鄰的盤面，相對落子方：0 空、1 己、2 敵、3 盤外；D4 標準化後的代碼 → 緊湊索引，0＝填充／pass）、
dprev（與前一手的切比雪夫距離，0..6，7＝≥7 或無前一手）、cap（提子數 0／1／2+）、lib（落子後該塊的氣 1／2／3／4+，0＝pass 或非法）。
用法（H200）：python exp/t2/analysis/pid_20261110/prep2.py [--workers 15]"""
import argparse, csv, re, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path.cwd()))
from src.common.board import Board
from src.common.parallel import parallel_map
csv.field_size_limit(1 << 30)
L = 320
MV = re.compile(r';([BW])\[([a-t]{0,2})\]')
OUT = Path("exp/t2/analysis/pid_20261110")
NB8 = [(-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1)]


def _canon_table():
    tf = []
    for s in range(8):
        perm = []
        for dx, dy in NB8:
            x, y = dx, dy
            if s & 1: x = -x
            if s & 2: y = -y
            if s & 4: x, y = y, x
            perm.append(NB8.index((x, y)))
        tf.append(perm)
    canon = np.zeros(4 ** 8, np.int32)
    for code in range(4 ** 8):
        d = [(code >> (2 * k)) & 3 for k in range(8)]
        canon[code] = min(sum(d[p[k]] << (2 * k) for k in range(8)) for p in tf)
    uniq = np.unique(canon); comp = np.zeros(4 ** 8, np.int32)
    comp[uniq] = np.arange(1, len(uniq) + 1)          # 0 保留給填充／pass
    return comp[canon], len(uniq) + 1


CANON, NPAT = _canon_table()


def feats(sgf):
    b = Board(19); cells = b._cells; nb = b._nb
    pat = np.zeros(L, np.uint16); dprev = np.full(L, 7, np.uint8); cap = np.zeros(L, np.uint8); lib = np.zeros(L, np.uint8)
    prev = None; n = 0
    for c, xy in MV.findall(sgf):
        if n >= L:
            break
        col = c.lower()
        if len(xy) == 2 and xy != "tt" and ord(xy[0]) - 97 < 19 and ord(xy[1]) - 97 < 19:
            x, y = ord(xy[0]) - 97, ord(xy[1]) - 97
            me = 1 if col == "b" else 255                 # Board 的格值：黑 1、白 255
            code = 0
            for k, (dx, dy) in enumerate(NB8):
                X, Y = x + dx, y + dy
                if 0 <= X < 19 and 0 <= Y < 19:
                    v = cells[Y * 19 + X]; r = 0 if v == 0 else (1 if v == me else 2)
                else:
                    r = 3
                code |= r << (2 * k)
            pat[n] = CANON[code]
            if prev is not None:
                dprev[n] = min(7, max(abs(x - prev[0]), abs(y - prev[1])))
            out = b.play(col, (x, y))
            cap[n] = min(2, out.captured)
            if out.illegal is None or out.illegal == "ko":
                i = y * 19 + x; color = cells[i]
                if color:
                    stack, seen, libs = [i], {i}, set()
                    while stack:
                        for q in nb[stack.pop()]:
                            v = cells[q]
                            if not v:
                                libs.add(q)
                            elif v == color and q not in seen:
                                seen.add(q); stack.append(q)
                    lib[n] = min(4, len(libs))
            prev = (x, y)
        else:
            b.play(col, None); prev = None
        n += 1
    return pat, dprev, cap, lib


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--workers", type=int, default=15); a = ap.parse_args()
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
    res = parallel_map(feats, sgfs + tsg, workers=a.workers, chunksize=500)
    n = len(sgfs)
    st = [np.stack([r[j] for r in res]) for j in range(4)]
    np.savez(OUT / "moves2.npz", pat=st[0][:n], dprev=st[1][:n], cap=st[2][:n], lib=st[3][:n],
             t_pat=st[0][n:], t_dprev=st[1][n:], t_cap=st[2][n:], t_lib=st[3][n:], npat=np.array(NPAT))
    print("完成", n, len(tsg), "pattern 類", NPAT, flush=True)


if __name__ == "__main__":
    main()
