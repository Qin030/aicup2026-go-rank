"""R2-11/step-86 前處理：訓練集 100 萬局＋官方測試題 10,000 局的落子序列（雙方、含 pass），供單局玩家辨識編碼器。
輸出 moves.npz：
  訓練集：pos (N, L) uint16（0..360 落點、361 pass、362 填充）、who (N, L) uint8（1＝該局目標方的手）、
          n_moves、color（目標方 0＝黑 1＝白）、hd（v1.1，依 (source, row) 對齊並核對 game_id）、player（索引）、
          rank（官方 LEVELS 索引）、part（partition 代碼）、src、row；players、parts、sources 字串表。
  測試題：t_pos、t_who、t_n、t_color、t_hd、t_q（題號字串表索引）、t_g（題內第幾局，0 起）；t_qids。
只讀棋譜與切分表，不讀任何題目正解。用法（H200 或筆電）：python exp/t2/analysis/pid_20261110/prep.py [--limit N]"""
import argparse, csv, re, sys
from pathlib import Path
import numpy as np
csv.field_size_limit(1 << 30)
LEVELS = ['D', 'C', 'B', 'A', '1D', '2D', '3D', '4D', '5D', '6D']
L = 320
PASS, PAD = 361, 362
MV = re.compile(r';([BW])\[([a-t]{0,2})\]')
HD = re.compile(r'HD\[(\d+)\]')
OUT = Path("exp/t2/analysis/pid_20261110")


def encode(sgf, color):
    """color：目標方 'b'／'w'。回傳 (pos[L], who[L], n)；超過 L 手截斷。"""
    pos = np.full(L, PAD, np.uint16); who = np.zeros(L, np.uint8)
    n = 0
    for c, xy in MV.findall(sgf):
        if n >= L:
            break
        if len(xy) == 2 and xy != "tt":
            x, y = ord(xy[0]) - 97, ord(xy[1]) - 97
            p = y * 19 + x if 0 <= x < 19 and 0 <= y < 19 else PASS
        else:
            p = PASS
        pos[n] = p; who[n] = 1 if c.lower() == color else 0
        n += 1
    return pos, who, n


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--limit", type=int, default=0); a = ap.parse_args()
    import pandas as pd
    asg = pd.read_csv("data/splits/r2/assignments.csv", dtype=str)
    meta = {(s, int(r)): (g, p, rk, pt) for s, r, g, p, rk, pt in zip(asg["source"], asg["row"], asg["game_id"], asg["player_id"], asg["rank"], asg["partition"])}
    players = sorted(set(asg["player_id"])); pidx = {p: i for i, p in enumerate(players)}
    parts = sorted(set(asg["partition"])); ptx = {p: i for i, p in enumerate(parts)}
    files = sorted(Path("training").glob("train_*.csv")); sources = [f.name for f in files]
    P, W, NM, COL, HDs, PL, RK, PT, SRC, ROW = [], [], [], [], [], [], [], [], [], []
    for si, f in enumerate(files):
        f11 = Path("training_v1.1") / f.name
        with f.open(encoding="utf-8", newline="") as fh, f11.open(encoding="utf-8", newline="") as fh11:
            for i, (r, r11) in enumerate(zip(csv.DictReader(fh), csv.DictReader(fh11)), start=1):
                if a.limit and i > a.limit:
                    break
                g, p, rk, pt = meta[f.name, i]
                assert r["game_id"] == g == r11["game_id"] and r["player_id"] == p, (f.name, i)
                col = r["color"].strip().lower(); assert col in ("b", "w")
                pos, who, n = encode(r["sgf_content"], col)
                m = HD.search(r11["sgf_content"])
                P.append(pos); W.append(who); NM.append(n); COL.append(0 if col == "b" else 1); HDs.append(int(m.group(1)) if m else -1)
                PL.append(pidx[p]); RK.append(LEVELS.index(rk)); PT.append(ptx[pt]); SRC.append(si); ROW.append(i)
        print("讀完", f.name, len(P), flush=True)
    # 官方測試題（筆電 exp/t2/test_20261104/q；容器 /mnt/aicup/test_20261104/q）
    qcsv = next(p for p in (Path("/mnt/aicup/test_20261104/q/questions.csv"), Path("exp/t2/test_20261104/q/questions.csv")) if p.exists())
    tP, tW, tN, tC, tH, tQ, tG, qids = [], [], [], [], [], [], [], []
    with qcsv.open(encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            qi = len(qids); qids.append(r["question_id"])
            for k in range(int(r["num_games"])):
                sgf, col = r[f"sgf_{k + 1}"], r[f"color_{k + 1}"].strip().lower()
                pos, who, n = encode(sgf, col); m = HD.search(sgf)
                tP.append(pos); tW.append(who); tN.append(n); tC.append(0 if col == "b" else 1); tH.append(int(m.group(1)) if m else -1); tQ.append(qi); tG.append(k)
    NM = np.array(NM)
    print("訓練局", len(P), "手數中位數", int(np.median(NM)), "截斷比例", float(np.mean(NM >= L)), "測試局", len(tP), "題", len(qids), flush=True)
    np.savez(OUT / ("moves.npz" if not a.limit else "moves_small.npz"),
             pos=np.stack(P), who=np.stack(W), n_moves=NM.astype(np.int16), color=np.array(COL, np.uint8), hd=np.array(HDs, np.int8),
             player=np.array(PL, np.int32), rank=np.array(RK, np.int8), part=np.array(PT, np.uint8), src=np.array(SRC, np.uint8), row=np.array(ROW, np.int32),
             players=np.array(players), parts=np.array(parts), sources=np.array(sources),
             t_pos=np.stack(tP), t_who=np.stack(tW), t_n=np.array(tN, np.int16), t_color=np.array(tC, np.uint8), t_hd=np.array(tH, np.int8),
             t_q=np.array(tQ, np.int32), t_g=np.array(tG, np.int16), t_qids=np.array(qids))


if __name__ == "__main__":
    main()
