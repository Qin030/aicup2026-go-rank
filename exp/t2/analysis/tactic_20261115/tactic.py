"""R2-11/step-217（事前登錄見 activity）：每局目標方兩個戰術事件（S、G，定義見下方程式）。
S＝非提子自緊氣（本手未提子、落子所屬棋塊 ≥2 子且僅一氣）次數；G＝大塊未應打吃後被提（目標方回合開始已一氣且 ≥5 子的棋塊，本手後仍一氣，對手下一手將其全部提掉）累計子數；
皆為 100×事件量／該局非 pass 手數。用法：
  python exp/t2/analysis/tactic_20261115/tactic.py train  <keys.npz>   （H200：keys＝Train b3 174,180 局的 source、row、color；輸出 tac_train.npy）
  python exp/t2/analysis/tactic_20261115/tactic.py eval                （筆電：Calibration／Validation／測試局，順序同 eval_tokens_se；輸出 tac_eval.npz）"""
import csv, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path.cwd()))
from src.common.board import Board
from src.common.sgf_parser import parse_sgf
from src.common.parallel import parallel_map
csv.field_size_limit(1 << 30)
OUT = Path("exp/t2/analysis/tactic_20261115")


def groups(b):
    cells, nb = b._cells, b._nb; at = [None] * len(cells); out = []
    for root, col in enumerate(cells):
        if not col or at[root] is not None:
            continue
        stones, libs, stack = {root}, set(), [root]
        while stack:
            for q in nb[stack.pop()]:
                if cells[q] == 0:
                    libs.add(q)
                elif cells[q] == col and q not in stones:
                    stones.add(q); stack.append(q)
        g = (col, stones, libs); out.append(g)
        for q in stones:
            at[q] = g
    return out, at


def tac(item):
    sgf, target = item
    p = parse_sgf(sgf)
    if not p.ok:
        return (np.nan, np.nan)
    b = Board(); tc = int(str(target).strip().lower() == "w"); S = G = 0.0; n = 0; ignored = [[], []]; gs, at = groups(b)
    for mv in p.game.moves:
        c = int(mv.color == "w"); oc = 1 - c; me = 255 if c else 1
        endangered = [g for g in gs if g[0] == me and len(g[2]) == 1]
        r = b.play(mv.color, mv.point)
        if r.illegal:
            return (np.nan, np.nan)
        gs, at = groups(b)
        ignored[c] = []
        for g in endangered:
            new = at[next(iter(g[1]))]
            if new is not None and len(new[2]) == 1:
                ignored[c].append(g[1].copy())
        for stones in ignored[oc]:
            if oc == tc and len(stones) >= 5 and all(at[q] is None for q in stones):
                G += len(stones)
        ignored[oc] = []
        if mv.point is not None:
            n += 1
            if c == tc:
                g = at[mv.point[1] * 19 + mv.point[0]]
                if not r.captured and g is not None and len(g[2]) == 1 and len(g[1]) >= 2:
                    S += 1
    return (100 * S / max(n, 1), 100 * G / max(n, 1))


def read_train(keys):
    need = {(str(s), int(r)): i for i, (s, r) in enumerate(keys)}; out = [None] * len(keys)
    for f in sorted(Path("training").glob("train_*.csv")):
        with f.open(encoding="utf-8", newline="") as fh:
            for r_, r in enumerate(csv.DictReader(fh), start=1):
                i = need.get((f.name, r_))
                if i is not None:
                    out[i] = (r["sgf_content"], r["color"])
    assert all(x is not None for x in out); return out


def main():
    mode = sys.argv[1]; W = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 4
    if mode == "train":
        k = np.load(sys.argv[2], allow_pickle=True); keys = list(zip(k["source"], k["row"])); sg = read_train(keys)
        F = np.array(parallel_map(tac, sg, workers=W, chunksize=200), np.float32)
        np.save(OUT / "tac_train.npy", F); print("Train", F.shape, "缺值", int(np.isnan(F[:, 0]).sum()), "S>0", float((F[:, 0] > 0).mean()), "G>0", float((F[:, 1] > 0).mean()), flush=True)
        return
    import importlib.util, pandas as pd
    s = importlib.util.spec_from_file_location("pidj", "exp/t2/analysis/pid_20261110/judge.py"); J = importlib.util.module_from_spec(s); s.loader.exec_module(J)
    games_tab = pd.read_parquet("exp/t2/runs/RUN-R2-04-decode-tta-20x256-s1/scores/calibration_partition_games.parquet")
    kc = [(str(a), int(b)) for a, b in zip(games_tab["source"], games_tab["row"])]; Q = J.cv_questions(); kv = [(str(a), int(b)) for gs, _ in Q[2000:] for a, b in gs]
    M = np.load("exp/t2/analysis/pid_20261110/meta.npz", allow_pickle=True); kt = [(str(M["t_qids"][q]), int(t) + 1) for q, t in zip(M["t_q"], M["t_g"])]
    need = set(kc) | set(kv); sg = {}
    for f in sorted(Path("training").glob("train_*.csv")):
        with f.open(encoding="utf-8", newline="") as fh:
            for r_, r in enumerate(csv.DictReader(fh), start=1):
                if (f.name, r_) in need:
                    sg[(f.name, r_)] = (r["sgf_content"], r["color"])
    rows = {r["question_id"]: r for r in csv.DictReader(open("exp/t2/test_20261104/q/questions.csv", encoding="utf-8"))}
    for q, k in kt:
        r = rows[q]; sg[(q, k)] = (r[f"sgf_{k}"], r[f"color_{k}"])
    out = {}
    for name, ks in (("c", kc), ("v", kv), ("t", kt)):
        out[name] = np.array(parallel_map(tac, [sg[k] for k in ks], workers=W, chunksize=200), np.float32)
        print(name, out[name].shape, "缺值", int(np.isnan(out[name][:, 0]).sum()), "S>0", float((out[name][:, 0] > 0).mean()), "G>0", float((out[name][:, 1] > 0).mean()), flush=True)
    np.savez_compressed(OUT / "tac_eval.npz", **out)


if __name__ == "__main__":
    main()
