"""評估集與測試題的 HumanSL 輸入表 b3_20261108/tables.npz（分支二 token 的來源；oppset_20261114/export_tokens.py、oppjoint_20261112/a_joint.py 讀）。
三個分區：c＝Calibration 切分的全部棋局（局序＝evalset.py build 寫出的 Calibration 局表）、v＝Validation 4,000 題、t＝官方測試 800 題。
每盤：HumanSL 自己／對手兩方 9 種段位設定的平均 log 機率與手數（own_*、nown_*、opp_*、nopp_*）、HD、目標方是否執白、走子習慣
（r2_11_trainfit.movehabit_matrix）；每題：所含棋局的索引（g_*）。
輸入：第 5.1 節的切分、題目與測試題（exp/t2/test_20261104/q）；evalset.py build 的 Calibration 局表與 hd_validation.json；
第 5.2 節評估端 HumanSL 抽取 Run（Calibration 兩個 Run 的路徑寫在 configs/experiments/R2-07-final-p7s.yaml 的 hsl、hsl_opponent）。
用法（repo 根目錄）：python exp/t2/analysis/b3_20261108/run.py"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path.cwd()))
from src.t2_strength import r2_07_final as F, r2_11_trainfit as T
from tools.dataset_audit import load_partition, read_partition_games, resolve_inputs

OUT = Path("exp/t2/analysis/b3_20261108")
GAMES_TAB = Path("exp/t2/runs/RUN-R2-04-decode-tta-20x256-s1/scores/calibration_partition_games.parquet")
fin, run = F.load_config(Path("configs/experiments/R2-07-final-p7s.yaml"))
sm = json.loads((Path(fin["data"]["split_dir"]) / "split_manifest.json").read_text(encoding="utf-8"))
vrows, vqm = F._questions_meta(Path("data/splits/r2/questions_validation"), sm)
assert vqm["partition"] == "validation" and len(vrows) == 4000
HDV = json.loads(Path("exp/t2/analysis/hslft_20261108/hd_validation.json").read_text(encoding="utf-8"))
_sgf_hd = {r[f"sgf_{k}"]: HDV[r["question_id"]][k - 1] for r in vrows for k in range(1, r["num_games"] + 1)}   # Validation 棋譜出自 v1.0、沒有 HD
_real_hd = F._hd_of
F._hd_of = lambda sgf: _sgf_hd[sgf] if sgf in _sgf_hd else _real_hd(sgf)


def tables():
    p = OUT / "tables.npz"
    games_tab = pd.read_parquet(GAMES_TAB)
    pos = {(s, int(r)): i for i, (s, r) in enumerate(zip(games_tab["source"], games_tab["row"]))}
    akey = Path(fin["data"]["calibration_questions_dir"]) / "answer_key.jsonl"
    cal_games = [[pos[(g["source"], int(g["row"]))] for g in json.loads(line)["games"]]
                 for line in akey.read_text(encoding="utf-8").splitlines() if line]
    trows, tqm = F._questions_meta(Path("exp/t2/test_20261104/q"), sm)
    own_c, own_v, _ = F._hsl_tables(fin, Path("exp/t2/runs/RUN-R2-11-hslall-validation"), vqm, sm, games_tab, vrows, "own")
    opp_c, opp_v, _ = F._hsl_tables(fin, Path("exp/t2/runs/RUN-R2-11-hslopp-all-validation"), vqm, sm, games_tab, vrows, "opponent")
    _, own_t, _ = F._hsl_tables(fin, Path("exp/t2/test_20261104/hslall"), tqm, sm, games_tab, trows, "own")
    _, opp_t, _ = F._hsl_tables(fin, Path("exp/t2/test_20261104/hsloppall"), tqm, sm, games_tab, trows, "opponent")
    files = resolve_inputs([run["input"]])
    _, wanted, _ = load_partition(Path(fin["data"]["split_dir"]), task="r2", data_kind=run["data_kind"], partition="calibration", files=files)
    keys = list(zip(games_tab["source"], games_tab["row"].astype(int)))
    _, sgf = read_partition_games(files, {k: wanted[k] for k in keys}, game_key=False)
    mh_c = T.movehabit_matrix([sgf[k] for k in keys], list(games_tab["color"]), 4); del sgf

    def qparts(rows):
        tx = [r[f"sgf_{k}"] for r in rows for k in range(1, r["num_games"] + 1)]; col = [r[f"color_{k}"] for r in rows for k in range(1, r["num_games"] + 1)]
        g, s0 = [], 0
        for r in rows:
            g.append(list(range(s0, s0 + r["num_games"]))); s0 += r["num_games"]
        return tx, col, g
    vt, vc, vg = qparts(vrows); tt, tc, tg = qparts(trows)
    mh_v = T.movehabit_matrix(vt, vc, 4); mh_t = T.movehabit_matrix(tt, tc, 4)
    res = {"own_c": own_c[0], "nown_c": own_c[1], "opp_c": opp_c[0], "nopp_c": opp_c[1], "hd_c": F._calibration_hd(fin["hsl_opponent"]["hd"], games_tab),
           "white_c": games_tab["color"].str.strip().str.lower().eq("w").to_numpy(), "mh_c": mh_c,
           "own_v": own_v[0], "nown_v": own_v[1], "opp_v": opp_v[0], "nopp_v": opp_v[1], "hd_v": np.array([F._hd_of(x) for x in vt]),
           "white_v": np.array([c.strip().lower() == "w" for c in vc]), "mh_v": mh_v,
           "own_t": own_t[0], "nown_t": own_t[1], "opp_t": opp_t[0], "nopp_t": opp_t[1], "hd_t": np.array([F._hd_of(x) for x in tt]),
           "white_t": np.array([c.strip().lower() == "w" for c in tc]), "mh_t": mh_t,
           "g_c": np.array(cal_games, dtype=object), "g_v": np.array(vg, dtype=object), "g_t": np.array(tg, dtype=object)}
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(p, **res); print("完成", p, flush=True)


if __name__ == "__main__":
    tables()
