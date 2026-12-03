"""評估集（Calibration 2,000 題＋Validation 4,000 題＝6,000 題）的題目資料與 Calibration 局表：只由第 5.1 節的切分、出題結果與官方訓練集（v1.0、v1.1）計算。
build 寫出三個檔（後續步驟固定從這些路徑讀）：
  exp/t2/runs/RUN-R2-04-decode-tta-20x256-s1/scores/calibration_partition_games.parquet
      Calibration 切分的全部棋局（欄位 source、row、game_id、player_id、rank、color；局序＝read_partition_games 的回讀順序，只留十級標籤的局）。
  exp/t2/analysis/hslft_20261108/hd_validation.json
      Validation 每題各盤的讓子數 HD（題號 → 清單；Validation 題目出自 v1.0 棋譜、沒有 HD，以 (source, game_id) 從 v1.1 對回）。
  exp/t2/analysis/evalset_20261203/evalset.npz
      6,000 題（Calibration 在前、Validation 在後，各依 answer_key 題序）：qids、y（十級標籤）、n（局數）、player（第一盤的玩家）、
      fold（玩家五折，r2_11_humansl.player_folds）、is_val、hd（各題 HD 串接）與 hd_start（各題在 hd 的起點）、white（目標方執白）、
      tl（測試型題目：每盤 HD≤1）。
load() 讀 evalset.npz，回傳 dict（另加 hd_q：每題 HD 陣列的清單）。
用法（repo 根目錄）：python exp/t2/analysis/evalset_20261203/evalset.py build"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path.cwd()))
from src.common.schema import RANK_TO_ID
from src.t2_strength import r2_07_final as F, r2_11_humansl as H
from tools.dataset_audit import load_partition, read_partition_games, resolve_inputs

OUT = Path("exp/t2/analysis/evalset_20261203")
SPLIT = Path("data/splits/r2")
GAMES_TAB = Path("exp/t2/runs/RUN-R2-04-decode-tta-20x256-s1/scores/calibration_partition_games.parquet")
HD_VAL = Path("exp/t2/analysis/hslft_20261108/hd_validation.json")
HD_SPEC = {"input": "training_v1.1", "data_hash": "3739c08105a3d69bb4f111c7394a1958fb0343cf0f6373245b4d2003142279c1"}   # 同 R2-07-final-p7s.yaml 的 hsl_opponent.hd


def _answer_key(part):
    return [json.loads(line) for line in (SPLIT / f"questions_{part}" / "answer_key.jsonl").read_text(encoding="utf-8").splitlines() if line]


def _questions(part):
    import csv
    csv.field_size_limit(1 << 30)
    with (SPLIT / f"questions_{part}" / "questions.csv").open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def build():
    files = resolve_inputs(["training"])
    _, wanted, _ = load_partition(SPLIT, task="r2", data_kind="real", partition="calibration", files=files)
    records, _ = read_partition_games(files, wanted, game_key=False)
    records = [r for r in records if r["rank"] in RANK_TO_ID]
    GAMES_TAB.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([{"source": r["source"], "row": r["row"], "game_id": r["game_id"], "player_id": r["player_id"],
                   "rank": r["rank"], "color": r["color"]} for r in records]).to_parquet(GAMES_TAB, index=False)
    print("Calibration 局表", len(records), "局 →", GAMES_TAB, flush=True)

    asg = pd.read_csv(SPLIT / "assignments.csv", dtype=str)
    gid = {(s, int(r)): g for s, r, g in zip(asg["source"], asg["row"], asg["game_id"])}
    pid = {(s, int(r)): p for s, r, p in zip(asg["source"], asg["row"], asg["player_id"])}
    keys = {part: _answer_key(part) for part in ("calibration", "validation")}
    for part in keys:
        assert [a["question_id"] for a in keys[part]] == [r["question_id"] for r in _questions(part)], f"{part} 的 answer_key 與 questions.csv 題序不同"
    games = [(g["source"], int(g["row"])) for part in keys for a in keys[part] for g in a["games"]]
    hd_all = F._calibration_hd(HD_SPEC, pd.DataFrame({"source": [s for s, _ in games], "game_id": [gid[k] for k in games]}))
    hd_q, s = [], 0
    for part in keys:
        for a in keys[part]:
            hd_q.append(np.asarray(hd_all[s:s + len(a["games"])], dtype=float)); s += len(a["games"])
    assert s == len(games)
    nc = len(keys["calibration"])
    HD_VAL.parent.mkdir(parents=True, exist_ok=True)
    HD_VAL.write_text(json.dumps({a["question_id"]: [int(h) for h in hq] for a, hq in zip(keys["validation"], hd_q[nc:])}), encoding="utf-8")

    rows = _questions("calibration") + _questions("validation")
    allk = keys["calibration"] + keys["validation"]
    player = np.array([pid[a["games"][0]["source"], int(a["games"][0]["row"])] for a in allk])
    res = {"qids": np.array([a["question_id"] for a in allk]), "y": np.array([RANK_TO_ID[a["answer"]] for a in allk]),
           "n": np.array([len(a["games"]) for a in allk]), "player": player, "fold": H.player_folds(player, 5),
           "is_val": np.r_[np.zeros(nc, bool), np.ones(len(allk) - nc, bool)],
           "hd": np.concatenate(hd_q), "hd_start": np.cumsum([0] + [len(h) for h in hd_q]),
           "white": np.array([r["color_1"].strip().lower() == "w" for r in rows], float),
           "tl": np.array([h.max() <= 1 for h in hd_q])}
    OUT.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "evalset.npz", **res)
    print("評估集", len(allk), "題（Calibration", nc, "）；測試型", int(res["tl"].sum()), "題 →", OUT / "evalset.npz", flush=True)


def load():
    z = dict(np.load(OUT / "evalset.npz"))
    z["hd_q"] = [z["hd"][a:b] for a, b in zip(z["hd_start"][:-1], z["hd_start"][1:])]
    return z


if __name__ == "__main__":
    if sys.argv[1:] == ["build"]:
        build()
    else:
        raise SystemExit(__doc__)
