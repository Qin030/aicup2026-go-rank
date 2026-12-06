"""HumanSL 特徵的設定檢查、走子習慣計算與 Train 抽取表讀取工具。

``load_config`` 檢查 ``trainfit`` 與 ``run`` 區段。
``movehabit_side`` 由落子座標計算單方 14 個特徵，包含與自己／對手上一手的距離、離邊線位置、
前 50 手統計與非 pass 手數；``movehabit`` 合併目標方與對手方共 28 個值。
``movehabit_matrix`` 對多局平行計算，回傳欄序與 ``MH_COLUMNS`` 相同的陣列。
``_train_tables`` 依設定讀取自己與對手的各批抽取表，核對 SHA-256、局鍵、玩家、等級與執色，
合併後只保留兩方都有手的棋局。此模組供其他程式匯入使用。"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import yaml

from src.common.parallel import parallel_map
from src.common.schema import RANK_TO_ID
from src.common.sgf_parser import parse_sgf
from tools.dataset_audit import file_sha256

MH_NAMES = ["opp_dist_mean", "opp_dist_le1", "opp_dist_le2", "opp_dist_ge8", "own_dist_mean", "line12", "line34", "center",
            "opp_dist_mean_50", "opp_dist_le2_50", "opp_dist_ge8_50", "own_dist_mean_50", "line12_50", "n_moves"]
MH_COLUMNS = [f"own_{n}" for n in MH_NAMES] + [f"opp_{n}" for n in MH_NAMES]
N_HSL = 18                                                                        # 自己 9＋對手 9 個 profile
CONFIG_KEYS = {"train_hsl", "hd", "profiles", "positions_per_game", "num_games", "jlr", "set_model"}
JLR_KEYS = {"per_n", "seed", "lambdas", "folds"}
SET_KEYS = {"hidden", "lr", "batch_size", "max_steps", "eval_every", "patience", "min_delta", "val_fraction", "val_batches",
            "val_batch_size", "val_seed", "seed", "threads"}


class R2TrainFitError(RuntimeError):
    """設定、輸入或 Artifact 不允許執行。"""


# --- 設定 -------------------------------------------------------------------

def load_config(path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    try:
        cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError) as exc:
        raise R2TrainFitError(f"無法讀取設定 {path}：{exc}") from exc
    tf, run = cfg.get("trainfit"), cfg.get("run")
    if not isinstance(tf, dict) or set(tf) != CONFIG_KEYS or not isinstance(run, dict):
        raise R2TrainFitError(f"設定需要 trainfit（鍵 {sorted(CONFIG_KEYS)}）與 run 兩個區段")
    th = tf["train_hsl"]
    if not isinstance(th, dict) or set(th) != {"own", "opponent"} or not all(
            isinstance(th[s], list) and th[s] and all(isinstance(t, dict) and set(t) == {"path", "sha256"} for t in th[s]) for s in th) \
            or len(th["own"]) != len(th["opponent"]):
        raise R2TrainFitError("trainfit.train_hsl 必須是 {own, opponent}，各為等長的 {path, sha256} 清單（同一批棋局的兩方）")
    if not isinstance(tf["hd"], dict) or set(tf["hd"]) != {"input", "data_hash"}:
        raise R2TrainFitError("trainfit.hd 必須是 {input, data_hash}（官方 v1.1）")
    if not isinstance(tf["profiles"], list) or len(tf["profiles"]) != N_HSL // 2 or type(tf["positions_per_game"]) is not int:
        raise R2TrainFitError(f"trainfit.profiles 必須是 {N_HSL // 2} 個 profile、positions_per_game 是整數")
    ng = tf["num_games"]
    if not isinstance(ng, list) or not ng or sorted(set(ng)) != ng or not all(type(k) is int and k > 0 for k in ng):
        raise R2TrainFitError("trainfit.num_games 必須是遞增的正整數清單")
    if not isinstance(tf["jlr"], dict) or set(tf["jlr"]) != JLR_KEYS or not isinstance(tf["set_model"], dict) or set(tf["set_model"]) != SET_KEYS:
        raise R2TrainFitError(f"trainfit.jlr 需要 {sorted(JLR_KEYS)}、trainfit.set_model 需要 {sorted(SET_KEYS)}")
    for k, typ in (("input", str), ("split_dir", str), ("data_kind", str), ("workers", int)):
        if not isinstance(run.get(k), typ) or isinstance(run.get(k), bool):
            raise R2TrainFitError(f"run.{k} 型別應為 {typ.__name__}")
    return tf, run


# --- 特徵 -------------------------------------------------------------------

def movehabit_side(moves: Sequence[tuple[str, tuple[int, int] | None]], side: str) -> list[float]:
    """moves：[(執色, (x, y) 或 None)]；side 'b'／'w'。14 個特徵（``MH_NAMES``；沒有可用手時為 NaN）。"""
    od, sd, lines, idx = [], [], [], []
    last: dict[str, tuple[int, int] | None] = {"b": None, "w": None}
    for t, (c, p) in enumerate(moves):
        if c == side and p is not None:
            o = last["w" if side == "b" else "b"]
            od.append(max(abs(p[0] - o[0]), abs(p[1] - o[1])) if o is not None else np.nan)
            m = last[side]
            sd.append(max(abs(p[0] - m[0]), abs(p[1] - m[1])) if m is not None else np.nan)
            lines.append(min(p[0], p[1], 18 - p[0], 18 - p[1]))
            idx.append(t)
        if p is not None:
            last[c] = p
    if not lines:
        return [np.nan] * len(MH_NAMES)
    oda, sda, la, ia = np.array(od, float), np.array(sd, float), np.array(lines), np.array(idx)

    def stats(mask: np.ndarray) -> tuple[float, ...]:
        o, s_, ln = oda[mask], sda[mask], la[mask]
        o, s_ = o[~np.isnan(o)], s_[~np.isnan(s_)]
        return (o.mean() if len(o) else np.nan, (o <= 1).mean() if len(o) else np.nan, (o <= 2).mean() if len(o) else np.nan,
                (o >= 8).mean() if len(o) else np.nan, s_.mean() if len(s_) else np.nan, (ln <= 1).mean(), ((ln >= 2) & (ln <= 3)).mean(),
                (ln >= 4).mean())
    early = ia < 50
    a = stats(np.ones(len(la), bool))
    b = stats(early) if early.any() else (np.nan,) * 8
    return [float(v) for v in a] + [float(b[0]), float(b[2]), float(b[3]), float(b[4]), float(b[5]), float(len(la))]


def movehabit(item: tuple[str, str]) -> list[float]:
    """（棋譜, 目標執色）→ 28 個值（目標 14＋對手 14，順序同 ``MH_COLUMNS``）；無法解析時全為 NaN。"""
    sgf, color = item
    game = parse_sgf(sgf).game
    if game is None:
        return [np.nan] * len(MH_COLUMNS)
    mv = [(m.color, m.point) for m in game.moves]
    c = color.strip().lower()
    return movehabit_side(mv, c) + movehabit_side(mv, "w" if c == "b" else "b")


def movehabit_matrix(sgfs: Sequence[str], colors: Sequence[str], workers: int | None) -> np.ndarray:
    return np.array(parallel_map(movehabit, list(zip(sgfs, colors)), workers=workers, chunksize=500), dtype=np.float64).reshape(len(sgfs), len(MH_COLUMNS))


# --- Train 抽取表 ----------------------------------------------------------

def _train_tables(tf: dict[str, Any]) -> pd.DataFrame:
    """自己、對手抽取表（各批依設定順序串接）→ 同一局兩方合併，只留兩方都有手的局。"""
    out = {}
    for side in ("own", "opponent"):
        parts = []
        for t in tf["train_hsl"][side]:
            p = Path(t["path"])
            if not p.is_file() or file_sha256(p) != t["sha256"]:
                raise R2TrainFitError(f"Train HumanSL 抽取表不存在或 SHA-256 與設定不符：{p}")
            parts.append(pd.read_parquet(p))
        out[side] = pd.concat(parts, ignore_index=True)
    cols = [f"lp_{p}" for p in tf["profiles"]]
    for side, t in out.items():
        need = {"source", "row", "game_id", "player_id", "rank", "color", "n", *cols}
        if not need <= set(t.columns) or t.duplicated(["source", "row"]).any():
            raise R2TrainFitError(f"Train HumanSL 抽取表（{side}）缺欄位 {sorted(need - set(t.columns))} 或局重複")
    tr = out["own"].merge(out["opponent"], on=["source", "row"], suffixes=("_o", "_p"))
    if len(tr) != len(out["own"]) or len(tr) != len(out["opponent"]) or \
            not (tr[["player_id_o", "rank_o", "color_o"]].to_numpy() == tr[["player_id_p", "rank_p", "color_p"]].to_numpy()).all():
        raise R2TrainFitError("自己與對手的 Train 抽取表不是同一批棋局")
    return tr[(tr["n_o"] > 0) & (tr["n_p"] > 0)].reset_index(drop=True)
