"""依切分讀取棋局的共用函式。

``partition_games`` 讀取訓練 CSV 與切分 Manifest，核對資料來源後依指定切分分組，
回傳 Manifest 與各切分的棋譜、執色、等級及棋局定位；只保留官方十級標籤的棋局。
本模組供其他程式匯入使用。"""

from __future__ import annotations

from pathlib import Path
from typing import Any


from src.common.schema import RANK_TO_ID
from tools.dataset_audit import (ANSWER_KEY, AuditInputError, file_sha256, load_partition, read_partition_games,
                                 resolve_inputs)


# --- 資料 -------------------------------------------------------------------

def partition_games(input_dir: str, split_dir: Path, data_kind: str, partitions: tuple[str, ...]
                    ) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]]]:
    """一次讀過訓練 CSV，取出各切分的棋局（棋譜原文、執色、等級）。"""
    files = resolve_inputs([input_dir])
    wanted: dict[tuple[str, int], dict[str, str]] = {}
    owner: dict[tuple[str, int], str] = {}
    split_manifest: dict[str, Any] = {}
    for part in partitions:
        split_manifest, w, _ = load_partition(split_dir, task="r2", data_kind=data_kind, partition=part, files=files)
        wanted.update(w)
        owner.update({k: part for k in w})
    records, sgf = read_partition_games(files, wanted, game_key=False)
    out: dict[str, list[dict[str, Any]]] = {p: [] for p in partitions}
    for r in records:
        if r["rank"] in RANK_TO_ID:
            key = (r["source"], r["row"])
            out[owner[key]].append({"sgf_content": sgf[key], "color": r["color"], "rank": r["rank"],
                                    "player_id": r["player_id"], "game_id": r["game_id"]})
    return split_manifest, out
