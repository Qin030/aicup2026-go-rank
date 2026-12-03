"""官方資料 Schema 常數（`docs/official_spec_audit.md` §2–3）。R1、R2、Joint 共用唯一一份。

十級順序 ``TUTORIAL_VERIFIED``（教學 notebook），官網原文同序。訓練集檔名、欄位、等級與執色
已以官方 v1.0 實檔核對（``DATA_VERIFIED``，2026-10-13，`docs/dataset_audit.md`）；測試集欄位待 2026-11-04 發布後核對。
"""

from __future__ import annotations

import re

# 官方十級順序（弱 → 強）。**只能用索引比較強弱，絕不用字串排序**（A<B<C<D 會被弄反）。
# 來源：AICup-2026-Tutorial-main/rank-prediction.ipynb cell 2（TUTORIAL_VERIFIED）。
# tools/score_local.py 有同值副本，由 tests/smoke/test_data_audit_t2.py 鎖定兩者一致。
LEVELS: tuple[str, ...] = ("D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D")
RANK_TO_ID: dict[str, int] = {lv: i for i, lv in enumerate(LEVELS)}

# 訓練集（兩題共用同一份）
TRAIN_COLUMNS: tuple[str, ...] = ("player_id", "game_id", "rank", "color", "sgf_content")
COLORS: tuple[str, ...] = ("B", "W")

# README 寫 ``train_D.csv ... train_6D.csv``；2026-10-13 全量稽核確認十檔的檔名與 rank 欄一致（稽核仍逐列檢查）。
TRAIN_FILE_RE = re.compile(r"^train_(?P<rank>[^/\\]+)\.csv$")


def rank_from_train_filename(name: str) -> str | None:
    """``train_3D.csv -> "3D"``；檔名不符或等級不在十級內回 None。"""
    m = TRAIN_FILE_RE.match(name)
    if not m:
        return None
    rank = m.group("rank")
    return rank if rank in RANK_TO_ID else None
