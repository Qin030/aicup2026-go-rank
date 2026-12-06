"""官方資料的 Schema 常數，包含十級順序、訓練欄位、執色與檔名規則。

等級強弱依 ``LEVELS`` 的索引比較；``rank_from_train_filename`` 從訓練檔名取出合法等級。"""

from __future__ import annotations

import re

# 官方十級順序（弱 → 強）。**只能用索引比較強弱，絕不用字串排序**（A<B<C<D 會被弄反）。
# 等級順序依官方教學 notebook。
# tools/score_local.py 使用相同的等級順序。
LEVELS: tuple[str, ...] = ("D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D")
RANK_TO_ID: dict[str, int] = {lv: i for i, lv in enumerate(LEVELS)}

# 訓練集（兩題共用同一份）
TRAIN_COLUMNS: tuple[str, ...] = ("player_id", "game_id", "rank", "color", "sgf_content")
COLORS: tuple[str, ...] = ("B", "W")

# 訓練檔名為 train_<等級>.csv，稽核時會逐列核對 rank 欄。
TRAIN_FILE_RE = re.compile(r"^train_(?P<rank>[^/\\]+)\.csv$")


def rank_from_train_filename(name: str) -> str | None:
    """``train_3D.csv -> "3D"``；檔名不符或等級不在十級內回 None。"""
    m = TRAIN_FILE_RE.match(name)
    if not m:
        return None
    rank = m.group("rank")
    return rank if rank in RANK_TO_ID else None
