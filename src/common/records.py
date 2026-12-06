"""命名空間與本機紀錄目錄的對應表 ``NAMESPACES``（模式 → 本機命名空間目錄、紀錄目錄）。
由 ``tools/score_local.py`` 讀取批准紀錄時用來找到 ``activity.jsonl`` 的位置。"""

from __future__ import annotations


# 模式 → 本機命名空間目錄 → records 目錄（相對專案根）
NAMESPACES: dict[str, tuple[str, str]] = {
    "W1": ("exp/common/week1", "records/common/week1"),
    "R1": ("exp/t1", "records/t1"),
    "R2": ("exp/t2", "records/t2"),
    "JOINT": ("exp/joint", "records/joint"),
}
