"""十級機率的判級函式 ``decode`` 與相關常數。

``decode(p, how)``：``argmax`` 取機率最高的等級；``expected_score`` 依比賽計分（正確 1、相鄰一級 e^-1、其他 0）
取期望得分最高的等級 ``argmax_k p_k + e^-1 (p_{k-1} + p_{k+1})``，邊界外機率為 0。平手規則見函式說明。
由 ``r2_07_ensemble.py``、``mzse_20261120/tl_h200.py`` 等匯入；本模組沒有命令列入口。"""

from __future__ import annotations

import math

import numpy as np

from tools.dataset_audit import (ANSWER_KEY, AuditInputError, file_sha256, load_partition, read_partition_games,
                                 resolve_inputs)

FIT_PARTITION = "calibration"
NEIGHBOR_WEIGHT = math.exp(-1)          # 官方 R2 計分：相鄰一級得 e^-1
TIE_DIGITS = 12                         # 與 tools/ensemble_submit.TIE_DIGITS 相同：四捨五入到 1e-12 再比


class R2CalibrationError(RuntimeError):
    """設定、輸入或 Run 的狀態不允許執行。"""


# --- 校準、合併、判級 -------------------------------------------------------


def decode(p: np.ndarray, how: str) -> int:
    """十級機率 → 官方索引。平手規則與提交工具 tools/ensemble_submit.r2_decode 相同：主準則與另一準則都先四捨五入到
    1e-12，主準則平手比另一準則，仍平手取較小索引。"""
    if how not in ("argmax", "expected_score"):
        raise R2CalibrationError(f"未知的判級方式：{how!r}")
    p = np.asarray(p, dtype=np.float64)
    left = np.concatenate([[0.0], p[:-1]])                  # p_{k-1}，邊界外為 0
    right = np.concatenate([p[1:], [0.0]])                  # p_{k+1}
    e = p + NEIGHBOR_WEIGHT * (left + right)
    q = lambda x: round(float(x), TIE_DIGITS)               # noqa: E731
    main, other = (p, e) if how == "argmax" else (e, p)
    return min(range(len(p)), key=lambda k: (-q(main[k]), -q(other[k]), k))
