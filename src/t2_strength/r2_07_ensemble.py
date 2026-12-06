"""十級機率的兩個共用函式。

* ``decode_rows``：依判級方式（``argmax`` 或 ``expected_score``，見 ``r2_08_calibration.decode``）把每題十級機率轉成預測等級；
  機率含 NaN 的題目不輸出。
* ``_mean_log``：多個模型（種子）的十級對數機率先轉回機率、等權平均，再取對數；一律以 float64 計算。

``R2EnsembleError`` 是錯誤類別。由 ``cvmerge_20261108/deploy.py``、``comp_20261119/predict_all301.py``、
``mzse_20261120/predict_p16x.py`` 等匯入。"""

from __future__ import annotations

from typing import Any

import numpy as np

from src.common.schema import LEVELS
from src.t2_strength import r2_08_calibration as C


class R2EnsembleError(RuntimeError):
    """設定、輸入或來源 Run 不允許執行。"""


# --- 合併 -------------------------------------------------------------------


def decode_rows(qids: list[str], probs: np.ndarray, how: str) -> tuple[list[dict[str, Any]], np.ndarray]:
    pred = np.full(len(qids), -1, dtype=np.int64)
    for i, p in enumerate(probs):
        if not np.isnan(p).any():
            pred[i] = C.decode(p, how)
    return [{"question_id": q, "pred_rank": LEVELS[int(k)]} for q, k in zip(qids, pred) if k >= 0], pred


# --- 執行 -------------------------------------------------------------------


def _mean_log(logs: list[np.ndarray]) -> np.ndarray:
    """各種子十級對數後驗 → 等權平均機率的對數；任一種子缺值的題目為 NaN（種子共用同一組題目與盤面）。
    一律以 float64 計算：float32 輸入時 exp(−110) 會下溢成 0，1e-300 的下限也無法以 float32 表示，結果變成 −inf。"""
    return np.log(np.clip(np.mean([np.exp(np.asarray(v, dtype=np.float64)) for v in logs], axis=0), 1e-300, None))
