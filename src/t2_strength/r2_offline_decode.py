"""兩個共用小工具：``_SHA``（64 位小寫十六進位 SHA-256 的格式檢查）與錯誤類別 ``R2OfflineError``。
由 ``r2_07_final.py``、``r2_11_humansl.py`` 匯入。"""

from __future__ import annotations

import re


_SHA = re.compile(r"[0-9a-f]{64}")


class R2OfflineError(RuntimeError):
    """設定、輸入或來源 Run 不允許執行。"""
