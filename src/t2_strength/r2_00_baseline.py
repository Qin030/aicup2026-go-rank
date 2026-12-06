"""SE 訓練與打分共用的小工具（取自官方棋力預測 Baseline 的本機實作）。

* ``GameTexts``：大量 SGF 原文存成一段 bytes＋位移，DataLoader 的 worker 不會逐頁複製每個字串。
* ``autocast``：依精度設定（``fp32``／``bf16``）啟用混合精度。
* ``resolve_device``、``_git``、``_write_json``：裝置選擇、記錄 git 版本、寫 JSON。
* ``TRAIN_PARTITION``／``SELECTION_PARTITION``：擬合只用 Train，模型選擇只用 Pilot。

本模組沒有命令列入口。"""

from __future__ import annotations

import contextlib
import json
import subprocess
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch


PRECISIONS = ("fp32", "bf16")
TRAIN_PARTITION = "train"              # 擬合只用 Train；Pilot／Calibration／Validation／Holdout 都不得參與擬合
SELECTION_PARTITION = "pilot"          # R2 的 Best／Epoch 選擇只用 Pilot


class R2BaselineError(RuntimeError):
    """輸入不一致、設定不合法或 Run 目錄狀態不允許。"""


# --- 特徵 -------------------------------------------------------------------


class GameTexts:
    """大量 SGF 原文存成一段 bytes＋位移：DataLoader fork 出的 worker 不會因參照計數而逐頁複製每個字串。"""

    def __init__(self, texts: Sequence[str]):
        encoded = [t.encode("utf-8") for t in texts]
        self.offsets = np.zeros(len(encoded) + 1, dtype=np.int64)
        np.cumsum([len(b) for b in encoded], out=self.offsets[1:])
        self.blob = b"".join(encoded)

    def __len__(self) -> int:
        return len(self.offsets) - 1

    def __getitem__(self, i: int) -> str:
        return self.blob[self.offsets[i]:self.offsets[i + 1]].decode("utf-8")


# --- 模型 -------------------------------------------------------------------


def autocast(device: torch.device, precision: str) -> contextlib.AbstractContextManager:
    if precision == "bf16":
        return torch.autocast(device_type=device.type, dtype=torch.bfloat16)
    return contextlib.nullcontext()


# --- Run 紀錄 ---------------------------------------------------------------

def _git(*args: str) -> str | None:
    try:
        return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip() or None
    except (OSError, subprocess.CalledProcessError):
        return None


def _write_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def resolve_device(name: str) -> torch.device:
    """指定 ``cuda:N`` 時同時設為目前裝置；顯存統計與同步另外都明確帶入 device。"""
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(name)
    if device.type == "cuda" and device.index is not None:
        torch.cuda.set_device(device)
    return device
