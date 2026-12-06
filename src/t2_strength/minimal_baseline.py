"""題目讀取與執行環境資訊的共用工具。

``load_questions`` 核對題目與 Manifest，讀取官方格式的題目，並另外載入答案。
``environment`` 收集 Python、Torch 與 CUDA 資訊。本模組供訓練與評估程式匯入使用。"""

from __future__ import annotations

import csv
import json
import platform
from pathlib import Path
from typing import Any

   
import torch

from tools.dataset_audit import (ANSWER_KEY, QUESTION_MANIFEST, AuditInputError, file_sha256, load_partition,
                                 read_partition_games, resolve_inputs, workers_arg)


class BaselineError(RuntimeError):
    """輸入不一致或 Run 目錄狀態不允許。"""


# --- 資料 -------------------------------------------------------------------


def load_questions(qdir: Path, split_manifest: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, str], dict[str, Any]]:
    """官方格式題目＋答案。題目必須出自同一份切分（split_hash 相同）且是 R2 題。"""
    try:
        qm = json.loads((qdir / QUESTION_MANIFEST).read_text(encoding="utf-8"))
        with (qdir / "questions.csv").open(encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh, strict=True))
        answers = [json.loads(line) for line in (qdir / ANSWER_KEY).read_text(encoding="utf-8").splitlines() if line]
    except (OSError, json.JSONDecodeError, csv.Error) as exc:
        raise BaselineError(f"無法讀取題目 {qdir}：{exc}") from exc
    # 題目或答案在出題後被改，就不是 Manifest（questions_hash）描述的那一份；Resume 時會拿新題目的分數比舊 Best。
    for name in ("questions.csv", ANSWER_KEY):
        want = (qm.get("files") or {}).get(name)
        if not want or file_sha256(qdir / name) != want:
            raise BaselineError(f"{name} 與 {QUESTION_MANIFEST} 記錄的 SHA-256 不符或未記錄：題目檔在出題後被改動")
    if qm.get("task") != "R2":
        raise BaselineError(f"題目是 {qm.get('task')!r} 的，不是 R2")
    if qm.get("split_hash") != split_manifest.get("split_hash"):
        raise BaselineError("題目與切分的 split_hash 不同：題目必須出自同一份切分")
    for r in rows:
        r["num_games"] = int(r["num_games"])
    truth = {a["question_id"]: a["answer"] for a in answers}
    return rows, truth, qm


# --- Run 紀錄 ---------------------------------------------------------------


def environment() -> dict[str, Any]:
    cuda = torch.cuda.is_available()
    return {"python": platform.python_version(), "platform": platform.platform(), "torch": torch.__version__,
            "cuda_available": cuda, "cuda_runtime": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0) if cuda else None}
