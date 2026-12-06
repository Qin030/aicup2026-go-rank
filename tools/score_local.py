#!/usr/bin/env python3
"""提交檔格式檢查與 Holdout 批准檢查的共用函式，供 ``tools/ensemble_submit.py``、``tools/dataset_audit.py`` 匯入。

* ``validate_submission``：檢查提交檔的欄位、題號、public／private 題數與預測值，不需要正解。
* ``require_holdout_approval``：出 Holdout 題目前，確認本機紀錄中有對應的人工批准。
* 十級標籤一律依官方順序 ``LEVELS``（D、C、B、A、1D～6D），不以字串排序。

本模組沒有命令列入口。"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common.records import NAMESPACES as NAMESPACE_DIRS  # noqa: E402

# --- 官方十級順序 -----------------------------------------------------------
# 來源：AICup-2026-Tutorial-main/rank-prediction.ipynb cell 2（TUTORIAL_VERIFIED）

LEVELS: tuple[str, ...] = ("D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D")
RANK_TO_ID: dict[str, int] = {lv: i for i, lv in enumerate(LEVELS)}

# 計分器版本。公式或十級順序一改就必須換版本，舊分數不得沿用。
METRIC_VERSION = "local.v1.tutorial_verified.2026-10-11"

R1_TOP_K = 5
# 官方：public 與 private 各 400 題，合計 800 列
OFFICIAL_POOL_SIZE = 400
# 題目／玩家 ID 的測試集前綴。pub_ 題只能填 pub_p_ 玩家（官方 README 明文）。
POOL_PREFIXES = ("pub_", "priv_")

R1_REQUIRED_COLUMNS = ["question_id"] + [f"top_{i}" for i in range(1, R1_TOP_K + 1)]
R2_REQUIRED_COLUMNS = ["question_id", "pred_rank"]


class ScoringError(ValueError):
    """計分或格式違規。絕不靜默吞掉。"""


# --- 題號池別 ---------------------------------------------------------------


def pool_of(identifier: str) -> str | None:
    """取出 ``pub_`` / ``priv_`` 池別；無前綴回傳 None（本機驗證題常無前綴）。"""
    for p in POOL_PREFIXES:
        if identifier.startswith(p):
            return p.rstrip("_")
    return None


# --- 讀檔 -------------------------------------------------------------------

def read_csv_rows(path: str | Path) -> tuple[list[str], list[dict[str, str]]]:
    p = Path(path)
    if not p.exists():
        raise ScoringError(f"找不到檔案：{p}")
    with p.open("r", encoding="utf-8-sig", newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames is None:
            raise ScoringError(f"{p} 沒有表頭")
        rows = [dict(r) for r in reader]
    return list(reader.fieldnames), rows


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --- 事件與批准（只讀、不建目錄） ------------------

def read_events(path: Path) -> list[dict[str, Any]]:
    """讀一條 JSONL 事件流；檔案不存在回傳空清單。"""
    if not path.is_file():
        return []
    out: list[dict[str, Any]] = []
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            e = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ScoringError(f"{path} 第 {i} 行不是 JSON：{exc}") from exc
        if isinstance(e, dict):
            out.append(e)
    return out


def approval_kinds(root: Path, mode: str, approval_id: str) -> set[str] | None:
    """該命名空間**本機** activity 中這個批准 ID 的 ``approves``；找不到批准事件回傳 None。"""
    evs = [e for e in read_events(root / NAMESPACE_DIRS[mode][0] / "activity.jsonl")
           if e.get("action") == "human_approval_granted" and e.get("approval_id") == approval_id]
    if not evs:
        return None
    return {str(k) for e in evs for k in (e.get("approves") or [])}


# --- Holdout 開封 -------------------------------------------
# 出 Holdout 題目前的批准檢查。這是防呆、不是沙盒：自己寫程式讀 assignments.csv，或把正解檔搬離 question_manifest.json，工具都攔不到。
HOLDOUT_PARTITION = "holdout"
APPROVE_HOLDOUT = "holdout"
HOLDOUT_MODES = {"R1": ("R1", "JOINT"), "R2": ("R2", "JOINT")}     # JOINT 開 R2 Holdout 也計入 R2 的三次


def require_holdout_approval(root: Path, mode: str | None, task: str, approval_id: str | None) -> set[str]:
    """Holdout 的批准：模式須能開這一題、批准事件在該命名空間且 ``approves`` 含 ``holdout``。不通過即拋錯。"""
    if not mode or not approval_id:
        raise ScoringError(f"這是 {task} 的 Holdout：須 --mode 與 --approval（approves 含 {APPROVE_HOLDOUT}，"
                           f"專案規則）；未批准不讀正解")
    if mode not in HOLDOUT_MODES[task]:
        raise ScoringError(f"{mode} 模式不能開 {task} 的 Holdout（只限 {'／'.join(HOLDOUT_MODES[task])}）")
    kinds = approval_kinds(root, mode, approval_id)
    if kinds is None:
        raise ScoringError(f"{approval_id} 不是 {mode} 命名空間的使用者批准（本機 activity 找不到 human_approval_granted）")
    if APPROVE_HOLDOUT not in kinds:
        raise ScoringError(f"{approval_id} 的 approves 不含 {APPROVE_HOLDOUT}")
    return kinds


# --- 提交格式 Dry-run -------------------------------------------------------

def validate_submission(
    task: str,
    path: str | Path,
    expect_rows: int | None = None,
    candidate_pools: dict[str, str] | None = None,
    require_both_pools: bool = True,
    pool_size: int = OFFICIAL_POOL_SIZE,
) -> dict[str, Any]:
    """只檢查格式，不計分。

    R1 必須提供 ``candidate_pools``（``player_id -> "pub"/"priv"``）：官方規定人選必須
    出自該題所屬測試集的候選庫，光看前綴擋不住捏造的 ID。未提供時**不宣稱格式有效**。
    """
    required = R1_REQUIRED_COLUMNS if task == "R1" else R2_REQUIRED_COLUMNS
    header, rows = read_csv_rows(path)
    issues: list[str] = []

    if header != required:
        issues.append(f"欄位不符：期望 {required}，實得 {header}")

    qids = [(r.get("question_id") or "").strip() for r in rows]
    if any(not q for q in qids):
        issues.append("有空的 question_id")
    dupes = sorted({q for q in qids if qids.count(q) > 1})
    if dupes:
        issues.append(f"question_id 重複：{dupes[:5]}")

    pools: dict[str, int] = {}
    for q in qids:
        pools[pool_of(q) or "no_prefix"] = pools.get(pool_of(q) or "no_prefix", 0) + 1
    if "no_prefix" in pools:
        issues.append(
            f"有 {pools['no_prefix']} 題的 question_id 缺 pub_／priv_ 前綴（官方要求原樣照抄）"
        )

    if expect_rows is not None and len(rows) != expect_rows:
        issues.append(f"列數 {len(rows)} 不等於期望的 {expect_rows}")

    # 官方：一份提交檔必須同時涵蓋 public 與 private（各 400 題，合計 800 列）；
    # 缺任一份測試集的題目即為缺題，該次提交無效、不予計分。
    # 只要求兩池「非空」不夠：1 列 pub + 1 列 priv 也會過，所以預設檢查題數。
    if require_both_pools:
        absent = [name for name in ("pub", "priv") if not pools.get(name)]
        if absent:
            issues.append(
                f"提交檔缺少 {absent} 池的題目（目前 {dict(pools)}）。"
                "官方要求單一檔案同時涵蓋 public 與 private；缺任一份即無效提交。"
                "只想檢查局部檔案請明確傳 require_both_pools=False"
            )
        short = {n: pools.get(n, 0) for n in ("pub", "priv")
                 if n not in absent and pools.get(n, 0) != pool_size}
        if short:
            issues.append(
                f"各池題數應為 {pool_size}，實得 {short}。"
                "缺題即無效提交；只想檢查局部檔案請明確傳 require_both_pools=False"
            )

    membership_verified = False
    if task == "R1":
        if not candidate_pools:
            issues.append(
                "未提供候選庫，無法驗證 Top-5 是否屬於該題所屬測試集的候選庫；"
                "正式提交前必須提供（官方：填錯池即無效提交）"
            )
        else:
            membership_verified = True
        for r in rows:
            qid = (r.get("question_id") or "").strip()
            picks = [(r.get(f"top_{i}") or "").strip() for i in range(1, R1_TOP_K + 1)]
            if any(not p for p in picks):
                issues.append(f"{qid}：Top-5 有空值")
            if len(set(picks)) != R1_TOP_K:
                issues.append(f"{qid}：Top-5 不是五名相異玩家")
            qp = pool_of(qid)
            for p in picks:
                pp = pool_of(p)
                if qp and pp and qp != pp:
                    issues.append(f"{qid}（{qp}）填了 {p}（{pp}）：跨池無效")
                if candidate_pools:
                    if p and p not in candidate_pools:
                        issues.append(f"{qid}：{p} 不在候選庫中")
                    elif p and qp and candidate_pools[p] != qp:
                        issues.append(f"{qid}（{qp}）填了候選庫中屬於 {candidate_pools[p]} 的 {p}")
    else:
        bad = sorted({(r.get("pred_rank") or "").strip() for r in rows} - set(LEVELS))
        if bad:
            issues.append(f"pred_rank 出現非官方標籤：{bad}")

    return {
        "task": task,
        "file": str(path),
        "sha256": file_sha256(path),
        "n_rows": len(rows),
        "header": header,
        "pool_counts": pools,
        "both_pools_required": require_both_pools,
        "pool_size_required": pool_size if require_both_pools else None,
        "candidate_membership_verified": membership_verified if task == "R1" else None,
        "issues": issues,
        "format_valid": not issues,
        "evidence_level": "L1",
        "note": (
            "只依官方說明檢查欄位、題號與筆數，不計分"
        ),
    }
