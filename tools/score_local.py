#!/usr/bin/env python3
"""正式本機計分器：R1 Top-5 加權、R2 級距加權、逐題分數與同題配對比較。

依 `PROJECT_PLAN.md` §1.2、§4.1、§7.1。這是 12 個公開工具入口之一（P0）。

**計分紀律**
  * R1：正解在 Top-5 第 r 名得 ``e^-(r-1)``，不在 Top-5 得 0。
  * R2：級距距離 d=0 得 1，d=1 得 ``e^-1``，d>=2 得 0。
  * 十級順序**只用官方 LEVELS 索引**，絕不用字串排序（字串排序會把 A<B<C<D 弄反）。
  * Loss／Accuracy／MAE 只供診斷，不是正式分數。

**目前驗證層級：L1**（合成資料與公式邊界測試）。
官方 Sample 檔尚未取得，所以 ``validate`` 的筆數與欄位順序只能照教學 README 的描述檢查；
升到 L2 需要真實官方 Sample（見 `docs/official_spec_audit.md` §9）。

用法：
    python tools/score_local.py score-r1   --pred P.csv --truth T.csv [--candidates C.csv]
    python tools/score_local.py score-r2   --pred P.csv --truth T.csv
    python tools/score_local.py score-r2   --pred P.csv --truth Q/answer_key.jsonl   # make-questions 的正解檔也可直接用
    python tools/score_local.py validate-r1 --pred P.csv [--expect-rows 800]
    python tools/score_local.py validate-r2 --pred P.csv [--expect-rows 800]
    python tools/score_local.py compare    --base B.json --candidate C.json [--clusters answer_key.jsonl]
    python tools/score_local.py compare    --base RUN_B1 --base RUN_B2 --base RUN_B3 --candidate RUN_C1 ... \
                                           --clusters Q/answer_key.jsonl      # Run 目錄、多種子、玩家分群

退出碼：0 = 成功（validate-* 為格式有效）；1 = 輸入錯誤，或 ``score-* --strict`` 有缺題；
3 = ``validate-*`` 格式無效（報告照常輸出，``issues`` 列出原因）。
繳交 Dry-run 必須以退出碼判定，不可只看有沒有印出報告。
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import fcntl
import hashlib
import json
import math
import random
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common.records import NAMESPACES as NAMESPACE_DIRS  # noqa: E402

# --- 官方十級順序 -----------------------------------------------------------
# 來源：AICup-2026-Tutorial-main/rank-prediction.ipynb cell 2（TUTORIAL_VERIFIED）
# sha256 1abd9577df2d5c476d113d0f48070f6ba0943e25f39d5d0d48202560c275252b
LEVELS: tuple[str, ...] = ("D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D")
RANK_TO_ID: dict[str, int] = {lv: i for i, lv in enumerate(LEVELS)}

# 計分器版本。公式或十級順序一改就必須換版本，舊分數不得沿用（§2.4）。
METRIC_VERSION = "local.v1.tutorial_verified.2026-10-11"

R1_TOP_K = 5
# 官方：public 與 private 各 400 題，合計 800 列（docs/official_spec_audit.md §5）
OFFICIAL_POOL_SIZE = 400
# 題目／玩家 ID 的測試集前綴。pub_ 題只能填 pub_p_ 玩家（官方 README 明文）。
POOL_PREFIXES = ("pub_", "priv_")

R1_REQUIRED_COLUMNS = ["question_id"] + [f"top_{i}" for i in range(1, R1_TOP_K + 1)]
R2_REQUIRED_COLUMNS = ["question_id", "pred_rank"]


class ScoringError(ValueError):
    """計分或格式違規。絕不靜默吞掉。"""


# --- 單題分數 ---------------------------------------------------------------

def r1_question_score(rank_position: int | None) -> float:
    """正解在 Top-5 的名次 → 分數。``None`` 或超出 1..5 得 0。"""
    if rank_position is None:
        return 0.0
    if not isinstance(rank_position, int):
        raise ScoringError(f"名次必須是整數，收到 {type(rank_position).__name__}")
    if 1 <= rank_position <= R1_TOP_K:
        return math.exp(-(rank_position - 1))
    return 0.0


def r2_question_score(pred_rank: str, true_rank: str) -> float:
    """級距距離 → 分數。未知標籤直接拋錯，不猜測。"""
    for label, who in ((pred_rank, "預測"), (true_rank, "正解")):
        if label not in RANK_TO_ID:
            raise ScoringError(
                f"{who}標籤 {label!r} 不在官方十級 {list(LEVELS)} 之中；"
                "不得用字串排序或自行推斷強弱"
            )
    d = abs(RANK_TO_ID[pred_rank] - RANK_TO_ID[true_rank])
    if d == 0:
        return 1.0
    if d == 1:
        return math.exp(-1)
    return 0.0


def _pool_counts(truth_rows: Iterable[dict[str, str]]) -> dict[str, int]:
    """正解集合中各池的題數，作為官方分數的分母。"""
    out: dict[str, int] = {}
    for r in truth_rows:
        name = pool_of(r["question_id"]) or "no_prefix"
        out[name] = out.get(name, 0) + 1
    return out


def pool_of(identifier: str) -> str | None:
    """取出 ``pub_`` / ``priv_`` 池別；無前綴回傳 None（本機驗證題常無前綴）。"""
    for p in POOL_PREFIXES:
        if identifier.startswith(p):
            return p.rstrip("_")
    return None


# --- 報表 -------------------------------------------------------------------

@dataclass
class ScoreReport:
    task: str                      # "R1" / "R2"
    metric_version: str
    n_questions: int
    score: float
    per_question: list[dict[str, Any]] = field(default_factory=list)
    violations: list[str] = field(default_factory=list)
    diagnostics: dict[str, Any] = field(default_factory=dict)
    evidence_level: str = "L1"

    @property
    def submission_valid(self) -> bool:
        return not self.violations

    truth_pools: dict[str, int] = field(default_factory=dict)   # 池別 → 正解題數

    @property
    def by_pool(self) -> dict[str, dict[str, Any]]:
        """官方規則：public 與 private **各自獨立計分**，各取自己那 400 題的平均。

        來源：官方教學 README「Public 與 private 分數各自獨立計算」
        （docs/official_spec_audit.md §4，TUTORIAL_VERIFIED）。
        """
        totals: dict[str, float] = {}
        answered: dict[str, int] = {}
        for q in self.per_question:
            name = pool_of(q["question_id"]) or "no_prefix"
            totals[name] = totals.get(name, 0.0) + q["score"]
            answered[name] = answered.get(name, 0) + 1
        # 分母用**正解集合**的題數，不是已作答的題數：沒作答的題目得 0 分，
        # 不能因為沒交就不算進平均（官方：缺題即無效提交，更不可能給更高分）。
        names = set(totals) | set(self.truth_pools)
        out = {}
        for name in sorted(names):
            denom = self.truth_pools.get(name, answered.get(name, 0))
            out[name] = {
                "n_questions": denom,
                "n_answered": answered.get(name, 0),
                "score": (totals.get(name, 0.0) / denom) if denom else 0.0,
            }
        return out

    @property
    def combined_score_is_official(self) -> bool:
        """同時含兩池時，合併平均**不對應任何官方分數**，不可拿來比對排行榜。"""
        return len([k for k in self.by_pool if k in ("pub", "priv")]) < 2

    def as_dict(self) -> dict[str, Any]:
        by_pool = self.by_pool
        d = {
            "task": self.task,
            "metric_version": self.metric_version,
            "n_questions": self.n_questions,
            "score": self.score,
            "by_pool": by_pool,
            "combined_score_is_official": self.combined_score_is_official,
            "submission_valid": self.submission_valid,
            "violations": self.violations,
            "diagnostics": self.diagnostics,
            "evidence_level": self.evidence_level,
            "per_question": self.per_question,
        }
        if not self.combined_score_is_official:
            d["score_warning"] = (
                "本報表同時含 pub 與 priv 題目。官方 public／private 分數各自獨立計算，"
                f"請改用 by_pool：pub={by_pool.get('pub', {}).get('score')}、"
                f"priv={by_pool.get('priv', {}).get('score')}。"
                "頂層 score 是全部題目的合併平均，**不對應任何官方分數**。"
            )
        return d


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


def load_truth(path: str | Path, task: str) -> list[dict[str, str]]:
    """正解：CSV（R1 ``question_id, player_id``；R2 ``question_id, rank``）或 ``make-questions`` 的 ``answer_key.jsonl``。

    ``answer_key.jsonl`` 每行的 ``answer`` 依任務轉成 ``player_id``／``rank``；行內 ``task`` 與要計分的任務不同時拒絕
    （拿 R1 的正解去算 R2 會得出無意義的分數），題號重複也拒絕。
    """
    p = Path(path)
    if p.suffix != ".jsonl":
        return read_csv_rows(p)[1]
    try:
        lines = p.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError) as exc:
        raise ScoringError(f"無法讀取正解檔 {p}：{exc}") from exc
    key = "player_id" if task == "R1" else "rank"
    rows: list[dict[str, str]] = []
    seen: set[str] = set()
    for i, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ScoringError(f"{p} 第 {i} 行不是 JSON：{exc}") from exc
        qid, ans = (rec.get("question_id"), rec.get("answer")) if isinstance(rec, dict) else (None, None)
        if not isinstance(qid, str) or not qid or not isinstance(ans, str) or not ans:
            raise ScoringError(f"{p} 第 {i} 行缺 question_id 或 answer")
        if rec.get("task") not in (None, task):
            raise ScoringError(f"{p} 是 {rec.get('task')} 的正解，不能用來計 {task} 的分數")
        if qid in seen:
            raise ScoringError(f"{p} 的 question_id 重複：{qid}")
        seen.add(qid)
        rows.append({"question_id": qid, key: ans})
    return rows


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --- 事件與批准（只讀、不建目錄；上傳防呆與 Holdout 防呆共用） ------------------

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


def namespace_events(root: Path, mode: str, stream: str) -> list[dict[str, Any]]:
    """本機 ``exp/<命名空間>/`` 與 ``records/<命名空間>/``（另一台電腦收工匯出的副本）的同一事件流，以 ``event_id`` 去重。"""
    seen: dict[str, dict[str, Any]] = {}
    for rel in NAMESPACE_DIRS[mode]:
        for e in read_events(root / rel / f"{stream}.jsonl"):
            eid = e.get("event_id")
            if isinstance(eid, str) and eid not in seen:
                seen[eid] = e
    return list(seen.values())


def approval_kinds(root: Path, mode: str, approval_id: str) -> set[str] | None:
    """該命名空間**本機** activity 中這個批准 ID 的 ``approves``；找不到批准事件回傳 None。"""
    evs = [e for e in read_events(root / NAMESPACE_DIRS[mode][0] / "activity.jsonl")
           if e.get("action") == "human_approval_granted" and e.get("approval_id") == approval_id]
    if not evs:
        return None
    return {str(k) for e in evs for k in (e.get("approves") or [])}


# --- Holdout 開封（CR-20261018-01 B） -------------------------------------------
# split_hash 與結果。這是防呆、不是沙盒：自己寫程式讀 assignments.csv，或把正解檔搬離 question_manifest.json，工具都攔不到。
HOLDOUT_PARTITION = "holdout"
HOLDOUT_MAX_OPENINGS = 3
APPROVE_HOLDOUT = "holdout"
HOLDOUT_ACTION = "holdout_opened"
HOLDOUT_MODES = {"R1": ("R1", "JOINT"), "R2": ("R2", "JOINT")}     # JOINT 開 R2 Holdout 也計入 R2 的三次


def truth_manifest(truth: str | Path) -> dict[str, Any] | None:
    """正解檔旁的 ``question_manifest.json``（``make-questions`` 的輸出）；沒有就回傳 None。只讀 Manifest，不讀正解。"""
    mp = Path(truth).parent / "question_manifest.json"
    if not mp.is_file():
        return None
    try:
        m = json.loads(mp.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ScoringError(f"無法讀取 {mp}：{exc}") from exc
    if not isinstance(m, dict):
        raise ScoringError(f"{mp} 不是 JSON 物件")
    return {**m, "manifest_path": str(mp)}


def holdout_openings(root: Path, task: str) -> list[dict[str, Any]]:
    """所有命名空間（本機 exp 與 records 副本）中這一題的 ``holdout_opened``，以 ``event_id`` 去重、依時間排序。"""
    seen: dict[str, dict[str, Any]] = {}
    for mode in NAMESPACE_DIRS:
        for e in namespace_events(root, mode, "activity"):
            if e.get("action") == HOLDOUT_ACTION and e.get("task") == task:
                seen.setdefault(e["event_id"], e)
    return sorted(seen.values(), key=lambda e: str(e.get("timestamp")))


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


def authorize_holdout_opening(root: Path, mode: str | None, task: str, approval_id: str | None) -> dict[str, Any]:
    """開封前檢查（**讀正解之前**）：批准有效、這個批准沒開過、這一題還沒開滿三次。回傳第幾次開封。"""
    require_holdout_approval(root, mode, task, approval_id)
    prior = holdout_openings(root, task)
    used = [e for e in prior if e.get("approval_id") == approval_id]
    if used:
        raise ScoringError(f"{approval_id} 已用於 {task} Holdout 第 {used[0].get('opening_index')} 次開封；每次開封須各自批准")
    if len(prior) >= HOLDOUT_MAX_OPENINGS:
        raise ScoringError(f"{task} Holdout 已開封 {len(prior)} 次，達上限 {HOLDOUT_MAX_OPENINGS}（企劃 §3.2）")
    return {"opening_index": len(prior) + 1, "prior_openings": len(prior)}


@contextlib.contextmanager
def holdout_lock(root: Path, task: str) -> Iterator[None]:
    """同一台電腦上「檢查次數 → 計分 → 記錄」不被另一個開封插隊。"""
    d = root / "exp" / ".locks"
    d.mkdir(parents=True, exist_ok=True)
    with (d / f"holdout_{task}.lock").open("w") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def record_holdout_opening(root: Path, mode: str, task: str, approval_id: str, opening_index: int,
                           manifest: dict[str, Any], truth: str | Path, pred: str | Path, run_id: str | None,
                           result: dict[str, Any]) -> dict[str, Any]:
    from src.common.event_store import EventStore    # 只有開封才需要寫事件
    fields = {"task": task, "approval_id": approval_id, "opening_index": opening_index,
              "opening_limit": HOLDOUT_MAX_OPENINGS, "run_id": run_id, "pred_file": str(pred),
              "pred_sha256": file_sha256(pred), "truth_sha256": file_sha256(truth),
              "question_manifest": manifest.get("manifest_path"), "split_hash": manifest.get("split_hash"),
              "questions_hash": manifest.get("questions_hash"), "metric_version": result["metric_version"],
              "n_questions": result["n_questions"], "score": result["score"], "by_pool": result["by_pool"],
              "evidence_ref": manifest.get("manifest_path"),
              "summary": f"{task} Holdout 第 {opening_index}／{HOLDOUT_MAX_OPENINGS} 次開封（{approval_id}）"}
    EventStore(mode, project_root=root).log_activity(HOLDOUT_ACTION, **fields)
    return fields


# --- R1 計分 ----------------------------------------------------------------

def score_r1(
    pred_rows: Iterable[dict[str, str]],
    truth_rows: Iterable[dict[str, str]],
    *,
    candidate_pools: dict[str, str] | None = None,
    strict: bool = False,
) -> ScoreReport:
    """R1 Top-5 加權分數。

    ``candidate_pools``：``player_id -> "pub"/"priv"``，用來檢查跨池違規。
    ``strict=True`` 時任何結構違規直接拋錯（提交 Dry-run 用）；
    否則記入 ``violations`` 並讓該題得 0（診斷用）——兩者不可混為一談。
    """
    truth_rows = list(truth_rows)
    truth = {r["question_id"]: r["player_id"] for r in truth_rows}
    if strict and not candidate_pools:
        raise ScoringError(
            "提交 Dry-run（strict）必須提供候選庫：官方要求每個人選都得屬於**該題所屬測試集的候選庫**，"
            "只檢查 pub_／priv_ 前綴無法擋下捏造的 ID。請傳入 candidate_pools 或 --candidates。"
        )
    report = ScoreReport("R1", METRIC_VERSION, 0, 0.0)
    total = 0.0
    seen: set[str] = set()
    hits = {k: 0 for k in range(1, R1_TOP_K + 1)}

    for row in pred_rows:
        qid = (row.get("question_id") or "").strip()
        if not qid:
            raise ScoringError("有一列缺少 question_id")
        if qid in seen:
            msg = f"question_id 重複：{qid}"
            if strict:
                raise ScoringError(msg)
            report.violations.append(msg)
            continue
        seen.add(qid)

        if qid not in truth:
            msg = f"預測的 {qid} 不在正解集合中"
            if strict:
                raise ScoringError(msg)
            report.violations.append(msg)
            continue

        picks = [(row.get(f"top_{i}") or "").strip() for i in range(1, R1_TOP_K + 1)]
        q_violations: list[str] = []

        if any(not p for p in picks):
            q_violations.append(f"{qid}：Top-5 有空值")
        if len({p for p in picks if p}) != len([p for p in picks if p]):
            q_violations.append(f"{qid}：Top-5 有重複玩家（官方要求五名必須相異）")

        q_pool = pool_of(qid)
        if q_pool is not None:
            for p in picks:
                p_pool = pool_of(p)
                if p_pool is not None and p_pool != q_pool:
                    q_violations.append(
                        f"{qid}（{q_pool}）填了 {p}（{p_pool}）：跨測試集候選庫，官方判為無效提交"
                    )
        if candidate_pools:
            for p in picks:
                if p and p not in candidate_pools:
                    q_violations.append(f"{qid}：{p} 不在該測試集候選庫中")
                elif p and q_pool is not None and candidate_pools[p] != q_pool:
                    q_violations.append(f"{qid}（{q_pool}）填了候選庫中屬於 {candidate_pools[p]} 的 {p}")

        if q_violations:
            if strict:
                raise ScoringError("；".join(q_violations))
            report.violations.extend(q_violations)
            s = 0.0
            pos = None
        else:
            correct = truth[qid]
            pos = picks.index(correct) + 1 if correct in picks else None
            s = r1_question_score(pos)
            if pos is not None:
                hits[pos] += 1

        total += s
        report.per_question.append({
            "question_id": qid,
            "truth_player_id": truth[qid],
            "top_k": picks,
            "hit_rank": pos,
            "score": s,
            "violations": q_violations,
        })

    missing = sorted(set(truth) - seen)
    if missing:
        msg = f"缺 {len(missing)} 題未提交（官方：缺題即無效提交），例如 {missing[:5]}"
        if strict:
            raise ScoringError(msg)
        report.violations.append(msg)

    denom = len(truth) or len(report.per_question)
    report.n_questions = denom
    report.score = total / denom if denom else 0.0
    report.truth_pools = _pool_counts(truth_rows)
    report.diagnostics = {
        "n_answered": len(report.per_question),
        "n_in_truth": len(truth),
        "top1_hit_rate": hits[1] / denom if denom else 0.0,
        "top5_hit_rate": sum(hits.values()) / denom if denom else 0.0,
        "hit_rank_counts": hits,
        "note": "命中率只是輔助指標，正式分數是 Top-5 加權（§1.2）。"
                "分母是正解題數，未作答的題目計 0 分。",
    }
    return report


# --- R2 計分 ----------------------------------------------------------------

def score_r2(
    pred_rows: Iterable[dict[str, str]],
    truth_rows: Iterable[dict[str, str]],
    *,
    strict: bool = False,
) -> ScoreReport:
    truth_rows = list(truth_rows)
    truth = {r["question_id"]: r["rank"] for r in truth_rows}
    report = ScoreReport("R2", METRIC_VERSION, 0, 0.0)
    total = 0.0
    seen: set[str] = set()
    exact = adjacent = far = 0

    for row in pred_rows:
        qid = (row.get("question_id") or "").strip()
        if not qid:
            raise ScoringError("有一列缺少 question_id")
        if qid in seen:
            msg = f"question_id 重複：{qid}"
            if strict:
                raise ScoringError(msg)
            report.violations.append(msg)
            continue
        seen.add(qid)
        if qid not in truth:
            msg = f"預測的 {qid} 不在正解集合中"
            if strict:
                raise ScoringError(msg)
            report.violations.append(msg)
            continue

        pred = (row.get("pred_rank") or "").strip()
        s = r2_question_score(pred, truth[qid])
        d = abs(RANK_TO_ID[pred] - RANK_TO_ID[truth[qid]])
        exact += d == 0
        adjacent += d == 1
        far += d >= 2
        total += s
        report.per_question.append({
            "question_id": qid,
            "pred_rank": pred,
            "true_rank": truth[qid],
            "index_distance": d,
            "score": s,
        })

    missing = sorted(set(truth) - seen)
    if missing:
        msg = f"缺 {len(missing)} 題未提交（官方：缺題即無效提交），例如 {missing[:5]}"
        if strict:
            raise ScoringError(msg)
        report.violations.append(msg)

    answered = len(report.per_question)
    denom = len(truth) or answered
    report.n_questions = denom
    report.score = total / denom if denom else 0.0
    report.truth_pools = _pool_counts(truth_rows)
    report.diagnostics = {
        "n_answered": answered, "n_in_truth": len(truth),
        "exact": exact, "adjacent": adjacent, "distance_ge_2": far,
        "accuracy": exact / denom if denom else 0.0,
        "mae_index": (sum(q["index_distance"] for q in report.per_question) / answered)
                     if answered else 0.0,
        "note": "Accuracy 與 MAE 只供診斷，正式分數是級距加權（§1.2）。"
                "分母是正解題數，未作答的題目計 0 分；MAE 僅就已作答題計算。",
    }
    return report


# --- 提交格式 Dry-run -------------------------------------------------------

def validate_submission(
    task: str,
    path: str | Path,
    expect_rows: int | None = None,
    candidate_pools: dict[str, str] | None = None,
    require_both_pools: bool = True,
    pool_size: int = OFFICIAL_POOL_SIZE,
) -> dict[str, Any]:
    """只檢查格式，不計分。缺官方 Sample 時維持 L1。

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
    # 只要求兩池「非空」不夠：1 列 pub + 1 列 priv 也會過（R7-F3），所以預設檢查題數。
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
            "官方 Sample 檔尚未取得；欄位與筆數僅依教學 README 描述檢查，"
            "取得真實 Sample 後才可升為 L2（docs/official_spec_audit.md §9）"
        ),
    }


# --- 同題配對比較（§4.1） ---------------------------------------------------

def _as_report(x: Any, which: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """接受完整報表 dict 或純 per_question list；回傳 (per_question, metadata)。"""
    if isinstance(x, dict):
        if "per_question" not in x:
            raise ScoringError(f"{which} 報表缺少 per_question")
        return x["per_question"], x
    if isinstance(x, list):
        return x, {}
    raise ScoringError(f"{which} 必須是計分報表或逐題分數清單，收到 {type(x).__name__}")


def _is_multi_seed(x: Any) -> bool:
    """多種子：多份完整報表組成的 list／tuple（逐題分數 list 的元素沒有 ``per_question``）。"""
    return isinstance(x, (list, tuple)) and bool(x) and all(isinstance(e, dict) and "per_question" in e for e in x)


def _side(x: Any, which: str) -> tuple[dict[str, float], dict[str, Any], dict[str, Any] | None]:
    """一邊（base 或 candidate）→ (逐題分數, metadata, 種子摘要)。多種子時逐題對種子取平均，只留每個種子都有的題目。"""
    if not _is_multi_seed(x):
        qs, meta = _as_report(x, which)
        return {q["question_id"]: q["score"] for q in qs}, meta, None
    per_seed = [_as_report(r, f"{which}[{i}]") for i, r in enumerate(x)]
    metas = [m for _, m in per_seed]
    for key in ("task", "metric_version", "questions_hash"):
        vals = {m.get(key) for m in metas}
        if len(vals) > 1:
            raise ScoringError(f"{which} 的各種子報表 {key} 不一致：{sorted(map(str, vals))}；不同題目集或不同尺不可平均")
    seeds = [m.get("seed") for m in metas]
    if any(s is None or isinstance(s, bool) for s in seeds):
        raise ScoringError(f"{which} 的多份報表必須各自帶 seed（Run 目錄取自 run_manifest.json）；無法確認是不同種子")
    if len({json.dumps(s) for s in seeds}) != len(seeds):
        raise ScoringError(f"{which} 有重複的 seed {seeds}：同一個種子（或同一個 Run）不可重複計入")
    maps = [{q["question_id"]: q["score"] for q in qs} for qs, _ in per_seed]
    common = set.intersection(*(set(m) for m in maps))
    if not common:
        raise ScoringError(f"{which} 的各種子報表沒有共同 question_id")
    avg = {q: sum(m[q] for m in maps) / len(maps) for q in common}
    seed_means = [sum(m[q] for q in common) / len(common) for m in maps]
    mu = sum(seed_means) / len(seed_means)
    sd = math.sqrt(sum((s - mu) ** 2 for s in seed_means) / (len(seed_means) - 1)) if len(seed_means) > 1 else None
    summary = {"n_seeds": len(maps), "seeds": seeds, "seed_means": seed_means,
               "mean": mu, "std": sd, "dropped_not_in_every_seed": len(set().union(*maps) - common)}
    return avg, metas[0], summary


def _percentile_ci(boots: list[float], n_boot: int) -> tuple[float, float]:
    boots.sort()
    return boots[int(0.025 * n_boot)], boots[min(int(0.975 * n_boot), n_boot - 1)]


def paired_compare(
    base: list[dict[str, Any]] | dict[str, Any] | list[dict[str, Any]],
    candidate: list[dict[str, Any]] | dict[str, Any] | list[dict[str, Any]],
    *,
    n_boot: int = 2000,
    seed: int = 42,
    require_same_metric: bool = True,
    clusters: dict[str, str] | None = None,
) -> dict[str, Any]:
    """同題配對差值 + 固定 Seed 配對 Bootstrap。只比對兩邊都有的題目。

    傳入完整報表時會強制檢查 ``task`` 與 ``metric_version`` 一致（§4.1：
    固定本機 Validation 與 metric_version 才能比較）。R1 分數與 R2 分數、
    或不同 metric_version 的分數**不是同一把尺**，照算會得出無意義的差值。兩邊都帶 ``questions_hash``
    （例如從 Run 目錄讀入）時也必須相同。

    ``clusters``（題號 → 出題玩家，即 ``answer_key.jsonl`` 的 ``cluster_id``）：以**玩家為單位**重抽（§4.1、§3.6.6）。
    本機題同一玩家常出多題，逐題重抽會讓 CI 偏窄。給了 ``clusters`` 就每一題都必須有群集，缺一題即拒絕。

    多種子（§4.1「重要候選跑三個固定 Seed」）：``base``／``candidate`` 可各傳多份完整報表，逐題先對種子取平均
    再配對；結果附各種子的平均分數與標準差。
    """
    b, base_meta, base_seeds = _side(base, "base")
    c, cand_meta, cand_seeds = _side(candidate, "candidate")

    if require_same_metric:
        for key, label in (("task", "任務"), ("metric_version", "metric_version"), ("questions_hash", "題目集（questions_hash）")):
            bv, cv = base_meta.get(key), cand_meta.get(key)
            if bv is not None and cv is not None and bv != cv:
                raise ScoringError(
                    f"{label}不一致：base={bv!r}、candidate={cv!r}。"
                    "不同任務、不同 metric_version 或不同題目集的分數不可配對比較（§4.1）；"
                    "確實要比較請明確傳入 require_same_metric=False 並說明理由。"
                )
        if base_meta and cand_meta and (
            base_meta.get("metric_version") is None or cand_meta.get("metric_version") is None
        ):
            raise ScoringError("報表缺少 metric_version，無法確認兩者是同一把尺（§2.4）")

    common = sorted(set(b) & set(c))
    if not common:
        raise ScoringError("兩份逐題分數沒有共同 question_id，無法配對比較")

    if isinstance(n_boot, bool) or not isinstance(n_boot, int) or n_boot < 1:
        raise ScoringError(f"n_boot 必須是正整數，收到 {n_boot!r}")

    diffs = [c[q] - b[q] for q in common]
    mean_diff = sum(diffs) / len(diffs)
    rng = random.Random(seed)
    warnings: list[str] = []

    if clusters is None:
        n = len(diffs)
        boots = [sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot)]
        unit, n_clusters = "question", None
        note = ("此 CI 未按玩家／來源分群（未提供 clusters）；本機題同一玩家常出多題，CI 會偏窄，正式比較須分群抽樣（§4.1）。"
                "單模型 400 題標準誤上界約 0.025，不可當成配對差異的固定標準誤。")
    else:
        missing = [q for q in common if not clusters.get(q)]
        if missing:
            raise ScoringError(f"{len(missing)} 題沒有群集（例如 {missing[:3]}）；分群 Bootstrap 需要每一題的出題玩家")
        groups: dict[str, list[float]] = {}
        for q, d in zip(common, diffs):
            groups.setdefault(clusters[q], []).append(d)
        cells = [(sum(v), len(v)) for _, v in sorted(groups.items())]       # 依群集 ID 排序，結果與輸入順序無關
        k = len(cells)
        boots = []
        for _ in range(n_boot):
            s = cnt = 0
            for _ in range(k):
                gs, gn = cells[rng.randrange(k)]
                s += gs
                cnt += gn
            boots.append(s / cnt)
        unit, n_clusters = "player_cluster", k
        if k < 30:
            warnings.append(f"只有 {k} 個玩家群集，Bootstrap CI 不可靠（建議 ≥ 30）")
        note = ("以玩家分群重抽（每次重抽玩家，該玩家的所有題目一起進出；§4.1、§3.6.6）。"
                "多個候選同時比較時須另做 Holm 校正，本函式不處理。")
    lo, hi = _percentile_ci(boots, n_boot)

    out = {
        "metric_version": base_meta.get("metric_version") or METRIC_VERSION,
        "task": base_meta.get("task"),
        "metric_checked": require_same_metric,
        "n_paired_questions": len(common),
        "base_score": sum(b[q] for q in common) / len(common),
        "candidate_score": sum(c[q] for q in common) / len(common),
        "mean_paired_diff": mean_diff,
        "bootstrap": {"n_boot": n_boot, "seed": seed, "ci95": [lo, hi], "unit": unit, "n_clusters": n_clusters},
        "candidate_better": lo > 0,
        "dropped_base_only": sorted(set(b) - set(c))[:10],
        "dropped_candidate_only": sorted(set(c) - set(b))[:10],
        "warnings": warnings,
        "note": note,
    }
    if base_seeds or cand_seeds:
        out["seeds"] = {"base": base_seeds, "candidate": cand_seeds,
                        "note": "逐題分數先對種子取平均再配對；各種子平均分數的差異反映種子變異（§4.1）"}
        if min(s["n_seeds"] if s else 1 for s in (base_seeds, cand_seeds)) < 3:
            warnings.append("有一邊少於 3 個種子；重要候選應至少 3 個固定 Seed（§4.1），結果僅供探索")
    return out


def load_run_report(run_dir: Path) -> dict[str, Any]:
    """Run 目錄（§7.2）→ 計分報表：``per_question_scores.parquet``＋``run_manifest.json`` 的任務、尺與題目集雜湊。"""
    try:
        man = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
        import pandas as pd   # 只有讀 Run 目錄才需要
        df = pd.read_parquet(run_dir / "per_question_scores.parquet", columns=["question_id", "score"])
    except (OSError, ValueError, ImportError) as exc:
        raise ScoringError(f"無法讀取 Run 目錄 {run_dir}：{type(exc).__name__}: {exc}") from exc
    if not isinstance(man, dict) or not man.get("metric_version") or not man.get("task"):
        raise ScoringError(f"{run_dir}/run_manifest.json 缺 task 或 metric_version")
    rows = [{"question_id": str(q), "score": float(s)} for q, s in zip(df["question_id"], df["score"])]
    if any(not math.isfinite(r["score"]) for r in rows):
        raise ScoringError(f"{run_dir} 的逐題分數含非有限值")
    return {"task": man["task"], "metric_version": man["metric_version"], "questions_hash": man.get("questions_hash"),
            "seed": man.get("seed"), "run_id": man.get("run_id"), "per_question": rows}


def load_clusters(path: Path) -> dict[str, str]:
    """``answer_key.jsonl``（make-questions 的輸出）→ 題號 → 出題玩家（``cluster_id``）。"""
    out: dict[str, str] = {}
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError) as exc:
        raise ScoringError(f"無法讀取群集檔 {path}：{exc}") from exc
    for i, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ScoringError(f"{path} 第 {i} 行不是 JSON：{exc}") from exc
        qid, cid = (rec.get("question_id"), rec.get("cluster_id")) if isinstance(rec, dict) else (None, None)
        if not isinstance(qid, str) or not isinstance(cid, str) or not cid:
            raise ScoringError(f"{path} 第 {i} 行缺 question_id 或 cluster_id")
        if qid in out:
            raise ScoringError(f"{path} 的 question_id 重複：{qid}")
        out[qid] = cid
    return out


def _load_side(paths: list[str]) -> Any:
    """CLI：每個路徑是計分報表 JSON 或 Run 目錄；多個路徑＝多種子。"""
    reps = []
    for s in paths:
        p = Path(s)
        if p.is_dir():
            reps.append(load_run_report(p))
        else:
            try:
                reps.append(json.loads(p.read_text(encoding="utf-8")))
            except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ScoringError(f"無法讀取報表 {p}：{exc}") from exc
    return reps[0] if len(reps) == 1 else reps


def _score(task: str, pred: list[dict[str, str]], truth: list[dict[str, str]], args: argparse.Namespace) -> dict[str, Any]:
    if task == "R2":
        return score_r2(pred, truth, strict=args.strict).as_dict()
    pools = None
    if getattr(args, "candidates", None):
        _, crows = read_csv_rows(args.candidates)
        pools = {pid: pool_of(pid) or "no_prefix" for pid in ((r.get("player_id") or "").strip() for r in crows) if pid}
    return score_r1(pred, truth, candidate_pools=pools, strict=args.strict).as_dict()


def _score_holdout(args: argparse.Namespace, task: str, manifest: dict[str, Any]) -> int:
    """Holdout：先授權（不讀正解），鎖住「檢查次數 → 計分 → 記錄」，計分後寫 holdout_opened。"""
    root = Path(args.project_root).resolve()
    with holdout_lock(root, task):
        auth = authorize_holdout_opening(root, args.mode, task, args.approval)
        _, pred = read_csv_rows(args.pred)
        result = _score(task, pred, load_truth(args.truth, task), args)
        result["holdout_opening"] = record_holdout_opening(root, args.mode, task, args.approval, auth["opening_index"],
                                                           manifest, args.truth, args.pred, args.run_id, result)
    text = json.dumps(result, ensure_ascii=False, indent=2)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"已寫入 {args.out}")
    else:
        print(text)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="AI CUP 2026 本機正式計分器")
    sub = ap.add_subparsers(dest="cmd", required=True)

    for name in ("score-r1", "score-r2"):
        p = sub.add_parser(name)
        p.add_argument("--pred", required=True)
        p.add_argument("--truth", required=True, help="正解 CSV，或 make-questions 的 answer_key.jsonl")
        p.add_argument("--out")
        p.add_argument("--strict", action="store_true")
        p.add_argument("--mode", choices=sorted(NAMESPACE_DIRS),
                       help="Holdout 開封：記錄所在的命名空間（R1／R2／JOINT）")
        p.add_argument("--approval", help="Holdout 開封：批准 ID（approves 含 holdout；一個批准只開一次）")
        p.add_argument("--run-id", help="Holdout 開封：被評估的 Run／模型 ID（寫入開封紀錄）")
        p.add_argument("--project-root", default=str(PROJECT_ROOT), help="讀寫紀錄的專案根目錄（測試用）")
        if name == "score-r1":
            p.add_argument("--candidates", help="候選庫 CSV（player_id 欄），用於跨池檢查")

    for name in ("validate-r1", "validate-r2"):
        p = sub.add_parser(name)
        p.add_argument("--pred", required=True)
        p.add_argument("--expect-rows", type=int, default=None)
        p.add_argument("--allow-single-pool", action="store_true",
                       help="只檢查局部檔案時使用；正式提交不得加此旗標")
        p.add_argument("--out")
        if name == "validate-r1":
            p.add_argument("--candidates",
                           help="候選庫 CSV（player_id 欄）。R1 正式提交前必填")

    p = sub.add_parser("compare")
    p.add_argument("--base", action="append", required=True,
                   help="base 的計分報表 JSON 或 Run 目錄；重複給＝多種子（逐題先對種子取平均；每份須帶不同的 seed）")
    p.add_argument("--candidate", action="append", required=True)
    p.add_argument("--clusters", help="answer_key.jsonl（make-questions 的輸出）：以玩家分群 Bootstrap（§4.1）")
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--out")

    args = ap.parse_args(argv)

    try:
        if args.cmd in ("score-r1", "score-r2"):
            task = "R1" if args.cmd == "score-r1" else "R2"
            manifest = truth_manifest(args.truth)
            if manifest is not None and manifest.get("partition") == HOLDOUT_PARTITION:
                if manifest.get("task") not in (None, task):
                    raise ScoringError(f"{args.truth} 是 {manifest.get('task')} 的題目，不能計 {task} 的分數")
                return _score_holdout(args, task, manifest)
            if args.approval or args.run_id:
                print(json.dumps({"note": "正解不是 Holdout（或旁邊沒有 question_manifest.json），--approval／--run-id 未使用"},
                                 ensure_ascii=False), file=sys.stderr)
            if manifest is None and Path(args.truth).suffix == ".jsonl":
                print(json.dumps({"note": f"{args.truth} 旁邊沒有 question_manifest.json，無法判斷是否為 Holdout"},
                                 ensure_ascii=False), file=sys.stderr)
            _, pred = read_csv_rows(args.pred)
            truth = load_truth(args.truth, task)
            if args.cmd == "score-r1":
                pools = None
                if getattr(args, "candidates", None):
                    _, crows = read_csv_rows(args.candidates)
                    pools = {}
                    for r in crows:
                        pid = (r.get("player_id") or "").strip()
                        if pid:
                            pools[pid] = pool_of(pid) or "no_prefix"
                result = score_r1(pred, truth, candidate_pools=pools, strict=args.strict).as_dict()
            else:
                result = score_r2(pred, truth, strict=args.strict).as_dict()
        elif args.cmd.startswith("validate-"):
            task = "R1" if args.cmd.endswith("r1") else "R2"
            pools = None
            if getattr(args, "candidates", None):
                _, crows = read_csv_rows(args.candidates)
                pools = {}
                for r in crows:
                    pid = (r.get("player_id") or "").strip()
                    if pid:
                        pools[pid] = pool_of(pid) or "no_prefix"
            result = validate_submission(
                task, args.pred, args.expect_rows, candidate_pools=pools,
                require_both_pools=not args.allow_single_pool)
        else:
            clusters = load_clusters(Path(args.clusters)) if args.clusters else None
            result = paired_compare(_load_side(args.base), _load_side(args.candidate), n_boot=args.n_boot,
                                    seed=args.seed, clusters=clusters)
    except ScoringError as exc:
        print(json.dumps({"error": str(exc)}, ensure_ascii=False, indent=2), file=sys.stderr)
        return 1

    text = json.dumps(result, ensure_ascii=False, indent=2)
    if getattr(args, "out", None):
        Path(args.out).write_text(text, encoding="utf-8")
        print(f"已寫入 {args.out}")
    else:
        print(text)
    # 格式無效時不得回 0：繳交 Dry-run 與自動化腳本只看退出碼。
    if args.cmd.startswith("validate-") and not result.get("format_valid"):
        print(json.dumps({"format_valid": False, "issues": result.get("issues", [])[:10]},
                         ensure_ascii=False), file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
