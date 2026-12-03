"""共用 Evaluator：R1／R2 正式分數分別註冊，接 Trainer 的 ``evaluate`` 介面（PROJECT_PLAN.md §1.2、§3.4、§4.1）。

**不重寫計分**：單題與整體分數一律呼叫 ``tools/score_local.py``（唯一計分實作，`metric_version` 由它決定）。
本模組只做三件事：

* **分題註冊**：``TASKS`` 固定 R1 → ``r1_top5_weighted``、R2 → ``r2_level_weighted``。兩題分數不是同一把尺，
  ``check_checkpoint_compatible`` 會拒絕把 R1 分數拿去選 R2 的 Best（或版本不同）。
* **接 Trainer**：``TaskEvaluator(model, epoch) -> EvalResult``，``kind`` 由呼叫端指定（Pilot 上選模時通常是
  ``full_validation``；只看部分題目是 ``preview``）。
* **評估失敗不是 0 分**：預測格式違規（重複題號、缺題、Top-5 重複、非法等級……）時 ``score=None``，
  ``CheckpointManager`` 會判為失敗、不更新 Best；違規清單放在 ``metrics["violations"]``。

另依每題局數 N（官方 5／10／15／20）分層回報分數，僅供診斷；正式分數仍是全部題目的平均。
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

import torch

from src.common.checkpoint import FULL_VALIDATION, CheckpointManager
from src.common.trainer import EvalResult
from tools import score_local

EVALUATOR_VERSION = "evaluator.v1"


@dataclass(frozen=True)
class TaskSpec:
    task: str
    metric_name: str
    truth_field: str        # 正解列中的答案欄位
    scorer: Callable[..., score_local.ScoreReport]


TASKS: dict[str, TaskSpec] = {
    "R1": TaskSpec("R1", "r1_top5_weighted", "player_id", score_local.score_r1),
    "R2": TaskSpec("R2", "r2_level_weighted", "rank", score_local.score_r2),
}


class EvaluatorError(ValueError):
    """設定錯誤（未知任務、題目與正解不一致、指標不相容）。"""


def metric_name(task: str) -> str:
    if task not in TASKS:
        raise EvaluatorError(f"未知任務 {task!r}；只有 {sorted(TASKS)}")
    return TASKS[task].metric_name


def check_checkpoint_compatible(task: str, manager: CheckpointManager) -> None:
    """Best 必須由同一題、同一版本的正式分數決定（§4.1）。不相容即拋例外。"""
    want = {"metric_name": metric_name(task), "metric_version": score_local.METRIC_VERSION,
            "higher_is_better": True}
    have = {k: manager.config[k] for k in want}
    if have != want:
        raise EvaluatorError(f"{task} 的正式分數與 CheckpointManager 設定不相容：需要 {want}，實際 {have}")


class TaskEvaluator:
    """對固定題目集評估一個模型。

    ``questions``：每題至少有 ``question_id`` 與 ``num_games``（其餘欄位原樣交給 ``predict``）。
    ``truth``：``question_id -> 正解``（R1 是玩家 ID、R2 是十級標籤）。題目與正解的題號集合必須一致。
    ``predict(model, questions)``：回傳提交格式的列（R1：``question_id, top_1…top_5``；R2：``question_id, pred_rank``）。
    ``candidate_pools``：R1 候選玩家 → 池別（``pub``／``priv``），用來檢查跨池違規；本機題目可省略。
    """

    def __init__(self, task: str, questions: Sequence[Mapping[str, Any]], truth: Mapping[str, str],
                 predict: Callable[[Any, list[dict[str, Any]]], list[dict[str, Any]]], *,
                 kind: str = FULL_VALIDATION, split_name: str,
                 candidate_pools: Mapping[str, str] | None = None):
        if task not in TASKS:
            raise EvaluatorError(f"未知任務 {task!r}；只有 {sorted(TASKS)}")
        qs = [dict(q) for q in questions]
        if not qs:
            raise EvaluatorError("題目集為空")
        ids = [q.get("question_id") for q in qs]
        if any(not isinstance(i, str) or not i for i in ids) or len(set(ids)) != len(ids):
            raise EvaluatorError("question_id 必須是非空字串且不重複")
        if set(ids) != set(truth):
            missing = sorted(set(ids) - set(truth))[:5]
            extra = sorted(set(truth) - set(ids))[:5]
            raise EvaluatorError(f"題目與正解的題號不一致：缺正解 {missing}、多出 {extra}")
        pools = {score_local.pool_of(i) for i in ids}
        if {"pub", "priv"} <= pools:
            # 官方 public／private 各自獨立計分；合併平均不對應任何官方分數，不可拿來選 Best。
            raise EvaluatorError("題目集同時含 pub_ 與 priv_ 題：請分成兩個 Evaluator，各自計分")
        for q in qs:
            n = q.get("num_games")
            if not isinstance(n, int) or isinstance(n, bool) or n < 1:
                raise EvaluatorError(f"{q['question_id']} 的 num_games 必須是正整數：{n!r}")
        self.spec = TASKS[task]
        self.questions = qs
        self.truth = dict(truth)
        self.predict = predict
        self.kind = kind
        self.split_name = split_name
        self.candidate_pools = dict(candidate_pools) if candidate_pools else None
        self._n_of = {q["question_id"]: q["num_games"] for q in qs}

    @property
    def task(self) -> str:
        return self.spec.task

    def score(self, rows: list[dict[str, Any]]) -> tuple[float | None, dict[str, Any]]:
        """計分。回傳 ``(正式分數或 None, 診斷)``；有任何違規時分數為 None（評估失敗）。"""
        truth_rows = [{"question_id": q, self.spec.truth_field: a} for q, a in self.truth.items()]
        kwargs: dict[str, Any] = {}
        if self.task == "R1" and self.candidate_pools:
            kwargs["candidate_pools"] = self.candidate_pools
        try:
            report = self.spec.scorer(rows, truth_rows, **kwargs)
        except score_local.ScoringError as exc:
            return None, {"violations": [str(exc)], "n_questions": len(self.truth)}
        diag: dict[str, Any] = {
            "evaluator_version": EVALUATOR_VERSION,
            "task": self.task,
            "metric_name": self.spec.metric_name,
            "metric_version": report.metric_version,
            "split_name": self.split_name,
            "n_questions": report.n_questions,
            "violations": list(report.violations),
            "by_num_games": self._by_num_games(report.per_question),
            "by_pool": report.by_pool,
            "diagnostics": report.diagnostics,
        }
        if report.violations:
            return None, diag
        return report.score, diag

    def _by_num_games(self, per_question: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
        totals: dict[int, float] = defaultdict(float)
        counts: dict[int, int] = defaultdict(int)
        for q, n in self._n_of.items():
            counts[n] += 1
        for pq in per_question:
            n = self._n_of.get(pq["question_id"])
            if n is not None:
                totals[n] += pq["score"]
        # 分母是該 N 的全部題數：沒作答的題計 0，與正式分數一致。
        return {str(n): {"n_questions": counts[n], "score": totals[n] / counts[n]} for n in sorted(counts)}

    def __call__(self, model: Any, epoch: int) -> EvalResult:
        """評估時切到 eval mode、關閉梯度，結束後恢復原模式。

        Trainer 訓練完立刻呼叫本函式，模型仍在 train mode；不切換的話 BatchNorm 會用評估資料更新
        running statistics，污染之後存下的 Checkpoint，Best 也會隨評估 batch 組成而變。
        """
        is_module = isinstance(model, torch.nn.Module)
        was_training = model.training if is_module else False
        if is_module:
            model.eval()
        try:
            with torch.no_grad():
                rows = self.predict(model, [dict(q) for q in self.questions])
        finally:
            if is_module:
                model.train(was_training)
        score, diag = self.score(list(rows))
        return EvalResult(self.kind, score, {**diag, "epoch": epoch})
