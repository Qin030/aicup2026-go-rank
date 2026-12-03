"""共用 Trainer：Seed、逐 Epoch 訓練、Loss 接口、Epoch 事件（PROJECT_PLAN.md §4.2、§7.2）。

R1、R2、Joint 共用唯一一份。各題只需提供：

* ``loss_fn(model, batch) -> Tensor``：純量 Loss（R1 Triplet／ArcFace、R2 Cross-Entropy 都走這裡）；
  搬裝置、拆 batch 由呼叫端負責。
* ``evaluate(model, epoch) -> EvalResult``（可選）：回傳評估種類與**正式分數**。只有
  ``kind == "full_validation"`` 能更新 Best（§4.2）；Loss 只是診斷，不決定 Best。

紀律：

* **Loss 非有限（NaN／Inf）即停**：拋 ``TrainingAnomaly``，Epoch 事件記 ``status: "anomaly"``，
  不存該 Epoch 的 Last，也不把它當 0 分。
* **評估失敗不是 0 分**：分數非有限時交給 ``CheckpointManager.consider_best`` 判為失敗，事件照實記錄。
* **Resume**：有 ``CheckpointManager`` 時每個 Epoch 結束存 Last；再次 ``fit`` 會從 Last 的下一個 Epoch 接續，
  RNG 一併還原，所以「中斷再續」與「不中斷」結果相同（CPU、確定性運算下逐位元一致）。
  全域 RNG 之外的亂數來源（例如 ``DataLoader(generator=g)`` 的 ``g``）必須透過 ``generators``
  交給 Trainer，狀態才會跟著 Last 存取；沒交出去的獨立 Generator 不在保證範圍內。
* **事件**：每個 Epoch 追加一行到 ``metrics_epoch.jsonl``（§7.2）。順序是「先存 Last、再寫事件」，
  該 Epoch 的事件也一併存進 Last；若在兩者之間中斷，Resume 時補寫（``recovered: true``）。
  中斷後重跑的 Epoch 會再寫一行，以 ``attempt_id`` 區分；``read_metrics`` 對同一 Epoch 取最後一行。
* **Scheduler 每個 Epoch 呼叫一次 ``step()``**（訓練之後、評估之前）。需要逐 batch 調整的排程請包在 ``loss_fn`` 外自理。

本模組不實作 Early Stop、Trial Search（Day 5）與 run_manifest（工具層）。
"""

from __future__ import annotations

import json
import math
import numbers
import os
import random
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

import numpy as np
import torch

from src.common.checkpoint import FULL_VALIDATION, CheckpointManager, capture_rng_state, restore_rng_state
from src.common.event_store import utc_now

TRAINER_VERSION = "trainer.v1"
METRICS_NAME = "metrics_epoch.jsonl"


class TrainingAnomaly(RuntimeError):
    """訓練出現異常（Loss 非有限等）。異常不是 0 分，也不得被當成正常結束。"""


@dataclass(frozen=True)
class EvalResult:
    kind: str                       # "full_validation"、"preview" 等
    score: float | None             # 正式分數；評估失敗時可為 None／NaN
    metrics: dict[str, Any] = field(default_factory=dict)   # 診斷用（Loss、Accuracy…）


@dataclass(frozen=True)
class FitResult:
    status: str                     # "completed"
    start_epoch: int                # 本次從第幾個 Epoch 開始（Resume 時 > 1）
    last_epoch: int                 # 最後完成的 Epoch（1 起算；0 表示一個都沒跑）
    global_step: int                # 累計 optimizer step 數（跨 Resume 延續）
    resumed_from_sha256: str | None
    attempt_id: str


def seed_everything(seed: int, deterministic: bool = False) -> dict[str, Any]:
    """設定 Python、NumPy、Torch（含 CUDA）的種子。回傳要寫進 run_manifest 的紀錄。

    ``deterministic=True`` 要求 cuDNN／Torch 用確定性演算法（較慢；不支援的運算會拋錯）；
    ``False`` 則明確關閉，避免同一程序前一個 Run 的設定殘留。回傳值是**實際生效**的設定。
    """
    if not isinstance(seed, int) or isinstance(seed, bool) or seed < 0:
        raise ValueError(f"seed 必須是非負整數：{seed!r}")
    random.seed(seed)
    np.random.seed(seed % (2 ** 32))
    torch.manual_seed(seed)
    if deterministic:
        # cuBLAS 的確定性需要此環境變數，且必須在第一次 CUDA cuBLAS 呼叫前設定。
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.backends.cudnn.deterministic = bool(deterministic)
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(bool(deterministic))
    return {"seed": seed, "deterministic": torch.are_deterministic_algorithms_enabled(),
            "cudnn_deterministic": torch.backends.cudnn.deterministic,
            "cudnn_benchmark": torch.backends.cudnn.benchmark,
            "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
            "torch_version": torch.__version__, "cuda_available": torch.cuda.is_available()}


def read_metrics(path: str | os.PathLike[str]) -> list[dict[str, Any]]:
    """讀 ``metrics_epoch.jsonl``，同一 Epoch 只留最後一行，依 Epoch 排序。

    每筆事件以一次寫入「整行＋換行」追加，所以**沒有換行結尾的最後一段**只可能是中斷的追加，
    略過不讀（``Trainer.fit`` 開始時會截掉它）。其餘壞行拋例外，不默默略過。
    """
    p = Path(path)
    if not p.exists():
        return []
    by_epoch: dict[int, dict[str, Any]] = {}
    # 以位元組切行：中斷可能停在多位元組 UTF-8 字元中間，整檔先解碼會在讀到完整行之前就失敗。
    *complete, _tail = p.read_bytes().split(b"\n")
    for n, raw in enumerate(complete, start=1):
        if not raw.strip():
            continue
        try:
            rec = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError(f"{p}:{n} 不是合法的 UTF-8 JSON：{exc}") from exc
        if not isinstance(rec, dict) or not isinstance(rec.get("epoch"), int) or isinstance(rec["epoch"], bool):
            raise ValueError(f"{p}:{n} 缺整數 epoch 欄位")
        by_epoch[rec["epoch"]] = rec
    return [by_epoch[e] for e in sorted(by_epoch)]


def _finite(x: Any) -> float | None:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def _nonfinite_names(named: Iterable[tuple[str, torch.Tensor]]) -> list[str]:
    """回傳含 NaN／Inf 的 Tensor 名稱。

    先在各裝置上彙總成一個旗標、每個裝置只同步一次；全部有限時（常態）不逐一檢查。
    逐 Tensor 呼叫 ``bool()`` 在 CUDA 上每個 batch 會同步數百次，嚴重拖慢訓練。
    """
    items = list(named)
    if not items:
        return []
    by_device: dict[torch.device, list[torch.Tensor]] = {}
    for _, t in items:
        by_device.setdefault(t.device, []).append(torch.isfinite(t).all())
    if all(bool(torch.stack(flags).all()) for flags in by_device.values()):
        return []
    return [name for name, t in items if not bool(torch.isfinite(t).all())]


def _metric_value(v: Any) -> Any:
    """診斷指標轉成可寫入事件的值：數值（含 NumPy 純量、0 維 Tensor）轉 float，非有限記 None。"""
    if isinstance(v, torch.Tensor) and v.numel() == 1:
        v = v.item()
    if isinstance(v, numbers.Real) and not isinstance(v, bool):
        return _finite(v)
    return v


class Trainer:
    def __init__(self, *, model: torch.nn.Module, optimizer: torch.optim.Optimizer,
                 loss_fn: Callable[[torch.nn.Module, Any], torch.Tensor],
                 run_dir: str | os.PathLike[str], scheduler: Any = None,
                 checkpoint: CheckpointManager | None = None,
                 evaluate: Callable[[torch.nn.Module, int], EvalResult] | None = None,
                 grad_clip_norm: float | None = None,
                 on_epoch_end: Callable[[dict[str, Any]], None] | None = None,
                 generators: Sequence[torch.Generator] = ()):
        if grad_clip_norm is not None and not (_finite(grad_clip_norm) and grad_clip_norm > 0):
            raise ValueError(f"grad_clip_norm 必須是正的有限數：{grad_clip_norm!r}")
        if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            # 本 Trainer 每個 Epoch 以無參數 step() 推進排程；依指標調整的排程需另行處理。
            raise TypeError("不支援 ReduceLROnPlateau（需要傳入指標）；請在 evaluate 中自行呼叫")
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.loss_fn = loss_fn
        self.checkpoint = checkpoint
        self.evaluate = evaluate
        self.grad_clip_norm = grad_clip_norm
        self.on_epoch_end = on_epoch_end
        if not all(isinstance(g, torch.Generator) for g in generators):
            raise TypeError("generators 只能放 torch.Generator")
        self.generators = list(generators)
        self.run_dir = Path(run_dir)
        self.metrics_path = self.run_dir / METRICS_NAME
        self.global_step = 0

    def _append_metrics(self, rec: dict[str, Any]) -> None:
        self.run_dir.mkdir(parents=True, exist_ok=True)
        line = json.dumps(rec, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n"
        with self.metrics_path.open("a", encoding="utf-8") as f:
            f.write(line)
            f.flush()
            os.fsync(f.fileno())
        if self.on_epoch_end is not None:
            # 隔離 callback 的亂數消耗：Resume 不會重播已記錄 Epoch 的 callback，
            # 若讓它影響 RNG，「中斷再續」與「不中斷」就會分岔。
            state = capture_rng_state()
            gen_states = [g.get_state() for g in self.generators]
            try:
                self.on_epoch_end(dict(rec))
            finally:
                restore_rng_state(state)
                for g, st in zip(self.generators, gen_states):
                    g.set_state(st)

    def _truncate_partial_tail(self) -> int:
        """截掉 metrics 檔中斷追加留下的無換行尾段，回傳截掉的位元組數。完整的行一律不動。"""
        if not self.metrics_path.exists():
            return 0
        with self.metrics_path.open("rb+") as f:
            data = f.read()
            if not data or data.endswith(b"\n"):
                return 0
            keep = data.rfind(b"\n") + 1
            f.truncate(keep)
            f.flush()
            os.fsync(f.fileno())
            return len(data) - keep

    def _train_one_epoch(self, loader: Iterable[Any]) -> tuple[float, int]:
        self.model.train()
        total, n = 0.0, 0
        for batch in loader:
            loss = self.loss_fn(self.model, batch)
            if not isinstance(loss, torch.Tensor) or loss.dim() != 0:
                raise TypeError("loss_fn 必須回傳純量 Tensor")
            value = float(loss.detach())
            if not math.isfinite(value):
                raise TrainingAnomaly(f"第 {n + 1} 個 batch 的 Loss 非有限：{value}")
            self.optimizer.zero_grad(set_to_none=True)
            loss.backward()
            # 有限的 Loss 也可能有非有限梯度（例如 sqrt 在 0）；套用前就擋下，Clip 救不了 NaN。
            bad = _nonfinite_names((name, prm.grad) for name, prm in self.model.named_parameters()
                                   if prm.grad is not None)
            if bad:
                raise TrainingAnomaly(f"第 {n + 1} 個 batch 的梯度非有限：{bad[:5]}")
            if self.grad_clip_norm is not None:
                # 個別梯度有限，總 norm 仍可能溢位成 inf，此時 clip 會把梯度清成 0 而默默丟掉這次更新。
                norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip_norm)
                if not math.isfinite(float(norm)):
                    raise TrainingAnomaly(f"第 {n + 1} 個 batch 的梯度總 norm 非有限：{float(norm)}")
            self.optimizer.step()
            self.global_step += 1
            total += value
            n += 1
        if n == 0:
            raise TrainingAnomaly("訓練資料為空，本 Epoch 沒有任何 batch")
        # 最後防線：參數或 Buffer（如 BatchNorm 統計量）非有限就不得存成 Last。
        bad = _nonfinite_names((name, t) for name, t in
                               list(self.model.named_parameters()) + list(self.model.named_buffers())
                               if t.is_floating_point())
        if bad:
            raise TrainingAnomaly(f"Epoch 結束時參數非有限：{bad[:5]}")
        return total / n, n

    def fit(self, train_loader: Iterable[Any], *, epochs: int, resume: bool = True) -> FitResult:
        """訓練到第 ``epochs`` 個 Epoch（1 起算、含）。Resume 時從 Last 的下一個 Epoch 接續。"""
        if not isinstance(epochs, int) or isinstance(epochs, bool) or epochs < 0:
            raise ValueError(f"epochs 必須是非負整數：{epochs!r}")
        if (not resume and self.checkpoint is not None
                and "last" in (self.checkpoint.manifest() or {}).get("files", {})):
            raise ValueError("resume=False 但模型資料夾已有 last.ckpt：從頭訓練會覆寫既有 Run 的狀態；"
                             "請換一個 model_dir，或用 resume=True 接續")
        attempt_id = uuid.uuid4().hex[:12]
        start, sha = 1, None
        self.global_step = 0
        truncated = self._truncate_partial_tail()   # 否則新事件會黏在殘缺行後面
        if resume and self.checkpoint is not None:
            st = self.checkpoint.resume(model=self.model, optimizer=self.optimizer, scheduler=self.scheduler)
            if st is not None:
                self._restore_generators(st.extra.get("generator_states"))
                start, sha, self.global_step = st.epoch + 1, st.sha256, st.step
                self._recover_metrics(st.epoch, st.sha256, st.extra.get("epoch_record"))
        epoch = start - 1
        for epoch in range(start, epochs + 1):
            t0 = time.perf_counter()
            rec: dict[str, Any] = {"trainer_version": TRAINER_VERSION, "attempt_id": attempt_id,
                                   "epoch": epoch, "started_at": utc_now()}
            if truncated and epoch == start:
                rec["metrics_tail_truncated_bytes"] = truncated
            try:
                train_loss, n_batches = self._train_one_epoch(train_loader)
            except TrainingAnomaly as exc:
                rec.update(status="anomaly", error=str(exc), finished_at=utc_now(),
                           seconds=round(time.perf_counter() - t0, 3))
                self._append_metrics(rec)
                raise
            lr = [g["lr"] for g in self.optimizer.param_groups]
            if self.scheduler is not None:
                self.scheduler.step()
            rec.update(status="ok", train_loss=train_loss, n_batches=n_batches, lr=lr)
            if self.evaluate is not None:
                ev = self.evaluate(self.model, epoch)
                score = _finite(ev.score)
                rec["eval"] = {"kind": ev.kind, "score": score,
                               "score_valid": score is not None,
                               "metrics": {k: _metric_value(v) for k, v in ev.metrics.items()}}
                if self.checkpoint is not None:
                    d = self.checkpoint.consider_best(score=ev.score, evaluation_kind=ev.kind,
                                                      model=self.model, optimizer=self.optimizer,
                                                      scheduler=self.scheduler, epoch=epoch,
                                                      step=self.global_step)
                    rec["best"] = {"updated": d.updated, "reason": d.reason, "best_score": self.checkpoint.best_score()}
                elif ev.kind == FULL_VALIDATION and score is None:
                    rec["eval"]["note"] = "評估失敗：分數非有限，不當 0 分"
            rec.update(global_step=self.global_step, finished_at=utc_now(),
                       seconds=round(time.perf_counter() - t0, 3))
            json.dumps(rec, allow_nan=False)   # 先確認事件可序列化，免得存了 Last 卻寫不出事件
            if self.checkpoint is not None:
                entry = self.checkpoint.save_last(model=self.model, optimizer=self.optimizer,
                                                  scheduler=self.scheduler, epoch=epoch, step=self.global_step,
                                                  extra={"epoch_record": dict(rec),
                                                         "generator_states": [g.get_state() for g in self.generators]})
                rec["last_sha256"] = entry["sha256"]
            self._append_metrics(rec)
        return FitResult(status="completed", start_epoch=start, last_epoch=max(epoch, start - 1),
                         global_step=self.global_step, resumed_from_sha256=sha, attempt_id=attempt_id)

    def _restore_generators(self, states: list[torch.Tensor] | None) -> None:
        states = states or []
        if len(states) != len(self.generators):
            raise ValueError(f"last.ckpt 存了 {len(states)} 個 Generator 狀態，本次傳入 {len(self.generators)} 個；"
                             "無法保證接續的批次順序與不中斷時相同")
        for g, st in zip(self.generators, states):
            g.set_state(st.cpu())

    def _recover_metrics(self, epoch: int, sha256: str, record: dict[str, Any] | None) -> None:
        """Last 已存但事件沒寫到（兩者之間中斷）時，用 Last 裡保存的事件補寫一行。"""
        have = {r["epoch"]: r for r in read_metrics(self.metrics_path)}
        if have.get(epoch, {}).get("last_sha256") == sha256 or record is None:
            return
        self._append_metrics({**record, "last_sha256": sha256, "recovered": True})
