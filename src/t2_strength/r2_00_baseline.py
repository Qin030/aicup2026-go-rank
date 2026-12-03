"""R2-00：官方 R2 棋力預測 Baseline 的本機復刻（``modified_baseline``）。PROJECT_PLAN.md §3.3、§3.6 E01。

與官方相同（``docs/official_code_map.md`` §2；``AICup-2026-Tutorial-main/`` 唯讀，只在測試裡匯入比對）：

* **特徵**：``SGFParseRankPrediction(history_length=250)``——開局與每一手（含 Pass）後的盤面取最後 250 個，
  每個盤面黑、白各一層（共 500 層），不足時前方補空盤；方向是官方的轉置（同 ``board.to_official_r2_plane``）；
  不擺讓子、不含目標執色（官方都沒有）。測試逐格比對官方輸出。
* **模型**：``GoRankResNet``——主幹 256 通道 × 20 區塊，Head 為 1×1 卷積 6 通道 → 全連接 722 → Dropout 0.5 → 十級。
  官方權重可原樣載入（``load_official``），測試以同一組權重比對輸出。
* **訓練**：每局一筆、標籤是該列玩家的等級（官方十級順序 ``LEVELS``）；AdamW、lr 1e-3、Cross-Entropy、5 個 Epoch，
  最後一個不滿的 batch 照樣訓練（官方 ``partial=True``）。
* **推論**：每題各局 softmax 平均後 argmax。

本機的修改（逐項寫進 ``run_manifest.json`` 的 ``modifications``；結果只能稱 ``modified_baseline``）：

* **8 GB 顯存**：BF16 混合精度保留 batch 256，或 FP32 縮小 batch。``bench`` 在真實資料上實測各候選的峰值顯存與
  每秒樣本數，依預先固定的規則選（峰值 reserved < 7 GiB 中最快者；APR-20261018-12）。
* **資料**：只用正式切分的 Train（官方：全量扣掉隨機的驗證局）；每個 Epoch 對全部訓練局重新隨機排列
  （官方：WebDataset 分片順序＋1000 筆緩衝洗牌）；特徵在 DataLoader worker 即時計算，不預建分片。
* **選 Best**：Pilot 題目的正式 R2 分數（官方：驗證局 accuracy；PROJECT_PLAN.md §4.2）。每局 accuracy 仍記為診斷，
  ``comparison.json`` 另列「若依 accuracy 會選哪個 Epoch」。
* **決定性模式**預設開啟（同 W1 範本；官方未設）。

紀律：分數只寫進本次 Run 目錄；``exp/t2/registry.jsonl`` 由作者確認評估與版本證據後經 ``event_store`` 寫入。
Run 目錄不覆寫，已存在時只能以 ``--resume`` 接續同一設定（只允許改 epochs）。
``--max-train-games``／``--max-questions`` 只供冒煙：設了就是 L2 冒煙，不是完整協定（L3）。

用法：
    python -m src.t2_strength.r2_00_baseline bench --config configs/experiments/R2-00.yaml --run-dir exp/t2/runs/<id>
    python -m src.t2_strength.r2_00_baseline train --config configs/experiments/R2-00.yaml --run-dir exp/t2/runs/<id> \\
        [--precision bf16 --batch-size 256] [--resume]
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import gc
import hashlib
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

from src.common.board import replay
from src.common.checkpoint import FULL_VALIDATION, CheckpointManager
from src.common.encoder import TRUNK_PREFIXES, ResNetTrunk
from src.common.evaluator import TaskEvaluator, check_checkpoint_compatible, metric_name
from src.common.event_store import utc_now
from src.common.schema import LEVELS, RANK_TO_ID
from src.common.sgf_parser import BOARD_SIZE, parse_sgf
from src.common.trainer import EvalResult, Trainer, TrainingAnomaly, read_metrics, seed_everything
from src.t2_strength.minimal_baseline import BaselineError, environment, load_questions, prepare_run_dir
from tools import score_local
from tools.dataset_audit import AuditInputError, file_sha256, load_partition, read_partition_games, resolve_inputs

R2_00_VERSION = "r2_00_baseline.v1"
# 官方 rank-prediction.ipynb 的原始設定（docs/official_code_map.md §2）
OFFICIAL = {"history": 250, "channels": 256, "blocks": 20, "batch_size": 256, "lr": 1e-3, "epochs": 5, "precision": "fp32"}
PRECISIONS = ("fp32", "bf16")
TRAIN_PARTITION = "train"              # 擬合只用 Train；Pilot／Calibration／Validation／Holdout 都不得參與擬合
SELECTION_PARTITION = "pilot"          # R2 的 Best／Epoch 選擇只用 Pilot（PROJECT_PLAN.md §3.6.5 第 4 點）
CONFIG_KEYS = ("seed", "epochs", "history", "channels", "blocks", "batch_size", "lr", "precision", "train_partition",
               "max_train_games", "max_questions", "deterministic")
GIB = 1024 ** 3


class R2BaselineError(RuntimeError):
    """輸入不一致、設定不合法或 Run 目錄狀態不允許。"""


# --- 特徵 -------------------------------------------------------------------

def official_planes(sgf_text: str, history: int = OFFICIAL["history"]) -> np.ndarray | None:
    """單局 → ``(2 * history, 19, 19)`` uint8，逐格等於官方 ``features_from_sgf_content``（官方是 float32）。

    第 ``2k``／``2k+1`` 層是倒數第 ``history - k`` 個盤面的黑子／白子。無法解析回 None（錯誤隔離，不中斷整批）。
    """
    res = parse_sgf(sgf_text)
    if res.game is None:
        return None
    states = np.asarray(replay(res.game, apply_setup=False).states, dtype=np.int8)[-history:]
    states = np.transpose(states[:, ::-1, :], (0, 2, 1))       # 每個盤面做 to_official_r2_plane（flipud 後轉置）
    planes = np.zeros((2 * history, BOARD_SIZE, BOARD_SIZE), dtype=np.uint8)
    pad = history - len(states)
    planes[2 * pad::2] = states == 1
    planes[2 * pad + 1::2] = states == -1
    return planes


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


class PlanesDataset(torch.utils.data.Dataset):
    """第 i 局 → ``(特徵, targets[i])``；無法解析時特徵為 None，由 ``collate`` 剔除並計數。"""

    def __init__(self, texts: GameTexts, targets: np.ndarray, history: int):
        if len(texts) != len(targets):
            raise R2BaselineError("棋譜與標籤筆數不同")
        self.texts, self.targets, self.history = texts, targets, history

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, i: int) -> tuple[torch.Tensor | None, int]:
        p = official_planes(self.texts[i], self.history)
        return (None if p is None else torch.from_numpy(p)), int(self.targets[i])


def collate(items: list[tuple[torch.Tensor | None, int]]) -> tuple[torch.Tensor | None, torch.Tensor | None, int]:
    """``(x, targets, 剔除的局數)``；整批都無法解析時 x、targets 為 None。"""
    ok = [(x, t) for x, t in items if x is not None]
    if not ok:
        return None, None, len(items)
    return torch.stack([x for x, _ in ok]), torch.tensor([t for _, t in ok], dtype=torch.long), len(items) - len(ok)


def make_loader(ds: PlanesDataset, *, batch_size: int, workers: int, device: torch.device, shuffle: bool,
                generator: torch.Generator | None = None) -> torch.utils.data.DataLoader:
    """不保留 worker（``persistent_workers=False``）：每個 Epoch 建新的 iterator，都先從 ``generator`` 抽 worker 種子
    再抽洗牌種子。保留 worker 時只有第一個 Epoch 抽 worker 種子，Resume 後新建的 iterator 會多抽一次，
    接續的洗牌順序就與不中斷時不同。重建 worker 每個 Epoch 只花數秒。"""
    extra: dict[str, Any] = {"persistent_workers": False, "prefetch_factor": 4} if workers > 0 else {}
    return torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=shuffle, generator=generator,
                                       num_workers=workers, collate_fn=collate, pin_memory=device.type == "cuda",
                                       drop_last=False, **extra)


# --- 模型 -------------------------------------------------------------------

class GoRankNet(nn.Module):
    """官方 ``GoRankResNet`` 同構：共用主幹（參數名與官方相同）＋官方 Head（參數名也相同）。"""

    def __init__(self, history: int, channels: int, blocks: int, num_classes: int = len(LEVELS)):
        super().__init__()
        cells = BOARD_SIZE * BOARD_SIZE
        self.trunk = ResNetTrunk(2 * history, channels, blocks)
        self.conv_in2 = nn.Conv2d(channels, 6, kernel_size=1)
        self.bn_in2 = nn.BatchNorm2d(6)
        self.fc = nn.Linear(6 * cells, 2 * cells)
        self.dropout = nn.Dropout(p=0.5)
        self.fc_2 = nn.Linear(2 * cells, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = F.relu(self.bn_in2(self.conv_in2(self.trunk(x))))
        out = F.relu(self.fc(out.flatten(1)))
        return self.fc_2(self.dropout(out))

    def load_official(self, official_state: dict[str, torch.Tensor]) -> None:
        """載入官方 ``GoRankResNet`` 的 ``state_dict``。先比對全部鍵與形狀，不符就拋例外且不改動任何參數。"""
        mapped = {(f"trunk.{k}" if k.startswith(TRUNK_PREFIXES) else k): v for k, v in official_state.items()}
        own = self.state_dict()
        missing, extra = sorted(set(own) - set(mapped)), sorted(set(mapped) - set(own))
        shape = sorted(k for k in set(own) & set(mapped) if tuple(own[k].shape) != tuple(mapped[k].shape))
        if missing or extra or shape:
            raise R2BaselineError(f"與官方模型不同構：缺 {missing}、多 {extra}、形狀不符 {shape}")
        self.load_state_dict(mapped, strict=True)


def autocast(device: torch.device, precision: str) -> contextlib.AbstractContextManager:
    if precision == "bf16":
        return torch.autocast(device_type=device.type, dtype=torch.bfloat16)
    return contextlib.nullcontext()


def make_loss_fn(device: torch.device, precision: str):
    """Trainer 的 ``loss_fn``：uint8 特徵在 GPU 上轉 float，前向在指定精度下算，Cross-Entropy 一律以 float32 計。"""
    def loss_fn(m: nn.Module, batch: Any) -> torch.Tensor:
        xb, yb = batch
        with autocast(device, precision):
            logits = m(xb.to(device, non_blocking=True).float())
        return F.cross_entropy(logits.float(), yb.to(device, non_blocking=True))
    return loss_fn


# --- 資料讀取 ---------------------------------------------------------------

def _key(seed: int, *parts: Any) -> str:
    return hashlib.sha256("|".join([R2_00_VERSION, str(seed), *map(str, parts)]).encode()).hexdigest()


def load_train(args: argparse.Namespace) -> tuple[dict[str, Any], GameTexts, np.ndarray, dict[str, int]]:
    """正式切分的訓練局（棋譜原文＋玩家等級）。``max_train_games`` 依種子雜湊取子集，與輸入順序無關。"""
    files = resolve_inputs([args.input])
    split_manifest, wanted, _ = load_partition(Path(args.split_dir), task="r2", data_kind=args.data_kind,
                                               partition=args.train_partition, files=files)
    records, sgf = read_partition_games(files, wanted, game_key=False)
    recs = sorted((r for r in records if r["rank"] in RANK_TO_ID), key=lambda r: _key(args.seed, "train", r["source"], r["row"]))
    if args.max_train_games is not None:
        recs = recs[:args.max_train_games]
    if not recs:
        raise R2BaselineError("Train 切分沒有可用棋局")
    texts = GameTexts([sgf[(r["source"], r["row"])] for r in recs])
    labels = np.array([RANK_TO_ID[r["rank"]] for r in recs], dtype=np.int64)
    stats = {"games": len(recs), **{f"label_{lv}": int((labels == RANK_TO_ID[lv]).sum()) for lv in LEVELS}}
    return split_manifest, texts, labels, stats


def load_eval_questions(args: argparse.Namespace, split_manifest: dict[str, Any]
                        ) -> tuple[list[dict[str, Any]], dict[str, str], dict[str, Any]]:
    rows, truth, qm = load_questions(Path(args.questions_dir), split_manifest)
    # 每個 Epoch 的評估會決定 Best，是「選擇」；R2 的所有選擇只用 Pilot。Validation 只在最後對凍結管線評估一次、
    # Holdout 須批准才開封。
    if qm.get("partition") != SELECTION_PARTITION:
        raise R2BaselineError(f"選 Best 的題目必須出自 {SELECTION_PARTITION!r} 切分：本次是 {qm.get('partition')!r}")
    if args.max_questions is not None:
        keep = set(sorted(truth, key=lambda q: _key(args.seed, "question", q))[:args.max_questions])
        rows = [r for r in rows if r["question_id"] in keep]
        truth = {q: a for q, a in truth.items() if q in keep}
    return rows, truth, qm


# --- 推論 -------------------------------------------------------------------

class QuestionPredictor:
    """``TaskEvaluator`` 的 predict：每題各局 softmax 平均後 argmax（同官方）。最近一次的機率與每局 accuracy 留在物件上。"""

    def __init__(self, q_rows: list[dict[str, Any]], truth: dict[str, str], *, history: int, device: torch.device,
                 batch_size: int, workers: int, precision: str):
        games = [(qi, r[f"sgf_{k}"]) for qi, r in enumerate(q_rows) for k in range(1, r["num_games"] + 1)]
        self.q_rows = q_rows
        self.owner = np.array([qi for qi, _ in games], dtype=np.int64)
        self.game_label = np.array([RANK_TO_ID[truth[q_rows[qi]["question_id"]]] for qi, _ in games], dtype=np.int64)
        self.bounds = np.searchsorted(self.owner, np.arange(len(q_rows) + 1))   # games 依題目連續排列
        self.ds = PlanesDataset(GameTexts([g for _, g in games]), np.arange(len(games)), history)
        self.device, self.batch_size, self.workers, self.precision = device, batch_size, workers, precision
        self.question_probs: dict[str, np.ndarray] = {}
        self.diagnostics: dict[str, Any] = {}

    def __call__(self, model: nn.Module, questions: list[dict[str, Any]]) -> list[dict[str, Any]]:
        t0 = time.perf_counter()
        probs = np.full((len(self.ds), len(LEVELS)), np.nan, dtype=np.float32)
        loader = make_loader(self.ds, batch_size=self.batch_size, workers=self.workers, device=self.device, shuffle=False)
        failed = 0
        for x, idx, n_bad in loader:
            failed += n_bad
            if x is None:
                continue
            with autocast(self.device, self.precision):
                logits = model(x.to(self.device, non_blocking=True).float())
            probs[idx.numpy()] = F.softmax(logits.float(), dim=1).cpu().numpy()
        ok = ~np.isnan(probs[:, 0])
        self.question_probs = {}
        for qi, r in enumerate(self.q_rows):
            p = probs[self.bounds[qi]:self.bounds[qi + 1]]
            p = p[~np.isnan(p[:, 0])]
            if len(p):
                self.question_probs[r["question_id"]] = p.mean(0)
        self.diagnostics = {"games": int(len(self.ds)), "games_failed": int(failed),
                            "game_accuracy": float((probs[ok].argmax(1) == self.game_label[ok]).mean()) if ok.any() else None,
                            "eval_seconds": round(time.perf_counter() - t0, 2)}
        wanted = {q["question_id"] for q in questions}
        # 某題全部無法解析時不作答：缺列由計分器記為違規，不偽造答案
        return [{"question_id": q, "pred_rank": LEVELS[int(p.argmax())]} for q, p in self.question_probs.items() if q in wanted]


class _Progress:
    """Trainer 逐 batch 迭代的包裝：剔除整批無法解析的 batch、累計剔除局數，每 ``log_every`` 個 batch 寫一行進度。

    ``data_wait_seconds`` 是主程序等 DataLoader 的時間（Loss 取值會同步 GPU，所以等待時間不含 GPU 計算）。
    """

    def __init__(self, loader: torch.utils.data.DataLoader, path: Path, *, log_every: int, epoch_offset: int,
                 device: torch.device):
        self.loader, self.path, self.log_every, self.epoch, self.device = loader, path, log_every, epoch_offset, device
        self.parse_failed = 0
        self.samples = 0
        self.seconds = 0.0

    def __len__(self) -> int:
        return len(self.loader)

    def _log(self, rec: dict[str, Any]) -> None:
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def __iter__(self) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        self.epoch += 1
        t0 = time.perf_counter()
        wait, n, samples = 0.0, 0, 0
        it = iter(self.loader)
        while True:
            t = time.perf_counter()
            try:
                x, y, bad = next(it)
            except StopIteration:
                break
            wait += time.perf_counter() - t
            self.parse_failed += bad
            if x is None:
                continue
            n += 1
            samples += len(y)
            yield x, y
            if n % self.log_every == 0:
                el = time.perf_counter() - t0
                self._log({"at": utc_now(), "epoch": self.epoch, "batch": n, "of": len(self.loader), "samples": samples,
                           "seconds": round(el, 1), "samples_per_second": round(samples / el, 1),
                           "data_wait_seconds": round(wait, 1), "parse_failed_total": self.parse_failed,
                           "gpu_peak_allocated_gib": round(torch.cuda.max_memory_allocated(self.device) / GIB, 3)
                           if self.device.type == "cuda" else None})
        el = time.perf_counter() - t0
        self.samples += samples
        self.seconds += el
        self._log({"at": utc_now(), "epoch": self.epoch, "batch": n, "of": len(self.loader), "samples": samples,
                   "seconds": round(el, 1), "samples_per_second": round(samples / el, 1) if el else None,
                   "data_wait_seconds": round(wait, 1), "parse_failed_total": self.parse_failed, "epoch_train_done": True})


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


def modifications(config: dict[str, Any]) -> list[str]:
    """本次設定與官方 notebook 的全部差異（``modified_baseline`` 的內容）。"""
    mods = ["訓練資料：正式切分 " + config["train_partition"] + "（官方：全量扣掉隨機驗證局）",
            "Best：" + config["question_partition"] + " 題目的正式 R2 分數（官方：驗證局 accuracy）",
            "洗牌：每 Epoch 全部訓練局重新隨機排列；特徵在 DataLoader 即時計算（官方：WebDataset 分片＋1000 筆緩衝）"]
    if config["precision"] != OFFICIAL["precision"]:
        mods.append(f"精度：訓練與推論皆用 {config['precision']} 混合精度（官方 fp32）")
    for k in ("batch_size", "history", "channels", "blocks", "lr"):
        if config[k] != OFFICIAL[k]:
            mods.append(f"{k}：{config[k]}（官方 {OFFICIAL[k]}）")
    if config["epochs"] != OFFICIAL["epochs"]:
        mods.append(f"epochs：{config['epochs']}（官方 {OFFICIAL['epochs']}）")
    if config["deterministic"]:
        mods.append("決定性演算法開啟（官方未設）")
    if config["max_train_games"] is not None:
        mods.append(f"冒煙：訓練局取 {config['max_train_games']} 局子集")
    if config["max_questions"] is not None:
        mods.append(f"冒煙：評估題取 {config['max_questions']} 題子集")
    return mods


def evidence_level(config: dict[str, Any]) -> str:
    if config["data_kind"] != "real":
        return "L1"
    smoke = config["max_train_games"] is not None or config["max_questions"] is not None
    return "L2" if smoke else "L3"


# --- 訓練 -------------------------------------------------------------------

def train(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.perf_counter()
    run_dir = Path(args.run_dir)
    split_manifest, texts, labels, train_stats = load_train(args)
    q_rows, truth, qm = load_eval_questions(args, split_manifest)
    config = {k: getattr(args, k) for k in CONFIG_KEYS} | {
        "r2_00_version": R2_00_VERSION, "data_kind": args.data_kind, "split_hash": split_manifest["split_hash"],
        "questions_hash": qm["questions_hash"], "question_partition": qm["partition"]}
    prepare_run_dir(run_dir, config, args.resume)
    device = resolve_device(args.device)
    seed_info = seed_everything(args.seed, deterministic=args.deterministic)
    if not args.resume:
        _write_json(run_dir / "resolved_config.json", config)
        _write_json(run_dir / "environment.json", {
            **environment(), "device": str(device), "seed": seed_info, "dataloader_workers": args.workers,
            "allow_tf32": {"matmul": torch.backends.cuda.matmul.allow_tf32, "cudnn": torch.backends.cudnn.allow_tf32}})
        _write_json(run_dir / "run_manifest.json", {
            "run_id": run_dir.name, "task": "R2", "experiment_id": "R2-00", "r2_00_version": R2_00_VERSION,
            "purpose": "R2-00 官方 R2 Baseline 復刻（E01）", "baseline_kind": "modified_baseline",
            "modifications": modifications(config), "evidence_level": evidence_level(config),
            "registry": "not_written（作者確認評估與版本證據後經 event_store 寫入）",
            "config_file": args.config, "config_sha256": file_sha256(Path(args.config)) if args.config else None,
            "git_commit": _git("rev-parse", "HEAD"), "git_dirty": bool(_git("status", "--porcelain")),
            "common_commit": _git("log", "-1", "--format=%H", "--", "src/common"),
            "metric_name": metric_name("R2"), "metric_version": score_local.METRIC_VERSION,
            "data_hash": split_manifest.get("data_hash"), "split_hash": split_manifest["split_hash"],
            "questions_hash": qm["questions_hash"], "seed": args.seed, "created_at": utc_now(),
            "stop_rule": f"固定 {args.epochs} 個 Epoch；Best 依 {qm['partition']} 本機題目的正式 R2 分數"})

    gen = torch.Generator().manual_seed(args.seed)
    ckpt = CheckpointManager(run_dir / "models" / run_dir.name, model_id=run_dir.name, metric_name=metric_name("R2"),
                             metric_version=score_local.METRIC_VERSION)
    check_checkpoint_compatible("R2", ckpt)
    done = int(((ckpt.manifest() or {}).get("files", {}).get("last") or {}).get("epoch", 0))
    loader = _Progress(make_loader(PlanesDataset(texts, labels, args.history), batch_size=args.batch_size,
                                   workers=args.workers, device=device, shuffle=True, generator=gen),
                       run_dir / "progress.jsonl", log_every=args.log_every, epoch_offset=done, device=device)
    model = GoRankNet(args.history, args.channels, args.blocks).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    predictor = QuestionPredictor(q_rows, truth, history=args.history, device=device, batch_size=args.batch_size,
                                  workers=args.workers, precision=args.precision)
    evaluator = TaskEvaluator("R2", q_rows, truth, predictor, kind=FULL_VALIDATION, split_name=qm["partition"])

    def evaluate(m: nn.Module, epoch: int) -> EvalResult:
        ev = evaluator(m, epoch)
        return EvalResult(ev.kind, ev.score, {**ev.metrics, **predictor.diagnostics})

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t_train = time.perf_counter()
    fit = Trainer(model=model, optimizer=opt, loss_fn=make_loss_fn(device, args.precision), run_dir=run_dir,
                  checkpoint=ckpt, evaluate=evaluate, generators=[gen]).fit(loader, epochs=args.epochs, resume=args.resume)
    fit_seconds = time.perf_counter() - t_train

    # 推論：用 Best（沒有合法評估就沒有 Best，退回 Last 並明寫）
    used = "best" if "best" in (ckpt.manifest() or {}).get("files", {}) else "last"
    model.load_state_dict(ckpt.load(used)["model"])
    model.eval()
    with torch.no_grad():
        preds = predictor(model, q_rows)
    sub = run_dir / "submission_r2_local.csv"
    with sub.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["question_id", "pred_rank"])
        w.writeheader()
        w.writerows(preds)
    score, diag = evaluator.score(preds)
    report = score_local.score_r2(preds, [{"question_id": q, "rank": a} for q, a in truth.items()])
    pq = {r["question_id"]: r for r in report.per_question}
    n_of = {q["question_id"]: q["num_games"] for q in q_rows}
    pd.DataFrame([{**p, "num_games": n_of[p["question_id"]],
                   **{f"p_{lv}": float(predictor.question_probs[p["question_id"]][i]) for i, lv in enumerate(LEVELS)}}
                  for p in preds]).to_parquet(run_dir / "val_predictions.parquet", index=False)
    pd.DataFrame([{**pq[q["question_id"]], "num_games": q["num_games"]} for q in q_rows if q["question_id"] in pq]
                 ).to_parquet(run_dir / "per_question_scores.parquet", index=False)
    dry = score_local.validate_submission("R2", sub, expect_rows=len(q_rows), require_both_pools=False)
    expected_issue = [i for i in dry["issues"] if "缺 pub_／priv_ 前綴" in i]
    dry_run = {**dry, "known_local_issue": expected_issue,
               "format_valid_except_local_ids": len(dry["issues"]) == len(expected_issue),
               "note": "本機題號刻意不帶 pub_／priv_（不對應官方池），前綴缺失是預期內；其餘檢查須全過。官方格式 L2 需 11/04 的官方 Sample"}
    _write_json(run_dir / "dry_run.json", dry_run)

    epochs = [r for r in read_metrics(run_dir / "metrics_epoch.jsonl") if r.get("status") == "ok" and r.get("eval")]
    def _metric(value: Any) -> float:                          # 缺值排最後；0.0 是合法值，不可當成缺值
        return -1.0 if value is None else float(value)
    by_acc = max(epochs, key=lambda r: _metric(r["eval"]["metrics"].get("game_accuracy")), default=None)
    by_score = max(epochs, key=lambda r: _metric(r["eval"].get("score")), default=None)
    resource = {"device": str(device), "wall_seconds_total": round(time.perf_counter() - t0, 2),
                "fit_seconds": round(fit_seconds, 2), "train_loop_seconds": round(loader.seconds, 2),
                "train_samples": loader.samples,
                "train_samples_per_second": round(loader.samples / loader.seconds, 1) if loader.seconds else None,
                "workers": args.workers, "precision": args.precision, "batch_size": args.batch_size,
                "peak_gpu_memory_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
                "peak_gpu_memory_reserved_bytes": torch.cuda.max_memory_reserved(device) if device.type == "cuda" else None,
                "train_games": train_stats["games"], "train_parse_failed": loader.parse_failed,
                "epochs_run": fit.last_epoch - fit.start_epoch + 1, "paid_gpu_cost": 0}
    _write_json(run_dir / "resource_usage.json", resource)
    result = {"run_id": run_dir.name, "experiment_id": "R2-00", "checkpoint_used": used, "best_score": ckpt.best_score(),
              "final_score": score, "by_num_games": diag.get("by_num_games"), "n_questions": len(q_rows),
              "n_predicted": len(preds), "violations": diag.get("violations"), "train_stats": train_stats,
              "eval_diagnostics": predictor.diagnostics,
              "best_epoch_by_score": by_score["epoch"] if by_score else None,
              "best_epoch_by_game_accuracy": by_acc["epoch"] if by_acc else None,
              "fit": {"start_epoch": fit.start_epoch, "last_epoch": fit.last_epoch, "global_step": fit.global_step,
                      "resumed_from_sha256": fit.resumed_from_sha256},
              "dry_run_format_valid_except_local_ids": dry_run["format_valid_except_local_ids"],
              "evidence_level": evidence_level(config), "metric_version": score_local.METRIC_VERSION,
              "registry": "not_written"}
    _write_json(run_dir / "comparison.json", result)
    return result


# --- 顯存與吞吐實測 ---------------------------------------------------------

def parse_candidates(text: str) -> list[tuple[str, int]]:
    out = []
    for item in text.split(","):
        prec, _, bs = item.strip().partition(":")
        if prec not in PRECISIONS or not bs.isdigit() or int(bs) < 1:
            raise R2BaselineError(f"候選格式為 精度:batch（精度 {PRECISIONS}）：{item!r}")
        out.append((prec, int(bs)))
    if len(set(out)) != len(out):
        raise R2BaselineError(f"候選重複：{text!r}")
    return out


def choose(results: list[dict[str, Any]], vram_limit_bytes: int) -> dict[str, Any] | None:
    """預先固定的規則（APR-20261018-12）：沒有 OOM 或數值異常、峰值 reserved < 上限的候選中，每秒樣本數最高者。"""
    ok = [r for r in results if not r.get("oom") and not r.get("anomaly") and r["peak_reserved_bytes"] < vram_limit_bytes]
    return max(ok, key=lambda r: r["samples_per_second"], default=None)


class _TimedSteps:
    """bench 用的 batch 來源：給 Trainer 恰好 ``warmup + steps`` 個 batch，從第 ``warmup`` 個 batch 起計時到最後一步結束。
    計時的是 Trainer 實際的一步（前向、反向、梯度有限檢查、更新、取 Loss 值），與正式訓練相同
    。Trainer 每步取 Loss 值會同步 GPU，所以下一次取 batch 時上一步已算完。
    """

    def __init__(self, loader: torch.utils.data.DataLoader, *, warmup: int, steps: int, device: torch.device):
        self.loader, self.warmup, self.steps, self.device = loader, warmup, steps, device
        self.samples, self.seconds, self.wait = 0, None, 0.0

    def __iter__(self) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        it = iter(self.loader)
        t_start = 0.0
        for step in range(self.warmup + self.steps):
            t = time.perf_counter()
            x, y, _ = next(it)
            if x is None:
                raise R2BaselineError("實測用的訓練局整批無法解析")
            if step >= self.warmup:
                self.wait += time.perf_counter() - t
                self.samples += len(y)
            if step == self.warmup:
                self._sync()
                t_start = time.perf_counter()
            yield x, y
        self._sync()
        self.seconds = time.perf_counter() - t_start

    def _sync(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)


def _bench_one(args: argparse.Namespace, ds: PlanesDataset, device: torch.device, prec: str, bs: int) -> dict[str, Any]:
    """一個候選：以正式訓練同一個 Trainer 與 ``loss_fn`` 跑 ``warmup + steps`` 步（不存 Checkpoint、不評估）。"""
    model = GoRankNet(args.history, args.channels, args.blocks).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    timed = _TimedSteps(make_loader(ds, batch_size=bs, workers=args.workers, device=device, shuffle=False),
                        warmup=args.warmup, steps=args.steps, device=device)
    with tempfile.TemporaryDirectory(prefix="r2_00_bench_") as tmp:     # Trainer 的 metrics 不留在實測目錄
        Trainer(model=model, optimizer=opt, loss_fn=make_loss_fn(device, prec), run_dir=tmp).fit(
            timed, epochs=1, resume=False)
    return {"samples_per_second": round(timed.samples / timed.seconds, 1), "measured_samples": timed.samples,
            "measured_seconds": round(timed.seconds, 2), "data_wait_seconds": round(timed.wait, 2),
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
            "step": "src.common.trainer.Trainer（與 train 子指令同一個 loss_fn）"}


def bench(args: argparse.Namespace) -> dict[str, Any]:
    out_dir = Path(args.run_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise R2BaselineError(f"{out_dir} 已有內容；實測結果不覆寫，請換目錄")
    if args.warmup < 0:
        raise R2BaselineError(f"warmup 不可為負：{args.warmup}")
    device = resolve_device(args.device)
    if device.type != "cuda":
        raise R2BaselineError("顯存實測需要 CUDA")
    candidates = parse_candidates(args.candidates)
    need = (args.warmup + args.steps) * max(bs for _, bs in candidates)
    args.max_train_games = need if args.max_train_games is None else min(need, args.max_train_games)
    split_manifest, texts, labels, stats = load_train(args)
    if stats["games"] < need:
        raise R2BaselineError(f"訓練局不足：需要 {need}，只有 {stats['games']}")
    ds = PlanesDataset(texts, labels, args.history)
    results = []
    for prec, bs in candidates:
        seed_info = seed_everything(args.seed, deterministic=args.deterministic)
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        rec: dict[str, Any] = {"precision": prec, "batch_size": bs, "oom": False, "seed": seed_info}
        try:
            rec.update(_bench_one(args, ds, device, prec, bs))
        except torch.cuda.OutOfMemoryError as exc:
            rec.update(oom=True, error=str(exc).splitlines()[0])
        except TrainingAnomaly as exc:                       # NaN／Inf：異常不是可用的候選，也不當作 0
            rec.update(anomaly=True, error=str(exc))
        # 模型、Optimizer、最後一步的 logits／loss（經 autograd 節點參照參數與梯度）都是 _bench_one 的區域變數，
        # 返回或例外結束後即可回收；清乾淨再量下一個候選，峰值才不會含前一個候選的殘留。
        gc.collect()
        torch.cuda.empty_cache()
        rec["peak_reserved_gib"] = round(rec["peak_reserved_bytes"] / GIB, 3) if "peak_reserved_bytes" in rec else None
        results.append(rec)
    limit = int(args.vram_limit_gib * GIB)
    winner = choose(results, limit)
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {"run_id": out_dir.name, "experiment_id": "R2-00", "kind": "vram_throughput_bench", "r2_00_version": R2_00_VERSION,
              "rule": f"沒有 OOM、峰值 reserved < {args.vram_limit_gib} GiB 的候選中，每秒樣本數最高者（APR-20261018-12）",
              "approval_id": "APR-20261018-12", "candidates": results,
              "winner": None if winner is None else {"precision": winner["precision"], "batch_size": winner["batch_size"]},
              "warmup_steps": args.warmup, "measured_steps": args.steps, "workers": args.workers,
              "model": {"history": args.history, "channels": args.channels, "blocks": args.blocks},
              "deterministic": args.deterministic, "data_kind": args.data_kind,
              "data_hash": split_manifest.get("data_hash"), "split_hash": split_manifest["split_hash"],
              "environment": {**environment(), "device": str(device)}, "git_commit": _git("rev-parse", "HEAD"),
              "git_dirty": bool(_git("status", "--porcelain")), "created_at": utc_now(), "paid_gpu_cost": 0}
    _write_json(out_dir / "bench.json", report)
    return report


# --- 命令列 -----------------------------------------------------------------

def _positive_int(v: str) -> int:
    n = int(v)
    if n < 1:
        raise argparse.ArgumentTypeError("必須是正整數")
    return n


def _common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--config", help="configs/experiments/R2-00.yaml；其 run 區段是預設值，命令列可覆寫")
    p.add_argument("--input", default="training", help="官方 train_*.csv 目錄（建立切分時的同一份）")
    p.add_argument("--split-dir", default="data/splits/r2")
    p.add_argument("--data-kind", choices=("real", "synthetic"), default="real")
    p.add_argument("--train-partition", default="train")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--history", type=_positive_int, default=OFFICIAL["history"])
    p.add_argument("--channels", type=_positive_int, default=OFFICIAL["channels"])
    p.add_argument("--blocks", type=_positive_int, default=OFFICIAL["blocks"])
    p.add_argument("--lr", type=float, default=OFFICIAL["lr"])
    p.add_argument("--max-train-games", type=_positive_int, default=None)
    p.add_argument("--device", default="auto")
    p.add_argument("--workers", type=int, default=6, help="DataLoader worker 數（只影響速度，不影響結果與設定）")
    p.add_argument("--deterministic", action=argparse.BooleanOptionalAction, default=True,
                   help="確定性演算法（預設開啟）。屬於實驗設定，接續時不得更改")


TRAIN_ONLY = ("questions_dir", "epochs", "batch_size", "precision", "max_questions", "log_every")


def build_parsers() -> dict[str, argparse.ArgumentParser]:
    t = argparse.ArgumentParser(prog="r2_00_baseline train", description="訓練＋Pilot 評估＋本機提交 Dry-run")
    _common(t)
    t.add_argument("--questions-dir", default="data/splits/r2/questions_pilot")
    t.add_argument("--epochs", type=_positive_int, default=OFFICIAL["epochs"])
    t.add_argument("--batch-size", type=_positive_int, default=OFFICIAL["batch_size"])
    t.add_argument("--precision", choices=PRECISIONS, default=OFFICIAL["precision"])
    t.add_argument("--max-questions", type=_positive_int, default=None)
    t.add_argument("--log-every", type=_positive_int, default=200)
    t.add_argument("--resume", action="store_true")
    b = argparse.ArgumentParser(prog="r2_00_baseline bench",
                                description="真實資料上實測各（精度, batch）的峰值顯存與每秒樣本數，依固定規則選")
    _common(b)
    b.add_argument("--candidates", default="bf16:256,fp32:128")
    b.add_argument("--warmup", type=int, default=10)
    b.add_argument("--steps", type=_positive_int, default=60)
    b.add_argument("--vram-limit-gib", type=float, default=7.0)
    return {"train": t, "bench": b}


def load_config_defaults(cmd: str, parser: argparse.ArgumentParser, argv: list[str]) -> None:
    """``--config`` 的 ``run`` 區段設為預設值（命令列仍可覆寫）；不認得的鍵直接拒絕，打錯字不會被默默忽略。

    ``bench`` 不用的訓練專屬鍵（``TRAIN_ONLY``）略過，同一份設定兩個子指令都能讀。
    """
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--config")
    known, _ = pre.parse_known_args(argv)
    if not known.config:
        return
    try:
        cfg = yaml.safe_load(Path(known.config).read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError) as exc:
        raise R2BaselineError(f"無法讀取設定 {known.config}：{exc}") from exc
    run_cfg = cfg.get("run") if isinstance(cfg, dict) else None
    if not isinstance(run_cfg, dict):
        raise R2BaselineError(f"{known.config} 沒有 run 區段（mapping）")
    dests = {a.dest for a in parser._actions} - {"help", "config", "run_dir", "resume"}
    unknown = sorted(k for k in run_cfg if k not in dests and not (cmd == "bench" and k in TRAIN_ONLY))
    if unknown:
        raise R2BaselineError(f"{known.config} 的 run 區段有不認得的鍵：{unknown}")
    parser.set_defaults(**{k: v for k, v in run_cfg.items() if k in dests})


def validate(args: argparse.Namespace) -> None:
    """設定檔的值不經 argparse 的型別轉換，這裡統一檢查。"""
    def pos_int(name: str, optional: bool = False) -> None:
        v = getattr(args, name)
        if optional and v is None:
            return
        if not isinstance(v, int) or isinstance(v, bool) or v < 1:
            raise R2BaselineError(f"{name} 必須是正整數：{v!r}")
    if args.train_partition != TRAIN_PARTITION:
        # 在讀任何棋局之前就擋：bench 也不讀保留切分
        raise R2BaselineError(f"擬合只能用 {TRAIN_PARTITION!r} 切分：本次是 {args.train_partition!r}"
                              "（Pilot 供選擇、Validation 只做最後一次確認、Holdout 須批准開封）")
    for name in ("history", "channels", "blocks"):
        pos_int(name)
    pos_int("max_train_games", optional=True)
    if not isinstance(args.seed, int) or isinstance(args.seed, bool) or args.seed < 0:
        raise R2BaselineError(f"seed 必須是非負整數：{args.seed!r}")
    if not isinstance(args.workers, int) or isinstance(args.workers, bool) or args.workers < 0:
        raise R2BaselineError(f"workers 必須是非負整數：{args.workers!r}")
    if not isinstance(args.lr, (int, float)) or isinstance(args.lr, bool) or not args.lr > 0:
        raise R2BaselineError(f"lr 必須是正數：{args.lr!r}")
    if not isinstance(args.deterministic, bool):
        raise R2BaselineError(f"deterministic 必須是 true／false：{args.deterministic!r}")
    if hasattr(args, "epochs"):
        for name in ("epochs", "batch_size", "log_every"):
            pos_int(name)
        pos_int("max_questions", optional=True)
        if args.precision not in PRECISIONS:
            raise R2BaselineError(f"precision 只能是 {PRECISIONS}：{args.precision!r}")


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    parsers = build_parsers()
    if not argv or argv[0] not in parsers:
        print(json.dumps({"error": f"第一個參數須為子指令 {sorted(parsers)}"}, ensure_ascii=False), file=sys.stderr)
        return 2
    cmd, rest = argv[0], argv[1:]
    try:
        load_config_defaults(cmd, parsers[cmd], rest)
        args = parsers[cmd].parse_args(rest)
        validate(args)
        result = train(args) if cmd == "train" else bench(args)
    except (R2BaselineError, BaselineError, AuditInputError) as exc:
        print(json.dumps({"error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
