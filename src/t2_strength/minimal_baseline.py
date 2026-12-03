"""R2 最小工程範本（W1-D04-01）：在真實小樣本上跑通 Train → Val → Infer → Score → 格式 Dry-run。

**這不是 R2-00（官方 Baseline 復刻），也不是研究結論。** PROJECT_PLAN.md §2.1、§8.1：第一週的小樣本 Baseline 是
自動化環境的整合測試——驗證 ``make-sample → make-split → make-questions → Encoder → Trainer → Checkpoint →
Evaluator → score_local`` 能在真實資料上串起來，並留下 §7.2 的 Run 紀錄。R2 作者可直接改寫或丟棄。

與官方 R2 Baseline（``docs/official_code_map.md`` §2）的差異——全部屬修改，結果不可稱 ``official_reproduction``：

* **輸入**：最後 ``history`` 個盤面（官方 250）× 黑、白兩層，不足時前方補空盤（同官方）；另加一層「目標執色」
  （目標執黑為全 1；官方沒有這一層）。盤面方向用共用的 ``board[y][x]``（官方另有轉置，見 ``board.to_official_r2_plane``）。
* **模型**：共用 ``ResNetTrunk``，通道與區塊數由參數決定（官方 256 × 20）；Head 為 1×1 卷積後全域平均（官方為全連接）。
* **訓練**：每局一筆、標籤是玩家層級等級；只用 Train 切分的棋局，可設上限；Best 依本機題目的**正式 R2 分數**（官方依 accuracy）。
* **推論**：每題各局 softmax 平均後 argmax（同官方）。

**決定性模式預設開啟**（W1-D06-02）：cuDNN／Torch 改用確定性演算法，同設定、同種子在 GPU 上重跑，loss、分數、權重逐位元相同
（GPU 的非確定性演算法會讓同種子重跑的分數有明顯差異，無法分辨改動的效果）。真實小樣本實測未見變慢
（``exp/common/week1/runs/W1-D06-02/determinism_check.json``；模型或運算改變時須重測）。``--no-deterministic`` 可關閉，
設定記在 ``resolved_config.json``，接續時不得更改。

紀律：分數只寫進本次 Run 目錄，**不寫 ``exp/t2/registry.jsonl``**（W1 不產生研究成績）；Run 目錄不覆寫，
已存在時只能以 ``--resume`` 接續同一設定。預測端只讀官方格式的題目檔（``questions.csv``），答案另從 ``answer_key.jsonl`` 讀。

用法：
    python -m src.t2_strength.minimal_baseline --sample-dir S --split-dir SP --questions-dir Q --run-dir R \\
        --seed 1 [--epochs 2 --max-train-games 20000 --history 8 --channels 32 --blocks 2 --batch-size 128] [--resume]
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd   # 依 §7.2 寫 parquet（pyarrow 已在 requirements-lock）
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.common.board import replay
from src.common.checkpoint import FULL_VALIDATION, CheckpointManager
from src.common.encoder import ResNetTrunk
from src.common.evaluator import TaskEvaluator, check_checkpoint_compatible, metric_name
from src.common.event_store import utc_now
from src.common.parallel import parallel_map, resolve_workers
from src.common.schema import LEVELS, RANK_TO_ID
from src.common.sgf_parser import BOARD_SIZE, parse_sgf
from src.common.trainer import Trainer, seed_everything
from tools import score_local
from tools.dataset_audit import (ANSWER_KEY, QUESTION_MANIFEST, AuditInputError, file_sha256, load_partition,
                                 read_partition_games, resolve_inputs, workers_arg)

TEMPLATE_VERSION = "t2_minimal_baseline.v1"
CONFIG_KEYS = ("seed", "epochs", "max_train_games", "history", "channels", "blocks", "batch_size", "lr", "train_partition",
               "deterministic")


class BaselineError(RuntimeError):
    """輸入不一致或 Run 目錄狀態不允許。"""


# --- 特徵 -------------------------------------------------------------------

def game_planes(sgf_text: str, color: str, history: int) -> np.ndarray | None:
    """單局 → ``(2 * history + 1, 19, 19)`` uint8；無法解析回 None（錯誤隔離，不中斷整批）。

    第 ``2k``／``2k+1`` 層是倒數第 ``history - k`` 個盤面的黑子／白子（不足時前方補空盤）；最後一層是目標執色（執黑全 1）。
    """
    res = parse_sgf(sgf_text)
    if res.game is None:
        return None
    states = replay(res.game).states                # states[0] 為開局，之後每手（含 Pass）一個
    last = states[-history:]
    pad = history - len(last)
    planes = np.zeros((2 * history + 1, BOARD_SIZE, BOARD_SIZE), dtype=np.uint8)
    for i, g in enumerate(last):
        planes[2 * (pad + i)] = g == 1
        planes[2 * (pad + i) + 1] = g == -1
    if color.strip().upper() == "B":
        planes[-1] = 1
    return planes


def _planes_job(job: tuple[str, str, int]) -> np.ndarray | None:
    """``parallel_map`` 用：``(sgf, color, history)`` → ``game_planes``。"""
    return game_planes(*job)


# --- 模型 -------------------------------------------------------------------

class RankNet(nn.Module):
    """共用 ResNet 主幹＋1×1 卷積 Head，全域平均後輸出十級 logits（官方十級順序）。"""

    def __init__(self, history: int, channels: int, blocks: int):
        super().__init__()
        self.trunk = ResNetTrunk(2 * history + 1, channels, blocks)
        self.head = nn.Conv2d(channels, len(LEVELS), 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.trunk(x)).mean(dim=(2, 3))


# --- 資料 -------------------------------------------------------------------

def _key(seed: int, *parts: Any) -> str:
    return hashlib.sha256("|".join([TEMPLATE_VERSION, str(seed), *map(str, parts)]).encode()).hexdigest()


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


def build_train_set(records: list[dict[str, Any]], sgf: dict[tuple[str, int], str], *, history: int,
                    max_games: int | None, seed: int, workers: int | None = 1
                    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, int]]:
    """Train 切分的每局 → 特徵與玩家層級等級標籤。超過上限時依種子雜湊取子集（與輸入順序無關）。

    ``workers`` 只影響速度：特徵以 ``parallel_map`` 計算，結果與順序和單程序相同。
    """
    recs = sorted((r for r in records if r["rank"] in RANK_TO_ID and r["color"] in ("B", "W")),
                  key=lambda r: _key(seed, "train", r["source"], r["row"]))
    if max_games is not None:
        recs = recs[:max_games]
    xs, ys, failed = [], [], 0
    planes = parallel_map(_planes_job, [(sgf[(r["source"], r["row"])], r["color"], history) for r in recs], workers=workers)
    for r, p in zip(recs, planes):
        if p is None:
            failed += 1
            continue
        xs.append(p)
        ys.append(RANK_TO_ID[r["rank"]])
    if not xs:
        raise BaselineError("Train 切分沒有可用棋局")
    stats = {"games": len(xs), "parse_failed": failed,
             **{f"label_{lv}": sum(1 for y in ys if y == RANK_TO_ID[lv]) for lv in LEVELS}}
    return torch.from_numpy(np.stack(xs)), torch.tensor(ys, dtype=torch.long), stats


def question_planes(rows: list[dict[str, Any]], history: int, workers: int | None = 1) -> dict[str, torch.Tensor | None]:
    """每題各局的特徵。只讀官方欄位 ``sgf_k``／``color_k``；某題全部無法解析時為 None（該題預測失敗，不當 0 分）。"""
    jobs = [(r["question_id"], (r[f"sgf_{k}"], r[f"color_{k}"], history)) for r in rows for k in range(1, r["num_games"] + 1)]
    by_q: dict[str, list[np.ndarray]] = {r["question_id"]: [] for r in rows}
    for (qid, _), p in zip(jobs, parallel_map(_planes_job, [j for _, j in jobs], workers=workers)):
        if p is not None:
            by_q[qid].append(p)
    return {qid: torch.from_numpy(np.stack(ps)) if ps else None for qid, ps in by_q.items()}


def make_predict(planes: dict[str, torch.Tensor | None], device: torch.device, batch_size: int):
    def predict(model: nn.Module, questions: list[dict[str, Any]]) -> list[dict[str, Any]]:
        rows = []
        for q in questions:
            x = planes[q["question_id"]]
            if x is None:
                continue                                  # 缺列由計分器記為違規，不偽造答案
            probs = torch.cat([F.softmax(model(x[i:i + batch_size].to(device).float()), dim=1).cpu()
                               for i in range(0, len(x), batch_size)])
            rows.append({"question_id": q["question_id"], "pred_rank": LEVELS[int(probs.mean(0).argmax())]})
        return rows
    return predict


# --- Run 紀錄 ---------------------------------------------------------------

def _git(*args: str) -> str | None:
    try:
        return subprocess.run(["git", *args], capture_output=True, text=True, check=True).stdout.strip() or None
    except (OSError, subprocess.CalledProcessError):
        return None


def environment() -> dict[str, Any]:
    cuda = torch.cuda.is_available()
    return {"python": platform.python_version(), "platform": platform.platform(), "torch": torch.__version__,
            "cuda_available": cuda, "cuda_runtime": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0) if cuda else None}


def _write_json(path: Path, obj: Any) -> None:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")


def prepare_run_dir(run_dir: Path, config: dict[str, Any], resume: bool) -> None:
    """不覆寫：新 Run 需空目錄；``--resume`` 只能接續**同一設定**的既有 Run（只允許改 epochs）。

    接續時把新的 epochs 寫回 ``resolved_config.json``，並在設定與 ``run_manifest.json`` 各追加一筆接續紀錄，
    讓紀錄描述的始終是實際執行的 Run（§7.2）。
    """
    cfg_path = run_dir / "resolved_config.json"
    if resume:
        if not cfg_path.exists():
            raise BaselineError(f"--resume 但 {run_dir} 沒有既有 Run")
        old = json.loads(cfg_path.read_text(encoding="utf-8"))
        drift = {k: (old.get(k), config.get(k)) for k in (set(old) | set(config)) - {"epochs", "resume_history"}
                 if old.get(k) != config.get(k)}
        if drift:
            raise BaselineError(f"--resume 的設定與既有 Run 不同（只允許改 epochs）：{drift}")
        # 目標不得低於已完成的 Epoch：否則不會再訓練，紀錄卻改寫成較少的 Epoch，與模型實際歷史矛盾。先擋再改任何紀錄。
        ck_man = run_dir / "models" / run_dir.name / "checkpoint_manifest.json"
        done = 0
        if ck_man.exists():
            done = int(json.loads(ck_man.read_text(encoding="utf-8")).get("files", {}).get("last", {}).get("epoch", 0))
        if config["epochs"] < done:
            raise BaselineError(f"--epochs {config['epochs']} 小於已完成的 {done} 個 Epoch；接續只能維持或增加")
        entry = {"at": utc_now(), "epochs_before": old.get("epochs"), "epochs_after": config["epochs"],
                 "git_commit": _git("rev-parse", "HEAD")}
        _write_json(cfg_path, {**old, "epochs": config["epochs"],
                               "resume_history": old.get("resume_history", []) + [entry]})
        man_path = run_dir / "run_manifest.json"
        man = json.loads(man_path.read_text(encoding="utf-8"))
        man["resumes"] = man.get("resumes", []) + [entry]
        man["stop_rule"] = f"固定 {config['epochs']} 個 Epoch（經 --resume 調整，見 resumes）；Best 依 {config['question_partition']} 本機題目的正式 R2 分數"
        _write_json(man_path, man)
        return
    if run_dir.exists() and any(run_dir.iterdir()):
        raise BaselineError(f"{run_dir} 已有內容；新 Run 請換目錄，或以 --resume 接續")
    run_dir.mkdir(parents=True, exist_ok=True)


def run(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.perf_counter()
    run_dir = Path(args.run_dir)
    files = resolve_inputs([args.sample_dir])
    split_manifest, wanted, inputs = load_partition(Path(args.split_dir), task="r2", data_kind=args.data_kind,
                                                    partition=args.train_partition, files=files)
    records, sgf = read_partition_games(files, wanted, game_key=False)   # 範本不出題，不需手順雜湊（省下整個切分的解析）
    q_rows, truth, qm = load_questions(Path(args.questions_dir), split_manifest)
    if qm.get("partition") == args.train_partition:
        raise BaselineError("題目與訓練出自同一個切分：評估題必須來自另一個切分（例如 pilot／validation）")
    config = {k: getattr(args, k) for k in CONFIG_KEYS} | {
        "template_version": TEMPLATE_VERSION, "data_kind": args.data_kind, "split_hash": split_manifest["split_hash"],
        "questions_hash": qm["questions_hash"], "question_partition": qm["partition"]}
    prepare_run_dir(run_dir, config, args.resume)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else
                          ("cpu" if args.device == "auto" else args.device))
    seed_info = seed_everything(args.seed, deterministic=args.deterministic)
    if not args.resume:
        _write_json(run_dir / "resolved_config.json", config)
        _write_json(run_dir / "environment.json", {**environment(), "device": str(device), "seed": seed_info})
        _write_json(run_dir / "run_manifest.json", {
            "run_id": run_dir.name, "task": "R2", "experiment_id": None, "template_version": TEMPLATE_VERSION,
            "purpose": "W1 自動化環境整合測試（PROJECT_PLAN.md §8.1）；不是 R2-00、不是研究成績",
            "baseline_kind": "modified_baseline（與官方差異見模組說明）",
            "evidence_level": "L2" if args.data_kind == "real" else "L1",
            "registry": "not_written（W1 不寫 exp/t2/registry.jsonl）",
            "git_commit": _git("rev-parse", "HEAD"), "git_dirty": bool(_git("status", "--porcelain")),
            "common_commit": _git("log", "-1", "--format=%H", "--", "src/common"),
            "metric_name": metric_name("R2"), "metric_version": score_local.METRIC_VERSION,
            "data_hash": split_manifest.get("data_hash"), "split_hash": split_manifest["split_hash"],
            "questions_hash": qm["questions_hash"], "seed": args.seed, "created_at": utc_now(),
            "stop_rule": f"固定 {args.epochs} 個 Epoch；Best 依 {qm['partition']} 本機題目的正式 R2 分數"})

    workers = resolve_workers(args.workers)
    t_feat = time.perf_counter()
    x, y, train_stats = build_train_set(records, sgf, history=args.history, max_games=args.max_train_games, seed=args.seed,
                                        workers=workers)
    planes = question_planes(q_rows, args.history, workers)
    feature_seconds = time.perf_counter() - t_feat
    gen = torch.Generator().manual_seed(args.seed)
    loader = torch.utils.data.DataLoader(torch.utils.data.TensorDataset(x, y), batch_size=args.batch_size,
                                         shuffle=True, generator=gen)
    model = RankNet(args.history, args.channels, args.blocks).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr)
    ckpt = CheckpointManager(run_dir / "models" / run_dir.name, model_id=run_dir.name, metric_name=metric_name("R2"),
                             metric_version=score_local.METRIC_VERSION)
    check_checkpoint_compatible("R2", ckpt)
    predict = make_predict(planes, device, args.batch_size)
    evaluator = TaskEvaluator("R2", q_rows, truth, predict, kind=FULL_VALIDATION, split_name=qm["partition"])

    def loss_fn(m: nn.Module, batch: Any) -> torch.Tensor:
        xb, yb = batch
        return F.cross_entropy(m(xb.to(device).float()), yb.to(device))

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    t_train = time.perf_counter()
    fit = Trainer(model=model, optimizer=opt, loss_fn=loss_fn, run_dir=run_dir, checkpoint=ckpt,
                  evaluate=evaluator, generators=[gen]).fit(loader, epochs=args.epochs, resume=args.resume)
    train_seconds = time.perf_counter() - t_train

    # 推論：用 Best（沒有合法評估就沒有 Best，退回 Last 並明寫）
    files_in = (ckpt.manifest() or {}).get("files", {})
    used = "best" if "best" in files_in else "last"
    model.load_state_dict(ckpt.load(used)["model"])
    model.eval()
    with torch.no_grad():
        preds = predict(model, q_rows)
    sub = run_dir / "submission_r2_local.csv"
    with sub.open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["question_id", "pred_rank"])
        w.writeheader()
        w.writerows(preds)
    report = score_local.score_r2(preds, [{"question_id": q, "rank": a} for q, a in truth.items()])
    score, diag = evaluator.score(preds)
    pq = {r["question_id"]: r for r in report.per_question}
    pd.DataFrame(preds).to_parquet(run_dir / "val_predictions.parquet", index=False)
    pd.DataFrame([{**pq[q["question_id"]], "num_games": q["num_games"]} for q in q_rows if q["question_id"] in pq]
                 ).to_parquet(run_dir / "per_question_scores.parquet", index=False)
    dry = score_local.validate_submission("R2", sub, expect_rows=len(q_rows), require_both_pools=False)
    expected_issue = [i for i in dry["issues"] if "缺 pub_／priv_ 前綴" in i]
    dry_run = {**dry, "known_local_issue": expected_issue,
               "format_valid_except_local_ids": len(dry["issues"]) == len(expected_issue),
               "note": "本機題號刻意不帶 pub_／priv_（不對應官方池），所以前綴缺失是預期內；其餘檢查須全過。官方格式 L2 需 11/04 的官方 Sample"}
    _write_json(run_dir / "dry_run.json", dry_run)
    resource = {"device": str(device), "wall_seconds_total": round(time.perf_counter() - t0, 2),
                "train_seconds": round(train_seconds, 2), "feature_seconds": round(feature_seconds, 2), "workers": workers,
                "peak_gpu_memory_bytes": torch.cuda.max_memory_allocated() if device.type == "cuda" else None,
                "train_games": train_stats["games"], "epochs_run": fit.last_epoch - fit.start_epoch + 1,
                "paid_gpu_cost": 0}
    _write_json(run_dir / "resource_usage.json", resource)
    result = {"run_id": run_dir.name, "checkpoint_used": used, "best_score": ckpt.best_score(),
              "final_score": score, "by_num_games": diag.get("by_num_games"), "n_questions": len(q_rows),
              "n_predicted": len(preds), "violations": diag.get("violations"), "train_stats": train_stats,
              "fit": {"start_epoch": fit.start_epoch, "last_epoch": fit.last_epoch, "global_step": fit.global_step,
                      "resumed_from_sha256": fit.resumed_from_sha256},
              "dry_run_format_valid_except_local_ids": dry_run["format_valid_except_local_ids"],
              "metric_version": score_local.METRIC_VERSION, "registry": "not_written"}
    _write_json(run_dir / "comparison.json", result)
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="R2 最小工程範本（W1 整合測試，不是 R2-00）")
    ap.add_argument("--sample-dir", required=True, help="建立切分時的 train_*.csv 目錄（通常是 make-sample 的輸出）")
    ap.add_argument("--split-dir", required=True)
    ap.add_argument("--questions-dir", required=True, help="make-questions 的輸出（R2）")
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--data-kind", choices=("real", "synthetic"), required=True)
    ap.add_argument("--train-partition", default="train")
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--max-train-games", type=int, default=20000)
    ap.add_argument("--history", type=int, default=8)
    ap.add_argument("--channels", type=int, default=32)
    ap.add_argument("--blocks", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--workers", type=workers_arg, default=0, help="特徵計算的程序數（0＝自動；只影響速度，不影響結果與設定）")
    ap.add_argument("--deterministic", action=argparse.BooleanOptionalAction, default=True,
                    help="確定性演算法（預設開啟；--no-deterministic 關閉）。屬於實驗設定，接續時不得更改")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args(argv)
    for name in ("epochs", "max_train_games", "history", "channels", "blocks", "batch_size"):
        if getattr(args, name) < 1:
            print(json.dumps({"error": f"--{name.replace('_', '-')} 必須是正整數"}, ensure_ascii=False), file=sys.stderr)
            return 1
    try:
        result = run(args)
    except (BaselineError, AuditInputError) as exc:
        print(json.dumps({"error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
