"""R2-07/step-16：凍結管線——參數只在 Calibration 擬合，套用到任意題目檔（Pilot、Validation、之後的測試集）。
一次比較三條管線 P1（現行）、P2（全部組合）、P3（P2 去掉 HumanSL）。本模組讓同一套程式跑 Pilot（描述）、Validation（一次）與測試集。
* ``score``：一個 SE 模型（訓練 Run＋last.ckpt 的 SHA-256＋``tta``）對題目檔全部棋局算逐盤面分數。只讀 ``questions.csv`` 與出題
  Manifest（不讀答案），寫 ``scores/target_questions.npz``＋``target_questions_games.parquet``（格式同 r2_04_decode 的 pilot_questions）。
* ``apply``：依 ``final.pipelines`` 組合，每條管線：
  - SE：每個模型在它的判級 Run 的 Calibration 分數上擬合每級常態分布（同 r2_07 的 ``se_posteriors``），套到 ``score`` 的目標分數；
    各模型機率等權平均。
  - R2-00（``r2_00: true``）：各種子 last，溫度＋每級偏差在 Calibration 切分擬合，推論目標棋局；機率等權平均。
  - HumanSL（``hsl: true``）：只用 HumanSL 的邏輯斯回歸（R2-11 框架；練習題與 λ 交叉驗證同 R2-11/step-02），
    Calibration 題目的機率以玩家分組交叉擬合。
  - 對手的 HumanSL（``hsl_opponent: true``，R2-11/step-07）：同上，棋局相同、只抽對手的手，練習題與 λ 候選沿用 ``final.hsl``，
    抽取 Run 在 ``final.hsl_opponent.calibration``，目標題目的 Run 用 ``--target-hsl-opponent``。一題的 N 局是 N 位不同的對手，
    不共用目標玩家的風格偏差。
  - 讓子數（管線 ``hd: true``，R2-07/step-33）：對手 HumanSL 的 LR 另加每局目標視角的讓子特徵（有號讓子數、HD≥1、HD≥2、|HD| 的題目平均）。
    Calibration 棋局的 HD 從 ``final.hsl_opponent.hd.input``（官方訓練集 v1.1，核對 ``data_hash``）以 ``(source, game_id)`` 對回；
    目標題目的 HD 直接讀棋譜 Root 的 ``HD[n]``，**任何一局沒有 HD 就拒絕**（Pilot、Validation 題目出自 v1.0，沒有 HD）。
  - Train 擬合的來源（管線 ``j_lr``、``set_model``，R2-11/step-14）：``final.trainfit`` 指向 ``r2_11_trainfit fit`` 的 Run
    （核對 run_manifest.json 的 SHA-256）。逐局輸入是自己與對手 HumanSL（Calibration 用 ``final.hsl``／``final.hsl_opponent`` 的抽取 Run，
    目標題目用 ``--target-hsl``／``--target-hsl-opponent``；三者每局手數必須與 Train 抽取相同）、讓子數（同 step-33）與走子習慣（從棋譜算）。
    兩個模型都只用 Train 擬合，Calibration 題目不必交叉擬合。
  - 合併權重在 Calibration 題目擬合（各級等權 NLL）：兩方 ``fit_loglinear``、三方 ``fit_loglinear_multi``；期望分數判級。
    選用 ``by_n: true``：權重依題目局數 N 分開擬合，每個 N 用該 N 的 Calibration 題目＋一份全部題目。
    ``se: []`` 配 ``r2_00: true``、``hsl: false``（step-25）：只用 R2-00 集成，即 Validation 三條管線裡的 E01 對照。
    選用 ``aggregate``（step-27）：SE 題目分數的聚合，``board_mean``（預設，全部盤面平均）或 ``game_mean``（各局平均再平均）。
  輸出每條管線的十級機率與預測。**計分**：Pilot 題目一律計分（只描述）
  ``validation_once`` 的 ID、且從未開封過時計分一次：預測全部寫完後、讀答案之前，以互斥建立 ``exp/t2/validation_once.reserved``
  佔位並記 ``validation_opened``，計分後記 ``validation_evaluated``
  其他題目（測試集）不計分。
* ``prepare-test``（step-26）：官方測試題 CSV（Public、Private；``question_id``、``num_games``、``sgf_1``…``sgf_20``、``color_1``…``color_20``）
  → 題目目錄（``questions.csv``＋出題 Manifest，``partition: test``，沒有答案）。之後走同一條 ``score``／HumanSL 抽取／``apply``（不計分），
  ``pred_<管線>.parquet`` 交給 ``tools/ensemble_submit.py``。格式不符一律拒絕。
紀律：結果只寫進本次 Run 目錄；不寫 Registry。
用法：
    python -m src.t2_strength.r2_07_final prepare-test --config configs/experiments/R2-07-final.yaml \\
        --csv rank_prediction_test_public.csv --csv rank_prediction_test_private.csv --out-dir <題目目錄>
    python -m src.t2_strength.r2_07_final score --config configs/experiments/R2-07-final.yaml --model <名稱> \\
        --questions-dir <題目目錄> --run-dir exp/t2/runs/<id> [--device cuda]
    python -m src.t2_strength.r2_07_final apply --config configs/experiments/R2-07-final.yaml --questions-dir <題目目錄> \\
        --scores-root <score Run 的上層目錄> [--target-hsl <HumanSL 抽取 Run>] --run-dir exp/t2/runs/<id> [--validation-approval APR]
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from src.common.event_store import EventStore, utc_now
from src.common.schema import LEVELS, RANK_TO_ID
from src.common.trainer import seed_everything
from src.t2_strength import r2_00_baseline as B
from src.t2_strength import r2_04_decode as D
from src.t2_strength import r2_07_ensemble as E
from src.t2_strength import r2_08_calibration as C
from src.t2_strength import r2_11_humansl as H
from src.t2_strength import r2_11_trainfit as T
from src.t2_strength import r2_offline_decode as O
from src.t2_strength.minimal_baseline import BaselineError, environment, load_questions
from tools import score_local
from tools.dataset_audit import AuditInputError, data_hash, file_sha256, load_partition, read_partition_games, resolve_inputs

R2_07_FINAL_VERSION = "r2_07_final.v1"
N_LEVELS = len(LEVELS)
AGGREGATES = ("board_mean", "game_mean")
_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]{0,31}")
FINAL_KEYS = {"se_models", "r2_00_seeds", "hsl", "hsl_opponent", "trainfit", "pipelines", "control", "data", "gauss", "metric_version", "decision", "note"}
FINAL_OPTIONAL = {"note", "hsl_opponent", "trainfit"}
TRAINFIT_SOURCES = ("j_lr", "set_model")                         # 管線開關，順序即融合時附加的順序
SCORED_PARTITIONS = {"pilot": "describe", "validation": "once"}     # 其他切分（或測試集）不計分


class R2FinalError(RuntimeError):
    """設定、輸入或批准不允許執行。"""


# --- 設定 -------------------------------------------------------------------

def load_config(path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    try:
        cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError) as exc:
        raise R2FinalError(f"無法讀取設定 {path}：{exc}") from exc
    fin, run = cfg.get("final"), cfg.get("run")
    if not isinstance(fin, dict) or not isinstance(run, dict) or not set(fin) <= FINAL_KEYS or not (FINAL_KEYS - FINAL_OPTIONAL) <= set(fin):
        raise R2FinalError(f"設定需要 final（鍵 {sorted(FINAL_KEYS - FINAL_OPTIONAL)}，可選 {sorted(FINAL_OPTIONAL)}）與 run 兩個區段")
    models = fin["se_models"]
    if not isinstance(models, dict) or not models:
        raise R2FinalError("final.se_models 必須是非空 mapping（名稱 → {decode_run, model_run, model_sha256, tta}）")
    for name, m in models.items():
        if not _NAME.fullmatch(str(name)) or not isinstance(m, dict) or set(m) != {"decode_run", "model_run", "model_sha256", "tta"} \
                or not all(isinstance(m[k], str) for k in ("decode_run", "model_run")) or not O._SHA.fullmatch(str(m["model_sha256"])) \
                or type(m["tta"]) is not int or m["tta"] not in D.TTA_CHOICES:
            raise R2FinalError(f"final.se_models.{name} 必須有 decode_run、model_run、model_sha256、tta（{list(D.TTA_CHOICES)}）")
    if len({(m["model_sha256"], m["tta"]) for m in models.values()}) != len(models):
        raise R2FinalError("final.se_models 不可重複（模型 SHA-256 與 tta 相同）")
    r2 = fin["r2_00_seeds"]
    if not isinstance(r2, list) or not r2 or not all(isinstance(s, dict) and set(s) == {"run", "last"} and O._SHA.fullmatch(str(s["last"]))
                                                    for s in r2) or len({s["last"] for s in r2}) != len(r2):
        raise R2FinalError("final.r2_00_seeds 必須是不重複的 {run, last} 清單")
    hsl = fin["hsl"]
    if hsl is not None and not (isinstance(hsl, dict) and set(hsl) == {"calibration", "pseudo_questions", "lr"}
                                and isinstance(hsl["calibration"], dict) and set(hsl["calibration"]) == {"run", "games_sha256"}):
        raise R2FinalError("final.hsl 必須是 null 或 {calibration: {run, games_sha256}, pseudo_questions, lr}")
    opp = fin.get("hsl_opponent")
    if opp is not None and not (hsl is not None and isinstance(opp, dict) and set(opp) - {"hd"} == {"calibration"} and isinstance(opp["calibration"], dict)
                                and set(opp["calibration"]) == {"run", "games_sha256"}
                                and ("hd" not in opp or (isinstance(opp["hd"], dict) and set(opp["hd"]) == {"input", "data_hash"}
                                                         and all(isinstance(v, str) and v for v in opp["hd"].values())))):
        raise R2FinalError("final.hsl_opponent 必須是 {calibration: {run, games_sha256}}（可選 hd: {input, data_hash}），且 final.hsl 不可是 null")
    tf = fin.get("trainfit")
    if tf is not None and not (isinstance(tf, dict) and set(tf) == {"run", "manifest_sha256"} and isinstance(tf["run"], str) and tf["run"]
                               and O._SHA.fullmatch(str(tf["manifest_sha256"])) and opp is not None and "hd" in opp):
        raise R2FinalError("final.trainfit 必須是 {run, manifest_sha256}，且要有 final.hsl 與帶 hd 的 final.hsl_opponent（Calibration 的逐局輸入）")
    pipes = fin["pipelines"]
    if not isinstance(pipes, dict) or len(pipes) < 1:
        raise R2FinalError("final.pipelines 必須是非空 mapping")
    for name, p in pipes.items():
        if not _NAME.fullmatch(str(name)) or not isinstance(p, dict) or set(p) - {"by_n", "aggregate", "hsl_opponent", "hd", *TRAINFIT_SOURCES} != {"se", "r2_00", "hsl"} \
                or not isinstance(p["se"], list) or not set(p["se"]) <= set(models) or len(set(p["se"])) != len(p["se"]) \
                or not isinstance(p["r2_00"], bool) or not isinstance(p["hsl"], bool):
            raise R2FinalError(f"final.pipelines.{name} 必須有 se（se_models 名稱清單）、r2_00、hsl（true／false）")
        if p.get("aggregate", "board_mean") not in AGGREGATES:
            raise R2FinalError(f"final.pipelines.{name}.aggregate 只能是 {AGGREGATES}")
        if not p["se"] and (not p["r2_00"] or p["hsl"]):
            raise R2FinalError(f"final.pipelines.{name} 的 se 是空的：只能是只用 R2-00 的 E01 對照（r2_00: true、hsl: false）")
        if not isinstance(p.get("by_n", False), bool) or (p.get("by_n") and bool(p["se"]) + p["r2_00"] + p["hsl"] + bool(p.get("hsl_opponent"))
                                                          + sum(bool(p.get(k)) for k in TRAINFIT_SOURCES) < 2):
            raise R2FinalError(f"final.pipelines.{name}.by_n 必須是 true／false，且至少要有兩個來源才有權重可擬合")
        if p["hsl"] and hsl is None:
            raise R2FinalError(f"final.pipelines.{name} 用到 HumanSL，但 final.hsl 是 null")
        if not isinstance(p.get("hsl_opponent", False), bool) or (p.get("hsl_opponent") and (opp is None or not p["se"])):
            raise R2FinalError(f"final.pipelines.{name}.hsl_opponent 必須是 true／false，用到時要有 final.hsl_opponent 與 SE 模型")
        if not isinstance(p.get("hd", False), bool) or (p.get("hd") and (not p.get("hsl_opponent") or "hd" not in opp)):
            raise R2FinalError(f"final.pipelines.{name}.hd 必須是 true／false，用到時要有 hsl_opponent 與 final.hsl_opponent.hd")
        for k in TRAINFIT_SOURCES:
            if not isinstance(p.get(k, False), bool) or (p.get(k) and (tf is None or not p["se"])):
                raise R2FinalError(f"final.pipelines.{name}.{k} 必須是 true／false，用到時要有 final.trainfit 與 SE 模型")
    if not any(p["se"] for p in pipes.values()):
        raise R2FinalError("final.pipelines 至少要有一條用到 SE 模型")
    if fin["control"] not in pipes or list(pipes)[0] != fin["control"]:
        raise R2FinalError("final.control 必須是第一條管線")
    data = fin["data"]
    if data.get("fit_partition") != C.FIT_PARTITION or data.get("selection_partition") != B.SELECTION_PARTITION \
            or not all(isinstance(data.get(k), str) for k in ("split_dir", "questions_dir", "calibration_questions_dir")):
        raise R2FinalError("final.data 需要 fit_partition: calibration、selection_partition: pilot、split_dir、questions_dir、calibration_questions_dir")
    if fin["metric_version"] != score_local.METRIC_VERSION:
        raise R2FinalError(f"final.metric_version 必須是 {score_local.METRIC_VERSION!r}")
    dec = fin["decision"]
    if not isinstance(dec, dict) or not {"n_boot", "bootstrap_seed", "confidence", "holm_alpha", "non_inferiority_delta"} <= set(dec):
        raise R2FinalError("final.decision 需要 n_boot、bootstrap_seed、confidence、holm_alpha、non_inferiority_delta")
    for k, typ in (("input", str), ("data_kind", str), ("workers", int)):
        if not isinstance(run.get(k), typ) or isinstance(run.get(k), bool):
            raise R2FinalError(f"run.{k} 型別應為 {typ.__name__}")
    return fin, run


# --- prepare-test：官方測試題 → 題目目錄 --------------------------------------

MAX_GAMES = 20
TEST_COLUMNS = ["question_id", "num_games", *[f"sgf_{k}" for k in range(1, MAX_GAMES + 1)], *[f"color_{k}" for k in range(1, MAX_GAMES + 1)]]


def prepare_test(args: argparse.Namespace) -> dict[str, Any]:
    """只讀官方測試題、不產生答案。欄位、題號、局數、棋譜與執色有任何不符就停下，不猜也不補。"""
    fin, _ = load_config(Path(args.config))
    split_manifest = json.loads((Path(fin["data"]["split_dir"]) / "split_manifest.json").read_text(encoding="utf-8"))
    out = Path(args.out_dir)
    if out.exists() and any(out.iterdir()):
        raise R2FinalError(f"{out} 已有內容；結果不覆寫，請換目錄")
    csv.field_size_limit(1 << 30)
    rows: list[dict[str, str]] = []
    sources = []
    for src in args.csv:
        path = Path(src)
        try:
            with path.open(encoding="utf-8", newline="") as fh:
                reader = csv.DictReader(fh, strict=True)
                if reader.fieldnames != TEST_COLUMNS:
                    raise R2FinalError(f"{path} 的欄位不是官方格式：{(reader.fieldnames or [])[:5]}…")
                part = list(reader)
        except (OSError, csv.Error, UnicodeDecodeError) as exc:
            raise R2FinalError(f"無法讀取測試題 {path}：{exc}") from exc
        sources.append({"file": path.name, "sha256": file_sha256(path), "rows": len(part)})
        rows += part
    if not rows:
        raise R2FinalError("測試題是空的")
    ids = [r["question_id"].strip() for r in rows]
    if not all(ids) or len(set(ids)) != len(ids):
        raise R2FinalError("question_id 有空值或重複")
    by_n: dict[str, int] = {}
    for r in rows:
        n = r["num_games"].strip()
        if not n.isdigit() or not 1 <= int(n) <= MAX_GAMES:
            raise R2FinalError(f"{r['question_id']} 的 num_games 不合法：{n!r}")
        by_n[n] = by_n.get(n, 0) + 1
        for k in range(1, MAX_GAMES + 1):
            used = k <= int(n)
            if bool(r[f"sgf_{k}"].strip()) != used or bool(r[f"color_{k}"].strip()) != used \
                    or (used and r[f"color_{k}"].strip().upper() not in ("B", "W")):
                raise R2FinalError(f"{r['question_id']} 第 {k} 盤的棋譜或執色與 num_games＝{n} 不符")
    out.mkdir(parents=True, exist_ok=True)
    with (out / "questions.csv").open("w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=TEST_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    sha = file_sha256(out / "questions.csv")
    man = {"tool": "r2_07_final.prepare-test", "generated_at": utc_now(), "task": "R2", "partition": "test", "questions_hash": sha, "split_hash": split_manifest.get("split_hash"),
           "n_questions_built": len(rows), "by_num_games": dict(sorted(by_n.items(), key=lambda kv: int(kv[0]))), "num_games_is_official": set(by_n) <= {"5", "10", "15", "20"},
           "sources": sources, "files": {"questions.csv": sha}, "contains_ids": False, "note": "測試題沒有答案；題目檔含官方內容，不進 Git"}
    B._write_json(out / H.QUESTION_MANIFEST, man)
    return man


# --- score：一個 SE 模型的目標分數 --------------------------------------------

def _questions_meta(qdir: Path, split_manifest: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows, qm = H.question_rows(qdir)
    if qm.get("split_hash") != split_manifest.get("split_hash"):
        raise R2FinalError("題目與切分的 split_hash 不同")
    return rows, qm


def score(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.perf_counter()
    fin, run = load_config(Path(args.config))
    m = fin["se_models"].get(args.model)
    if m is None:
        raise R2FinalError(f"final.se_models 沒有 {args.model!r}")
    run_dir = Path(args.run_dir)
    if run_dir.exists() and any(run_dir.iterdir()):
        raise R2FinalError(f"{run_dir} 已有內容；結果不覆寫，請換目錄")
    split_manifest = json.loads((Path(fin["data"]["split_dir"]) / "split_manifest.json").read_text(encoding="utf-8"))
    rows, qm = _questions_meta(Path(args.questions_dir), split_manifest)
    device = B.resolve_device(args.device)
    model, info, _ = D.load_model({"run": m["model_run"], "checkpoint": "last", "sha256": m["model_sha256"]}, split_manifest, device)
    games = [(r["question_id"], r[f"sgf_{k}"], r[f"color_{k}"]) for r in rows for k in range(1, r["num_games"] + 1)]
    kw = {"device": device, "precision": info["precision"], "workers": args.workers if args.workers is not None else run["workers"],
          "games_per_batch": 16, "batch_boards": 2048, "tta": m["tta"], "features": tuple(info["input_features"])}
    bs = D.board_scores(model, B.GameTexts([g for _, g, _ in games]), [c for _, _, c in games], **kw)
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "scores").mkdir()
    bs.save(run_dir / "scores" / "target_questions.npz")
    counts: dict[str, int] = {}
    keys = []
    for q, _, _ in games:
        counts[q] = counts.get(q, 0) + 1
        keys.append({"question_id": q, "game_no": counts[q]})
    pd.DataFrame(keys).to_parquet(run_dir / "scores" / "target_questions_games.parquet", index=False)
    man = {"run_id": run_dir.name, "task": "R2", "experiment_id": "R2-07", "step": "step-16", "subcommand": "score",
           "r2_07_final_version": R2_07_FINAL_VERSION, "model_name": args.model, "model": info, "tta": m["tta"],
           "questions_dir": str(args.questions_dir), "questions_hash": qm.get("questions_hash"), "partition": qm.get("partition"),
           "split_hash": split_manifest.get("split_hash"), "games": len(games), "boards": int(len(bs.values)),
           "config_file": args.config, "config_sha256": file_sha256(Path(args.config)), "git_commit": B._git("rev-parse", "HEAD"),
           "git_dirty": bool(B._git("status", "--porcelain")), "created_at": utc_now(), "registry": "not_written",
           "answers_read": False}
    B._write_json(run_dir / "run_manifest.json", man)
    B._write_json(run_dir / "resource_usage.json", {"device": str(device), "wall_seconds_total": round(time.perf_counter() - t0, 2),
                                                    "paid_gpu_cost": 0})
    return man


# --- apply：擬合（只用 Calibration）並套用到目標題目 ---------------------------

def _calibration_inputs(m: dict[str, Any], data: dict[str, Any], split_manifest: dict[str, Any]
                        ) -> tuple[dict[str, Any], dict[str, Any]]:
    """判級 Run 的 Calibration 切分分數＋Calibration 題目（同 r2_offline_decode.load_inputs 的 cal／cal_q），
    但不讀 Pilot 的分數或答案。"""
    src = Path(m["decode_run"])
    try:
        man = json.loads((src / "run_manifest.json").read_text(encoding="utf-8"))
        cz = np.load(src / "scores" / "calibration_partition.npz")
        cg = pd.read_parquet(src / "scores" / "calibration_partition_games.parquet")
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        raise R2FinalError(f"讀不到判級 Run 的 Calibration 分數 {src}：{exc}") from exc
    if (man.get("model") or {}).get("sha256") != m["model_sha256"]:
        raise R2FinalError(f"判級 Run {src} 的模型 SHA-256 與設定不符")
    _, _, cqm = load_questions(Path(data["calibration_questions_dir"]), split_manifest)
    if cqm.get("partition") != C.FIT_PARTITION or (man.get("split_hash"), man.get("calibration_questions_hash")) != \
            (split_manifest.get("split_hash"), cqm.get("questions_hash")):
        raise R2FinalError(f"判級 Run {src} 的切分或 Calibration 題目與設定不同")
    if len(cg) != len(cz["offsets"]) - 1:
        raise R2FinalError("Calibration 分數的局數與局表不一致")
    pos = {(s, int(rw)): i for i, (s, rw) in enumerate(zip(cg["source"], cg["row"]))}
    cal = {"values": cz["values"], "move_no": cz["move_no"], "offsets": cz["offsets"],
           "levels": np.array([RANK_TO_ID[r] for r in cg["rank"]]), "colors": np.array([c.strip().lower() for c in cg["color"]])}
    games, lv, col = [], [], []
    for a in O._answer_key(Path(data["calibration_questions_dir"])):
        try:
            games.append([pos[(g["source"], int(g["row"]))] for g in a["games"]])
        except KeyError as exc:
            raise R2FinalError(f"校準題目 {a['question_id']} 的棋局不在判級 Run 的 Calibration 分數裡") from exc
        lv.append(RANK_TO_ID[a["answer"]])
        col.append(str(a.get("color", "")).strip().lower())
    return cal, {"games": games, "levels": np.array(lv), "colors": np.array(col)}


def _target_scores(run_dir: Path, m: dict[str, Any], rows: list[dict[str, Any]], qm: dict[str, Any]) -> dict[str, Any]:
    """score 的輸出 → 與 r2_offline_decode 的 pilot 相同格式的 dict；核對模型、tta、題目。"""
    try:
        man = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
        z = np.load(run_dir / "scores" / "target_questions.npz")
        g = pd.read_parquet(run_dir / "scores" / "target_questions_games.parquet")
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        raise R2FinalError(f"讀不到目標分數 {run_dir}：{exc}") from exc
    if (man.get("model") or {}).get("sha256") != m["model_sha256"] or man.get("tta") != m["tta"] \
            or man.get("questions_hash") != qm.get("questions_hash"):
        raise R2FinalError(f"目標分數 {run_dir} 的模型、tta 或題目與設定不同")
    qid = g["question_id"].to_numpy()
    start, games = 0, []
    for r in rows:
        n = r["num_games"]
        if list(qid[start:start + n]) != [r["question_id"]] * n:
            raise R2FinalError(f"目標分數的局順序與題目檔不符（{r['question_id']}）")
        games.append(list(range(start, start + n)))
        start += n
    if start != len(z["offsets"]) - 1:
        raise R2FinalError("目標分數的局數與題目檔不符")
    return {"values": z["values"], "move_no": z["move_no"], "offsets": z["offsets"], "games": games,
            "qids": [r["question_id"] for r in rows], "n": np.array([r["num_games"] for r in rows]),
            "colors": [r["color_1"].strip().lower() for r in rows]}


def _r2_00(fin: dict[str, Any], run: dict[str, Any], split_manifest: dict[str, Any], games_tab: pd.DataFrame, cal: dict[str, Any],
           cal_q: dict[str, Any], rows: list[dict[str, Any]], tgt_games: list[list[int]], device: Any) -> dict[str, Any]:
    """R2-00 各種子：Calibration 切分擬合溫度與偏差，Calibration 題目與目標題目的十級對數後驗（等權平均）。"""
    cfgs = [json.loads((Path(s["run"]) / "resolved_config.json").read_text(encoding="utf-8")) for s in fin["r2_00_seeds"]]
    for s, c in zip(fin["r2_00_seeds"], cfgs):
        if c.get("split_hash") != split_manifest.get("split_hash"):
            raise R2FinalError(f"R2-00 {s['run']} 訓練用的切分與本次不同")
        if (c["history"], c["batch_size"], c["precision"]) != (cfgs[0]["history"], cfgs[0]["batch_size"], cfgs[0]["precision"]):
            raise R2FinalError("R2-00 各種子的 history／batch_size／precision 必須相同")
    seed_everything(int(cfgs[0]["seed"]), deterministic=bool(cfgs[0]["deterministic"]))
    hist = int(cfgs[0]["history"])
    files = resolve_inputs([run["input"]])
    _, wanted, _ = load_partition(Path(fin["data"]["split_dir"]), task="r2", data_kind=run["data_kind"], partition=C.FIT_PARTITION, files=files)
    records, sgf = read_partition_games(files, wanted, game_key=False)
    records = [r for r in records if r["rank"] in RANK_TO_ID]
    if [(r["source"], r["row"]) for r in records] != list(zip(games_tab["source"], games_tab["row"].astype(int))):
        raise R2FinalError("Calibration 切分的棋局順序與 SE 分數檔不同")
    cal_ds = B.PlanesDataset(B.GameTexts([sgf[(r["source"], r["row"])] for r in records]), np.arange(len(records)), hist)
    del sgf
    t_texts = [r[f"sgf_{k}"] for r in rows for k in range(1, r["num_games"] + 1)]
    tgt_ds = B.PlanesDataset(B.GameTexts(t_texts), np.arange(len(t_texts)), hist)
    kw = {"device": device, "batch_size": int(cfgs[0]["batch_size"]), "workers": run["workers"], "precision": cfgs[0]["precision"]}
    l_cal, l_tgt, seeds = [], [], []
    for s, c in zip(fin["r2_00_seeds"], cfgs):
        r2_dir = Path(s["run"])
        path = r2_dir / "models" / r2_dir.name / "last.ckpt"
        if not path.is_file() or file_sha256(path) != s["last"]:
            raise R2FinalError(f"R2-00 {s['run']} 的 last.ckpt 不存在或 SHA-256 與設定不符")
        models, info = C._models({"checkpoints": {"last": str(path)}}, r2_dir, c, device)
        cl, tl = C.collect_logits(models, cal_ds, **kw)["last"], C.collect_logits(models, tgt_ds, **kw)["last"]
        del models
        ok = ~np.isnan(cl[:, 0])
        tb = C.fit_temp_bias(cl[ok], cal["levels"][ok], class_balanced=fin["data"]["class_balanced_fit"])
        l_cal.append(E.r2_00_question_logprobs(cl, cal_q["games"], tb))
        l_tgt.append(E.r2_00_question_logprobs(tl, tgt_games, tb))
        seeds.append({"run": s["run"], "seed": c.get("seed"), "checkpoint": info["last"], "temp_bias": tb})
    return {"l_cal": E._mean_log(l_cal), "l_tgt": E._mean_log(l_tgt), "seeds": seeds}


_HD = re.compile(r"^\s*\(\s*;[^;]*?HD\[(\d+)\]")


def _hd_of(sgf: str) -> int:
    """棋譜 Root 的讓子數；沒有 HD 就拒絕（不默默當 0，否則 v1.0 題目會被當成全部不讓子）。"""
    m = _HD.match(sgf)
    if not m:
        raise R2FinalError("管線用到讓子數（hd: true），但棋譜 Root 沒有 HD[n]；題目須出自官方 v1.1 格式")
    return int(m.group(1))


def hd_features(hd: np.ndarray, white: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """step-33：每局目標視角的讓子特徵，給 ``question_matrix`` 的 ``extra``（逐局值、權重 1 → 題目平均）。
    有號讓子數：目標執白為 +HD（讓子方較強）、執黑為 −HD；HD≥1、HD≥2 的比例；|HD|。"""
    hd = np.asarray(hd, dtype=np.float64)
    ones = np.ones(len(hd))
    signed = np.where(hd > 0, np.where(np.asarray(white, dtype=bool), hd, -hd), 0.0)
    return [(signed, ones), ((hd >= 1).astype(float), ones), ((hd >= 2).astype(float), ones), (hd, ones)]


def _calibration_hd(spec: dict[str, Any], games_tab: pd.DataFrame) -> np.ndarray:
    """Calibration 棋局的 HD：從官方 v1.1 檔以 ``(source, game_id)`` 對回；檔案的 ``data_hash`` 必須等於設定。"""
    files = resolve_inputs([spec["input"]])
    inputs = [{"file": f.name, "sha256": file_sha256(f), "bytes": f.stat().st_size} for f in files]
    if data_hash(inputs) != spec["data_hash"]:
        raise R2FinalError(f"讓子數來源 {spec['input']} 的 data_hash 與設定不符")
    want = set(zip(games_tab["source"], games_tab["game_id"]))
    found: dict[tuple[str, str], int] = {}
    for f in files:
        with f.open(encoding="utf-8", newline="") as fh:
            for r in csv.DictReader(fh):
                if (f.name, r["game_id"]) in want:
                    found[f.name, r["game_id"]] = _hd_of(r["sgf_content"])
    if len(found) != len(want):
        raise R2FinalError(f"讓子數來源缺 {len(want) - len(found)} 局 Calibration 棋局")
    return np.array([found[k] for k in zip(games_tab["source"], games_tab["game_id"])])


def _hsl_tables(fin: dict[str, Any], hsl_tgt_run: Path | None, qm: dict[str, Any], split_manifest: dict[str, Any], games_tab: pd.DataFrame,
                rows: list[dict[str, Any]], side: str = "own") -> tuple[tuple[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray], dict[str, Any]]:
    """Calibration 與目標題目的 HumanSL 逐局表（log 機率, 手數；失敗的局手數為 0），依 SE 局表與題目順序對齊。
    ``side`` 是 ``own`` 或 ``opponent``（R2-11/step-07）：抽取 Run 記錄的 ``target_side`` 必須相同；兩邊每局手數必須相同。
    回傳 (Calibration, 目標, {profiles, positions_per_game})。"""
    hs = fin["hsl"] if side == "own" else {**fin["hsl"], **fin["hsl_opponent"]}
    hc, hc_man = H._hsl(hs["calibration"], "calibration", split_manifest, qm)
    if hsl_tgt_run is None:
        raise R2FinalError(f"管線用到 HumanSL（{side}），需要 --target-hsl 或 --target-hsl-opponent（目標題目的抽取 Run）")
    tman = json.loads((hsl_tgt_run / "run_manifest.json").read_text(encoding="utf-8"))
    if tman.get("questions_hash") != qm.get("questions_hash") or tman.get("profiles") != hc_man["profiles"]:
        raise R2FinalError("目標題目的 HumanSL 抽取 Run 與題目或 Calibration 抽取的 profiles 不同")
    try:                                                    # step-31：手數不同時平均 log 機率的尺度不同，擬合與套用對不起來
        src = [json.loads((Path(d) / "resolved_config.json").read_text(encoding="utf-8")) for d in (hs["calibration"]["run"], hsl_tgt_run)]
    except (OSError, json.JSONDecodeError) as exc:
        raise R2FinalError(f"讀不到 HumanSL 抽取 Run 的設定：{exc}") from exc
    counts = [c.get("positions_per_game") for c in src]
    if counts[0] != counts[1]:
        raise R2FinalError(f"HumanSL 每局手數不同：Calibration {counts[0]}、目標題目 {counts[1]}")
    if any(c.get("target_side", "own") != side for c in src):                # 選錯 Run 不會報錯，但預測會是另一方的訊號
        raise R2FinalError(f"HumanSL 抽取 Run 的 target_side 不是 {side}")
    ht = pd.read_parquet(hsl_tgt_run / "games.parquet")
    cols = [f"lp_{p}" for p in hc_man["profiles"]]

    def align(tab: pd.DataFrame, keys: list[tuple], key_cols: list[str]) -> tuple[np.ndarray, np.ndarray]:
        idx = {tuple(r): i for i, r in enumerate(tab[key_cols].itertuples(index=False, name=None))}
        pos = np.array([idx.get(k, -1) for k in keys])
        if (pos < 0).any():
            raise R2FinalError(f"HumanSL 缺 {int((pos < 0).sum())} 局（局鍵 {key_cols}）")
        lp = tab[cols].to_numpy(dtype=np.float64)[pos]
        n = tab["n"].to_numpy(dtype=np.float64)[pos]
        return np.nan_to_num(lp), np.where(np.isnan(lp).any(1), 0.0, n)
    h_cal = align(hc, list(zip(games_tab["source"], games_tab["row"].astype(int))), ["source", "row"])
    h_tgt = align(ht, [(r["question_id"], k) for r in rows for k in range(1, r["num_games"] + 1)], ["question_id", "game"])
    return h_cal, h_tgt, {"profiles": hc_man["profiles"], "positions_per_game": counts[0]}


def _hsl(fin: dict[str, Any], hsl_tgt_run: Path | None, qm: dict[str, Any], split_manifest: dict[str, Any], games_tab: pd.DataFrame,
         cal: dict[str, Any], cal_q: dict[str, Any], se_cal_ok: np.ndarray, rows: list[dict[str, Any]], side: str = "own",
         hd: tuple[np.ndarray, np.ndarray] | None = None) -> dict[str, Any]:
    """只用 HumanSL 的邏輯斯回歸：Calibration 題目機率以玩家分組交叉擬合、目標題目用全部練習題擬合的模型。
    ``side``：見 ``_hsl_tables``。``hd``（step-33）：（Calibration 每局 HD, 目標每局 HD），給了就把讓子特徵加進 LR。"""
    hs = fin["hsl"] if side == "own" else {**fin["hsl"], **fin["hsl_opponent"]}
    h_cal, h_tgt, _ = _hsl_tables(fin, hsl_tgt_run, qm, split_manifest, games_tab, rows, side)
    pq, lam = hs["pseudo_questions"], hs["lr"]
    pqs = H.pseudo_questions(games_tab["player_id"].to_numpy(), games_tab["color"].to_numpy(), cal["levels"], se_cal_ok & (h_cal[1] > 0),
                             pq["num_games"], pq["per_n"], pq["seed"])
    y = np.array([int(cal["levels"][gs[0]]) for _, _, gs in pqs])
    groups = np.array([p for p, _, _ in pqs])
    x_cal = hd_features(hd[0], games_tab["color"].str.strip().str.lower().eq("w").to_numpy()) if hd is not None else ()
    X_tr = H.question_matrix([gs for _, _, gs in pqs], [n for _, n, _ in pqs], pq["num_games"], se=None, hsl=h_cal, extra=x_cal)
    best, cv = H.choose_lambda(X_tr, y, groups, lam["lambdas"], lam["folds"])
    cq_n = [len(gs) for gs in cal_q["games"]]
    X_cq = H.question_matrix(cal_q["games"], cq_n, pq["num_games"], se=None, hsl=h_cal, extra=x_cal)
    cq_fold = H.player_folds([games_tab["player_id"].iloc[gs[0]] for gs in cal_q["games"]], lam["folds"])
    tr_fold = H.player_folds(groups, lam["folds"])
    p_cal = np.full((len(cq_n), N_LEVELS), np.nan)
    for f in range(lam["folds"]):
        if (cq_fold == f).any():
            p_cal[cq_fold == f] = H.lr_probs(H.fit_lr(X_tr[tr_fold != f], y[tr_fold != f], best), X_cq[cq_fold == f])
    t_starts = np.cumsum([0] + [r["num_games"] for r in rows])
    t_games = [list(range(t_starts[i], t_starts[i + 1])) for i in range(len(rows))]
    x_tgt = hd_features(hd[1], np.array([r[f"color_{k}"].strip().lower() == "w" for r in rows for k in range(1, r["num_games"] + 1)])) \
        if hd is not None else ()
    p_tgt = H.lr_probs(H.fit_lr(X_tr, y, best), H.question_matrix(t_games, [r["num_games"] for r in rows], pq["num_games"],
                                                                  se=None, hsl=h_tgt, extra=x_tgt))
    with np.errstate(divide="ignore"):
        return {"l_cal": np.log(np.clip(p_cal, 1e-300, None)), "l_tgt": np.log(np.clip(p_tgt, 1e-300, None)),
                "lambda": best, "cv": cv, "pseudo_questions": len(pqs)}


def _trainfit_sources(fin: dict[str, Any], run: dict[str, Any], target_own: str | None, target_opp: str | None, qm: dict[str, Any],
                      split_manifest: dict[str, Any], games_tab: pd.DataFrame, cal_q: dict[str, Any], rows: list[dict[str, Any]],
                      tgt_games: list[list[int]], hd: tuple[np.ndarray, np.ndarray]) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, Any]]:
    """R2-11/step-14：Train 擬合的 J-LR 與集合模型 S，對 Calibration 題目與目標題目的十級對數機率。
    HumanSL 的 profiles 與每局手數必須和 Train 抽取相同（平均 log 機率的尺度才一致）。"""
    a = T.load_artifacts(Path(fin["trainfit"]["run"]), fin["trainfit"]["manifest_sha256"])
    man = a["manifest"]
    if man.get("split_hash") != split_manifest.get("split_hash"):
        raise R2FinalError("trainfit Run 用的切分與本次不同")
    own_cal, own_tgt, info_o = _hsl_tables(fin, Path(target_own) if target_own else None, qm, split_manifest, games_tab, rows, "own")
    opp_cal, opp_tgt, info_p = _hsl_tables(fin, Path(target_opp) if target_opp else None, qm, split_manifest, games_tab, rows, "opponent")
    for side, info in (("own", info_o), ("opponent", info_p)):
        if info["profiles"] != man["profiles"] or info["positions_per_game"] != man["positions_per_game"]:
            raise R2FinalError(f"HumanSL（{side}）的 profiles 或每局手數與 trainfit 的 Train 抽取不同")
    files = resolve_inputs([run["input"]])
    _, wanted, _ = load_partition(Path(fin["data"]["split_dir"]), task="r2", data_kind=run["data_kind"], partition=C.FIT_PARTITION, files=files)
    keys = list(zip(games_tab["source"], games_tab["row"].astype(int)))
    if not all(k in wanted for k in keys):
        raise R2FinalError("SE 局表有棋局不在 Calibration 切分")
    _, sgf = read_partition_games(files, {k: wanted[k] for k in keys}, game_key=False)
    mh_cal = T.movehabit_matrix([sgf[k] for k in keys], list(games_tab["color"]), run["workers"])
    del sgf
    t_col = [r[f"color_{k}"] for r in rows for k in range(1, r["num_games"] + 1)]
    mh_tgt = T.movehabit_matrix([r[f"sgf_{k}"] for r in rows for k in range(1, r["num_games"] + 1)], t_col, run["workers"])
    l_cal = T.question_logprobs(a, *own_cal, *opp_cal, hd[0], games_tab["color"].str.strip().str.lower().eq("w").to_numpy(), mh_cal, cal_q["games"])
    l_tgt = T.question_logprobs(a, *own_tgt, *opp_tgt, hd[1], np.array([c.strip().lower() == "w" for c in t_col]), mh_tgt, tgt_games)
    info = {"run": fin["trainfit"]["run"], "manifest_sha256": fin["trainfit"]["manifest_sha256"], "jlr_lambda": man["jlr"]["lambda"],
            "set_model_best_step": man["set_model"]["best_step"], "train_games": man["games"], "train_players": man["players"]}
    return {k: {"l_cal": l_cal[k], "l_tgt": l_tgt[k]} for k in TRAINFIT_SOURCES}, info


def _reservation(store: EventStore) -> Path:
    return Path(store.stream_path("activity")).parent / "validation_once.reserved"


def _validation_gate(approval: str | None, store: EventStore) -> str:
    """Validation 只能計分一次：批准須是 human_approval_granted 且 approves 含 validation_once；
    之前不得有佔位檔、``validation_opened`` 或 ``validation_evaluated``（先檢查，免得跑完才發現不能計分）。"""
    if not approval:
        raise R2FinalError("Validation 題目需要 --validation-approval（使用者批准 validation_once 的 ID）才計分")
    ev = store.read("activity")
    if not any(e.get("action") == "human_approval_granted" and e.get("approval_id") == approval
               and "validation_once" in (e.get("approves") or []) for e in ev):
        raise R2FinalError(f"{approval} 不是批准 validation_once 的 human_approval_granted")
    done = [e for e in ev if e.get("action") in ("validation_opened", "validation_evaluated")]
    if done or _reservation(store).exists():
        raise R2FinalError(f"Validation 已經開封過（{done[0].get('event_id') if done else _reservation(store)}），不得再評估")
    return approval


def _reserve_validation(store: EventStore, approval: str, run_dir: Path) -> None:
    """讀答案之前的互斥佔位：O_CREAT|O_EXCL 建檔，只有一個程序會成功；之後失敗也保留（不得重開）。"""
    path = _reservation(store)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o644)
    except FileExistsError as exc:
        raise R2FinalError(f"Validation 已被其他程序開封（{path}），不得再評估") from exc
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        json.dump({"approval_id": approval, "run_dir": str(run_dir), "at": utc_now()}, fh, ensure_ascii=False)
    store.log_activity("validation_opened", approval_id=approval, evidence_level="L1", evidence_ref=str(path),
                       summary=f"Validation 一次性開封（{run_dir.name}）：預測已寫完，接著讀答案計分")


def _fit_by_n(parts_cal: list[np.ndarray], parts_tgt: list[np.ndarray], levels: np.ndarray, n_cal: np.ndarray, n_tgt: np.ndarray
              ) -> tuple[dict[str, Any], np.ndarray]:
    """step-22：融合權重依題目局數 N 分開擬合。每個 N 用「該 N 的 Calibration 題目＋一份全部題目」（該 N 的題目算兩次，
    等於往共用權重收縮，沒有其他可調參數）；目標題目依自己的 N 套用。"""
    out = np.full((len(n_tgt), N_LEVELS), np.nan)
    coefs: dict[str, Any] = {}
    for k in sorted({int(v) for v in n_tgt}):
        own = np.flatnonzero(n_cal == k)
        if not len(own):
            raise R2FinalError(f"目標題目有 {k} 局的題，但 Calibration 題目沒有")
        idx = np.concatenate([np.arange(len(n_cal)), own])
        coefs[str(k)] = E.fit_loglinear_multi([p[idx] for p in parts_cal], levels[idx])
        mask = n_tgt == k
        out[mask] = E.combine_multi([p[mask] for p in parts_tgt], coefs[str(k)])
    return {"by_n": coefs}, out


def apply(args: argparse.Namespace, store: EventStore | None = None) -> dict[str, Any]:
    t0 = time.perf_counter()
    cfg_path = Path(args.config)
    fin, run = load_config(cfg_path)
    run_dir = Path(args.run_dir)
    if run_dir.exists() and any(run_dir.iterdir()):
        raise R2FinalError(f"{run_dir} 已有內容；結果不覆寫，請換目錄")
    data = fin["data"]
    split_manifest = json.loads((Path(data["split_dir"]) / "split_manifest.json").read_text(encoding="utf-8"))
    rows, qm = _questions_meta(Path(args.questions_dir), split_manifest)
    mode = SCORED_PARTITIONS.get(qm.get("partition"))
    store = store or EventStore("R2")
    approval = _validation_gate(args.validation_approval, store) if mode == "once" else None
    used = sorted({m for p in fin["pipelines"].values() for m in p["se"]})
    hows = {m: sorted({p.get("aggregate", "board_mean") for p in fin["pipelines"].values() if m in p["se"]}) for m in used}
    # SE：Calibration 分數（判級 Run）→ 每級常態分布；目標分數（score Run）
    se: dict[str, dict[str, Any]] = {}
    ref = None
    for name in used:
        m = fin["se_models"][name]
        if E._decode_tta(Path(m["decode_run"])) != m["tta"]:
            raise R2FinalError(f"se_models.{name} 的判級 Run tta 與設定不同")
        cal, cal_q = _calibration_inputs(m, data, split_manifest)
        if ref is not None and (cal_q["games"] != ref[1]["games"] or not np.array_equal(cal["levels"], ref[0]["levels"])):
            raise R2FinalError(f"se_models.{name} 的 Calibration 棋局與第一個模型不同")
        ref = ref or (cal, cal_q)
        tgt = _target_scores(Path(args.scores_root) / name, m, rows, qm)
        cal_ok = O.game_stats(cal["values"], cal["offsets"], np.ones(len(cal["values"]), dtype=bool))[1] > 0
        for how in hows[name]:
            post = E.se_posteriors(cal, cal_q, tgt, {"data": data, "gauss": fin["gauss"]}, how)
            se[name, how] = {"l_cal": post["l_cal"], "l_tgt": post["l_pil"], "gauss": post["gauss"], "cal_ok": cal_ok}
    cal, cal_q = ref
    tgt_games = _target_scores(Path(args.scores_root) / used[0], fin["se_models"][used[0]], rows, qm)["games"]
    games_tab = pd.read_parquet(Path(fin["se_models"][used[0]]["decode_run"]) / "scores" / "calibration_partition_games.parquet")
    device = B.resolve_device(args.device)
    r2 = _r2_00(fin, run, split_manifest, games_tab, cal, cal_q, rows, tgt_games, device) \
        if any(p["r2_00"] for p in fin["pipelines"].values()) else None
    hsl = _hsl(fin, Path(args.target_hsl) if args.target_hsl else None, qm, split_manifest, games_tab, cal, cal_q,
               se[used[0], hows[used[0]][0]]["cal_ok"], rows) if any(p["hsl"] for p in fin["pipelines"].values()) else None
    target_opp = getattr(args, "target_hsl_opponent", None)
    hsl_opp = _hsl(fin, Path(target_opp) if target_opp else None, qm, split_manifest, games_tab, cal, cal_q,
                   se[used[0], hows[used[0]][0]]["cal_ok"], rows, side="opponent") \
        if any(p.get("hsl_opponent") and not p.get("hd") for p in fin["pipelines"].values()) else None
    hsl_opp_hd, hd_pair = None, None
    uses_tf = any(p.get(k) for p in fin["pipelines"].values() for k in TRAINFIT_SOURCES)
    if uses_tf or any(p.get("hd") for p in fin["pipelines"].values()):     # step-33：先核對目標題目都有 HD，再讀 v1.1
        hd_tgt = np.array([_hd_of(r[f"sgf_{k}"]) for r in rows for k in range(1, r["num_games"] + 1)])
        hd_pair = (_calibration_hd(fin["hsl_opponent"]["hd"], games_tab), hd_tgt)
    if any(p.get("hd") for p in fin["pipelines"].values()):
        hsl_opp_hd = _hsl(fin, Path(target_opp) if target_opp else None, qm, split_manifest, games_tab, cal, cal_q,
                          se[used[0], hows[used[0]][0]]["cal_ok"], rows, side="opponent", hd=hd_pair)
    tf_src, tf_info = _trainfit_sources(fin, run, args.target_hsl, target_opp, qm, split_manifest, games_tab, cal_q, rows, tgt_games, hd_pair) \
        if uses_tf else (None, None)
    probs, coefs = {}, {}
    for name, p in fin["pipelines"].items():
        if not p["se"]:                                     # step-25：只用 R2-00（E01 對照）
            coefs[name], probs[name] = {"r2_00_only": True}, np.exp(r2["l_tgt"])
            continue
        how = p.get("aggregate", "board_mean")
        s_cal, s_tgt = E._mean_log([se[m, how]["l_cal"] for m in p["se"]]), E._mean_log([se[m, how]["l_tgt"] for m in p["se"]])
        parts_cal, parts_tgt = [s_cal], [s_tgt]
        if p["r2_00"]:
            parts_cal.insert(0, r2["l_cal"])
            parts_tgt.insert(0, r2["l_tgt"])
        if p["hsl"]:
            parts_cal.append(hsl["l_cal"])
            parts_tgt.append(hsl["l_tgt"])
        if p.get("hsl_opponent"):
            src = hsl_opp_hd if p.get("hd") else hsl_opp
            parts_cal.append(src["l_cal"])
            parts_tgt.append(src["l_tgt"])
        for k in TRAINFIT_SOURCES:                          # R2-11/step-14：Train 擬合的來源附加在最後
            if p.get(k):
                parts_cal.append(tf_src[k]["l_cal"])
                parts_tgt.append(tf_src[k]["l_tgt"])
        if p.get("by_n"):
            coefs[name], probs[name] = _fit_by_n(parts_cal, parts_tgt, np.asarray(cal_q["levels"]), np.array([len(g) for g in cal_q["games"]]),
                                                 np.array([r["num_games"] for r in rows]))
        elif len(parts_cal) == 1:
            coefs[name], probs[name] = {"se_only": True}, np.exp(s_tgt)
        elif len(parts_cal) == 2:
            coefs[name] = E.fit_loglinear(parts_cal[0], parts_cal[1], cal_q["levels"])
            probs[name] = E.combine(parts_tgt[0], parts_tgt[1], coefs[name])
        else:
            coefs[name] = E.fit_loglinear_multi(parts_cal, cal_q["levels"])
            probs[name] = E.combine_multi(parts_tgt, coefs[name])
    run_dir.mkdir(parents=True, exist_ok=True)
    qids = [r["question_id"] for r in rows]
    n_of = {r["question_id"]: r["num_games"] for r in rows}
    for name, pr in probs.items():
        _, pred = E.decode_rows(qids, pr, "expected_score")
        pd.DataFrame([{"question_id": q, "pred_rank": LEVELS[int(k)], "num_games": int(n_of[q]),
                       **{f"p_{lv}": float(v[j]) for j, lv in enumerate(LEVELS)}}
                      for q, k, v in zip(qids, pred, pr) if k >= 0]).to_parquet(run_dir / f"pred_{name}.parquet", index=False)
    summary: dict[str, Any] = {"run_id": run_dir.name, "experiment_id": "R2-07", "step": "step-16", "subcommand": "apply",
                               "r2_07_final_version": R2_07_FINAL_VERSION, "partition": qm.get("partition"),
                               "questions_hash": qm.get("questions_hash"), "scoring": mode or "none", "loglinear": coefs,
                               "hsl": {k: v for k, v in (hsl or {}).items() if k not in ("l_cal", "l_tgt")} or None,
                               "hsl_opponent": {k: v for k, v in (hsl_opp or {}).items() if k not in ("l_cal", "l_tgt")} or None,
                               "hsl_opponent_hd": {k: v for k, v in (hsl_opp_hd or {}).items() if k not in ("l_cal", "l_tgt")} or None,
                               "trainfit": tf_info,
                               "metric_version": score_local.METRIC_VERSION, "registry": "not_written"}
    if mode:
        # 只有 Pilot（描述）與批准過的 Validation（一次）才讀答案；Validation 先佔位（預測已全部寫完）
        if mode == "once":
            _reserve_validation(store, approval, run_dir)
        _, truth, _ = load_questions(Path(args.questions_dir), split_manifest)
        clusters = {json.loads(line)["question_id"]: json.loads(line).get("cluster_id")
                    for line in (Path(args.questions_dir) / "answer_key.jsonl").read_text(encoding="utf-8").splitlines() if line}
        scores = {name: C._score(E.decode_rows(qids, pr, "expected_score")[0], truth, n_of) for name, pr in probs.items()}
        base = scores[fin["control"]]["per_question"]
        cands = [n for n in fin["pipelines"] if n != fin["control"]]
        diffs = {c: {q: scores[c]["per_question"].get(q, 0.0) - base.get(q, 0.0) for q in truth} for c in cands}
        vs = C.judge(diffs, clusters, fin["decision"]) if cands else {}
        summary.update(scores={n: s["score"] for n, s in scores.items()}, by_num_games={n: s["by_num_games"] for n, s in scores.items()},
                       control=fin["control"],
                       decision_vs_control={c: {k: s[k] for k in ("mean_diff", "ci_uncorrected", "p_better", "p_better_holm", "better",
                                                                 "p_noninferior", "p_noninferior_holm", "non_inferior")} for c, s in vs.items()})
    man = {"run_id": run_dir.name, "task": "R2", "experiment_id": "R2-07", "step": "step-16", "subcommand": "apply",
           "r2_07_final_version": R2_07_FINAL_VERSION, "purpose": "凍結管線：擬合只用 Calibration，套用到目標題目（P1／P2／P3）",
           "evidence_level": "L2" if run["data_kind"] == "real" else "L1", "pipelines": fin["pipelines"],
           "se_models": {n: fin["se_models"][n] for n in used}, "r2_00": r2["seeds"] if r2 else None,
           "questions_dir": str(args.questions_dir), "questions_hash": qm.get("questions_hash"), "partition": qm.get("partition"),
           "scores_root": str(args.scores_root), "target_hsl": args.target_hsl, "target_hsl_opponent": target_opp, "validation_approval": approval,
           "trainfit": fin.get("trainfit"),
           "config_file": args.config, "config_sha256": file_sha256(cfg_path), "git_commit": B._git("rev-parse", "HEAD"),
           "git_dirty": bool(B._git("status", "--porcelain")), "metric_version": score_local.METRIC_VERSION,
           "split_hash": split_manifest.get("split_hash"), "fit_partition": C.FIT_PARTITION, "created_at": utc_now(),
           "registry": "not_written"}
    B._write_json(run_dir / "run_manifest.json", man)
    B._write_json(run_dir / "params.json", {"loglinear": coefs, "se_gauss": {(n if how == "board_mean" else f"{n}|{how}"): v["gauss"] for (n, how), v in se.items()},
                                            "r2_00": r2["seeds"] if r2 else None})
    B._write_json(run_dir / "environment.json", {**environment(), "device": str(device)})
    B._write_json(run_dir / "resource_usage.json", {"device": str(device), "wall_seconds_total": round(time.perf_counter() - t0, 2),
                                                    "paid_gpu_cost": 0})
    B._write_json(run_dir / "comparison.json", summary)
    if mode == "once":
        store.log_activity("validation_evaluated", approval_id=approval, evidence_level="L2", evidence_ref=str(run_dir),
                           summary=f"Validation 一次性評估（{run_dir.name}）：{ {n: round(v, 4) for n, v in summary['scores'].items()} }")
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="R2-07/step-16：凍結管線（Calibration 擬合、套用到任意題目檔）")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sc = sub.add_parser("score")
    sc.add_argument("--config", required=True)
    sc.add_argument("--model", required=True)
    sc.add_argument("--questions-dir", required=True)
    sc.add_argument("--run-dir", required=True)
    sc.add_argument("--device", default="auto")
    sc.add_argument("--workers", type=int)
    ap_ = sub.add_parser("apply")
    ap_.add_argument("--config", required=True)
    ap_.add_argument("--questions-dir", required=True)
    ap_.add_argument("--scores-root", required=True)
    ap_.add_argument("--target-hsl")
    ap_.add_argument("--target-hsl-opponent", help="目標題目的 HumanSL 對手抽取 Run（管線用到 hsl_opponent 時必給）")
    ap_.add_argument("--run-dir", required=True)
    ap_.add_argument("--device", default="auto")
    ap_.add_argument("--validation-approval")
    pt = sub.add_parser("prepare-test")
    pt.add_argument("--config", required=True)
    pt.add_argument("--csv", required=True, action="append", help="官方測試題 CSV；Public、Private 各給一次")
    pt.add_argument("--out-dir", required=True)
    args = ap.parse_args(argv)
    try:
        result = {"score": score, "apply": apply, "prepare-test": prepare_test}[args.cmd](args)
    except (R2FinalError, E.R2EnsembleError, C.R2CalibrationError, O.R2OfflineError, H.R2HumanSLError, T.R2TrainFitError, D.R2DecodeError,
            B.R2BaselineError, BaselineError, AuditInputError) as exc:
        print(json.dumps({"error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
