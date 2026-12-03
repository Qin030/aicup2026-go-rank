"""R2-01/step-01：低成本統計特徵＋LightGBM（E01）。PROJECT_PLAN.md §3.6、§3.6.6。

* **特徵**：共用核心的 11 個單局特徵（``src/common/features.py``，只看目標執色的落子），從
  ``exp/t2/features/scalar`` 的快取讀；快取沒有的才現算（結果相同）。
* **模型**：每局一筆的十類 LightGBM（標籤＝該列玩家的等級，官方 ``LEVELS`` 順序）。只在 **Train** 擬合；
  輪數以 **Pilot** 各局的 multi_logloss 早停（R2 的所有選擇只用 Pilot）。決定性模式、固定執行緒數。
* **判級**：沿用 R2-08 事先列出的 8 組（``r2_08_calibration``）：溫度＋每級偏差只在 **Calibration** 估，
  再以平均機率或對數機率加總合併一題的各局、取 argmax 或期望得分。對照是本 Run 自己的官方判級
  ``none/mean_prob/argmax``；以玩家分群的配對 Bootstrap，「較優」「不劣」各自 Holm 校正。
* R2-00＋R2-08（``RUN-R2-08-s1``）的分數只作描述性對照，不做判定。

紀律：結果只寫進本次 Run 目錄（不覆寫）；``exp/t2/registry.jsonl`` 由作者確認後經 ``event_store`` 寫入。

用法：
    python -m src.t2_strength.r2_01_lgbm --config configs/experiments/R2-01.yaml --run-dir exp/t2/runs/<id>
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import pandas as pd

from src.common import dataset as D
from src.common.event_store import utc_now
from src.common.schema import LEVELS, RANK_TO_ID
from src.t2_strength import r2_00_baseline as B
from src.t2_strength import r2_08_calibration as C
from src.t2_strength.minimal_baseline import BaselineError, environment, load_questions
from tools import score_local
from tools.dataset_audit import (ANSWER_KEY, AuditInputError, file_sha256, load_partition, read_partition_games,
                                 resolve_inputs)

R2_01_VERSION = "r2_01_lgbm.v1"
REFERENCE_RUN = "exp/t2/runs/RUN-R2-08-s1"
REFERENCE_CANDIDATE = "temp_bias/sum_logprob/expected_score"


class R2LgbmError(RuntimeError):
    """設定或輸入不允許執行。"""


# --- 設定 -------------------------------------------------------------------

def load_config(path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """gate 依 R2-08 的 ``validate_gate``，另要求擬合只用 Train；run 區段的 LightGBM 參數型別逐一檢查。"""
    gate, run = C.read_config(path)
    C.validate_gate(gate)
    if (gate.get("data") or {}).get("train_partition") != B.TRAIN_PARTITION:
        raise R2LgbmError(f"gate.data.train_partition 必須是 {B.TRAIN_PARTITION!r}")
    for key in ("input", "feature_cache"):
        if not isinstance(run.get(key), str) or not run[key]:
            raise R2LgbmError(f"run.{key} 必須是非空字串（官方 train_*.csv 目錄／特徵快取根目錄）")
    for key, lo in (("seed", 0), ("num_threads", 1)):
        v = run.get(key)
        if not isinstance(v, int) or isinstance(v, bool) or v < lo:
            raise R2LgbmError(f"run.{key} 必須是 ≥ {lo} 的整數：{v!r}")
    lg = run.get("lgbm")
    if not isinstance(lg, dict):
        raise R2LgbmError("run.lgbm 必須是 mapping")
    if not isinstance(lg.get("learning_rate"), (int, float)) or isinstance(lg.get("learning_rate"), bool) \
            or not 0 < lg["learning_rate"] <= 1:
        raise R2LgbmError("run.lgbm.learning_rate 必須介於 0 與 1")
    for key, lo in (("num_leaves", 2), ("min_data_in_leaf", 1), ("max_rounds", 1), ("early_stopping_rounds", 1)):
        v = lg.get(key)
        if not isinstance(v, int) or isinstance(v, bool) or v < lo:
            raise R2LgbmError(f"run.lgbm.{key} 必須是 ≥ {lo} 的整數：{v!r}")
    unknown = sorted(set(lg) - {"learning_rate", "num_leaves", "min_data_in_leaf", "max_rounds", "early_stopping_rounds"})
    if unknown:
        raise R2LgbmError(f"run.lgbm 有不認得的鍵：{unknown}")
    return gate, run


# --- 資料 -------------------------------------------------------------------

def partition_games(input_dir: str, split_dir: Path, data_kind: str, partitions: tuple[str, ...]
                    ) -> tuple[dict[str, Any], dict[str, list[dict[str, Any]]]]:
    """一次讀過訓練 CSV，取出各切分的棋局（棋譜原文、執色、等級）。"""
    files = resolve_inputs([input_dir])
    wanted: dict[tuple[str, int], dict[str, str]] = {}
    owner: dict[tuple[str, int], str] = {}
    split_manifest: dict[str, Any] = {}
    for part in partitions:
        split_manifest, w, _ = load_partition(split_dir, task="r2", data_kind=data_kind, partition=part, files=files)
        wanted.update(w)
        owner.update({k: part for k in w})
    records, sgf = read_partition_games(files, wanted, game_key=False)
    out: dict[str, list[dict[str, Any]]] = {p: [] for p in partitions}
    for r in records:
        if r["rank"] in RANK_TO_ID:
            key = (r["source"], r["row"])
            out[owner[key]].append({"sgf_content": sgf[key], "color": r["color"], "rank": r["rank"],
                                    "player_id": r["player_id"], "game_id": r["game_id"]})
    return split_manifest, out


def feature_matrix(records: list[dict[str, Any]], cache: D.FeatureCache) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """逐局特徵（NaN 保留，LightGBM 原生處理）與「可用」遮罩（解析失敗的局為 False）。"""
    rows, report = D.build_feature_table(records, cache, workers=1)
    x = np.array([[float(r[f]) for f in cache.feature_ids] for r in rows], dtype=np.float64)
    ok = np.array([r.get("error_kind") is None for r in rows], dtype=bool)
    return x, ok, report.as_dict()


# --- 執行 -------------------------------------------------------------------

def run(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.perf_counter()
    gate, cfg = load_config(Path(args.config))
    run_dir = Path(args.run_dir)
    if run_dir.exists() and any(run_dir.iterdir()):
        raise R2LgbmError(f"{run_dir} 已有內容；結果不覆寫，請換目錄")
    data, dec, lg = gate["data"], gate["decision"], cfg["lgbm"]
    split_dir, qdir = Path(data["split_dir"]), Path(data["questions_dir"])
    split_manifest = json.loads((split_dir / "split_manifest.json").read_text(encoding="utf-8"))
    q_rows, truth, qm = load_questions(qdir, split_manifest)
    if qm.get("partition") != B.SELECTION_PARTITION:
        raise R2LgbmError(f"題目必須出自 {B.SELECTION_PARTITION!r}：本次是 {qm.get('partition')!r}")
    clusters = {a["question_id"]: a.get("cluster_id") for a in
                (json.loads(line) for line in (qdir / ANSWER_KEY).read_text(encoding="utf-8").splitlines() if line)}

    t_feat = time.perf_counter()
    split_manifest, games = partition_games(cfg["input"], split_dir, split_manifest.get("data_kind", "real"),
                                            (data["train_partition"], data["fit_partition"]))
    with D.FeatureCache(cfg["feature_cache"]) as cache:
        if len(cache) == 0:
            # 快取是空的（或 Feature Card 改版落到新庫）：逐局現算 70 萬局只用單一程序，會花一個多小時；先停下
            raise R2LgbmError(f"特徵快取 {cfg['feature_cache']} 目前的庫是空的：先執行 tools/feature_cache_manager.py build")
        feature_ids = list(cache.feature_ids)
        feature_set_hash = cache.feature_set_hash
        x_tr, ok_tr, rep_tr = feature_matrix(games[data["train_partition"]], cache)
        x_cal, ok_cal, rep_cal = feature_matrix(games[data["fit_partition"]], cache)
        pilot_games = [{"sgf_content": r[f"sgf_{k}"], "color": r[f"color_{k}"], "question_id": r["question_id"]}
                       for r in q_rows for k in range(1, r["num_games"] + 1)]
        x_pi, ok_pi, rep_pi = feature_matrix(pilot_games, cache)
    feature_seconds = time.perf_counter() - t_feat
    y_tr = np.array([RANK_TO_ID[r["rank"]] for r in games[data["train_partition"]]], dtype=np.int64)
    y_cal = np.array([RANK_TO_ID[r["rank"]] for r in games[data["fit_partition"]]], dtype=np.int64)
    owner = np.array([g["question_id"] for g in pilot_games])
    y_pi = np.array([RANK_TO_ID[truth[q]] for q in owner], dtype=np.int64)

    params = {"objective": "multiclass", "num_class": len(LEVELS), "learning_rate": float(lg["learning_rate"]),
              "num_leaves": lg["num_leaves"], "min_data_in_leaf": lg["min_data_in_leaf"], "deterministic": True,
              "force_row_wise": True, "num_threads": cfg["num_threads"], "seed": cfg["seed"], "verbose": -1}
    t_train = time.perf_counter()
    dtrain = lgb.Dataset(x_tr[ok_tr], y_tr[ok_tr], feature_name=feature_ids, free_raw_data=False)
    dpilot = lgb.Dataset(x_pi[ok_pi], y_pi[ok_pi], feature_name=feature_ids, reference=dtrain, free_raw_data=False)
    evals: dict[str, Any] = {}
    booster = lgb.train(params, dtrain, num_boost_round=lg["max_rounds"], valid_sets=[dpilot], valid_names=["pilot"],
                        callbacks=[lgb.early_stopping(lg["early_stopping_rounds"], verbose=False),
                                   lgb.record_evaluation(evals)])
    train_seconds = time.perf_counter() - t_train
    best_iter = int(booster.best_iteration or booster.current_iteration())

    def logits(x: np.ndarray, ok: np.ndarray) -> np.ndarray:
        z = np.full((len(x), len(LEVELS)), np.nan, dtype=np.float64)
        if ok.any():
            z[ok] = booster.predict(x[ok], num_iteration=best_iter, raw_score=True)
        return z

    z_cal, z_pi = logits(x_cal, ok_cal), logits(x_pi, ok_pi)
    params_cal = C.fit_temp_bias(z_cal[ok_cal], y_cal[ok_cal], class_balanced=data["class_balanced_fit"])
    q_logits = {r["question_id"]: z_pi[(owner == r["question_id"]) & ok_pi] for r in q_rows}
    n_of = {r["question_id"]: r["num_games"] for r in q_rows}
    cands = {}
    for cand in C.CANDIDATES:
        rows, probs = C.predict(q_logits, cand, params_cal)
        cands[cand] = {**C._score(rows, truth, n_of), "rows": rows, "probs": probs}
    control = cands[C.CONTROL]["per_question"]
    diffs = {cand: {q: cands[cand]["per_question"].get(q, 0.0) - control.get(q, 0.0) for q in truth}
             for cand in C.CANDIDATES[1:]}
    decisions = C.judge(diffs, clusters, dec)

    run_dir.mkdir(parents=True, exist_ok=True)
    mdir = run_dir / "models" / run_dir.name
    mdir.mkdir(parents=True)
    booster.save_model(str(mdir / "lgbm_model.txt"), num_iteration=best_iter)
    for cand, c in cands.items():
        pd.DataFrame([{**r, "num_games": n_of[r["question_id"]],
                       **{f"p_{lv}": float(c["probs"][r["question_id"]][i]) for i, lv in enumerate(LEVELS)}}
                      for r in c["rows"]]).to_parquet(run_dir / f"pred_{cand.replace('/', '__')}.parquet", index=False)
        del c["rows"], c["probs"], c["per_question"]
    importance = {f: {"gain": float(g), "split": int(s)} for f, g, s in
                  zip(feature_ids, booster.feature_importance("gain", iteration=best_iter),
                      booster.feature_importance("split", iteration=best_iter))}
    ref_path = Path(REFERENCE_RUN) / "comparison.json"
    reference = None
    if ref_path.is_file():
        ref = json.loads(ref_path.read_text(encoding="utf-8"))
        reference = {"run": REFERENCE_RUN, "candidate": REFERENCE_CANDIDATE,
                     "score": (ref.get("scores") or {}).get("best", {}).get(REFERENCE_CANDIDATE),
                     "note": "描述性對照（R2-00 Best＋R2-08 判級）；不做判定"}
    best_cand = max(C.CANDIDATES, key=lambda k: cands[k]["score"] if cands[k]["score"] is not None else -1.0)
    summary = {"run_id": run_dir.name, "experiment_id": "R2-01", "step": "step-01", "r2_01_version": R2_01_VERSION,
               "control": C.CONTROL, "best_iteration": best_iter,
               "pilot_game_logloss_at_best": float(evals["pilot"]["multi_logloss"][best_iter - 1]),
               "scores": {c: cands[c]["score"] for c in C.CANDIDATES},
               "best_candidate_by_score": best_cand,
               "decision": {c: {k: s[k] for k in ("mean_diff", "ci_uncorrected", "p_better", "p_better_holm", "better",
                                                  "p_noninferior", "p_noninferior_holm", "non_inferior")}
                            for c, s in decisions.items()},
               "reference": reference, "exploratory": True, "metric_version": score_local.METRIC_VERSION,
               "registry": "not_written"}
    resolved = {"gate": gate, "run": cfg, "lgbm_params": params}
    B._write_json(run_dir / "resolved_config.json", resolved)
    B._write_json(run_dir / "run_manifest.json", {
        "run_id": run_dir.name, "task": "R2", "experiment_id": "R2-01", "step": "step-01", "r2_01_version": R2_01_VERSION,
        "purpose": "R2-01 低成本統計特徵＋LightGBM（E01）；判級沿用 R2-08 的 8 組", "evidence_level": "L3",
        "config_file": args.config, "config_sha256": file_sha256(Path(args.config)),
        "model_file": str(mdir / "lgbm_model.txt"), "model_sha256": file_sha256(mdir / "lgbm_model.txt"),
        "feature_set_hash": feature_set_hash, "feature_ids": feature_ids,
        "git_commit": B._git("rev-parse", "HEAD"), "git_dirty": bool(B._git("status", "--porcelain")),
        "metric_version": score_local.METRIC_VERSION, "data_hash": split_manifest.get("data_hash"),
        "split_hash": split_manifest.get("split_hash"), "questions_hash": qm.get("questions_hash"),
        "seed": cfg["seed"], "fit_partition": data["fit_partition"], "selection_partition": B.SELECTION_PARTITION,
        "created_at": utc_now(), "registry": "not_written"})
    B._write_json(run_dir / "environment.json", {**environment(), "lightgbm": lgb.__version__, "num_threads": cfg["num_threads"]})
    B._write_json(run_dir / "results.json", {"calibration": params_cal, "candidates": cands, "vs_control": decisions,
                                             "feature_importance": importance,
                                             "feature_cache_reports": {"train": rep_tr, "calibration": rep_cal, "pilot": rep_pi}})
    B._write_json(run_dir / "training_log.json", {"pilot_multi_logloss": evals["pilot"]["multi_logloss"],
                                                  "best_iteration": best_iter})
    B._write_json(run_dir / "resource_usage.json", {
        "wall_seconds_total": round(time.perf_counter() - t0, 2), "feature_seconds": round(feature_seconds, 2),
        "train_seconds": round(train_seconds, 2), "train_games": int(ok_tr.sum()), "calibration_games": int(ok_cal.sum()),
        "pilot_games": int(ok_pi.sum()), "num_threads": cfg["num_threads"], "device": "cpu", "paid_gpu_cost": 0})
    B._write_json(run_dir / "comparison.json", summary)
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="R2-01/step-01：低成本統計特徵＋LightGBM")
    ap.add_argument("--config", required=True)
    ap.add_argument("--run-dir", required=True)
    args = ap.parse_args(argv)
    try:
        result = run(args)
    except (R2LgbmError, C.R2CalibrationError, B.R2BaselineError, BaselineError, AuditInputError, D.FeatureCacheError) as exc:
        print(json.dumps({"error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
