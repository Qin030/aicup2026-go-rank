#!/usr/bin/env python3
"""多模型預測集成與提交檔格式檢查入口。
把多個 Run 在**同一組題目**上的預測合成一份提交檔，並以退出碼判定格式是否有效。
格式檢查一律呼叫 ``score_local.validate_submission``（單一實作，本檔不另寫一套規則）。
子指令：
* ``ensemble``：讀兩個以上（也可一個）輸入——Run 目錄（讀 ``<run>/<--pred-name>``，預設 ``val_predictions.parquet``）
  或預測檔（``.csv``／``.parquet``）——合成後寫入 ``--out-dir``：官方檔名的提交檔、``ensemble_manifest.json``、``dry_run.json``。
  - **R2**：每個輸入轉成十級分布——有 ``p_D`` … ``p_6D`` 十欄就用機率（須有限、非負、總和 1±1e-3），
    否則 ``pred_rank`` 轉 one-hot——加權平均後解碼：
    ``argmax``（預設；最多票／最高機率）或 ``expected_score``（最大化正式計分期望 ``p_k + e^-1 (p_{k-1} + p_{k+1})``）。
    平手先比另一個準則，再取較小的官方索引（固定、可重現）。十級順序只用官方 ``LEVELS``，不用字串排序。
  - **R1**：Top-K 名次加權融合（K ≥ 5，取連續的 ``top_1`` … ``top_K``）：玩家分數 ``Σ w_i f(r_i)``，
    ``--r1-method exp``（預設，``f(r) = e^-(r-1)``，與正式計分同權重）或 ``rrf``（``f(r) = 1/(60 + r)``）。
    平手依序比：較佳的最好名次、玩家 ID 字串（固定、可重現）。
  輸入必須是同一個任務、**完全相同的題號集合**；Run 目錄的 ``run_manifest.json`` 若都有 ``questions_hash`` 也必須相同。
  權重須為有限正數，預設等權。輸出檔已存在即拒絕（不覆寫提交檔）。
格式選項：
* ``--candidates PATH``（可重複）：R1 候選庫 CSV（``player_id`` 欄）。玩家的池別取 ``pub_``／``priv_`` 前綴；
  本機候選庫無前綴時以檔案的完整路徑區分池別。R1 未提供候選庫即不宣稱格式有效（官方：填錯池即無效提交）。
* ``--local-ids``：本機題目（``make-questions`` 的輸出）刻意不帶 ``pub_``／``priv_`` 前綴，也不分兩池。
  前綴缺失列為 ``known_local_issue``，其餘檢查須全過才算 ``format_valid_except_local_ids``；
  R1 另核對每題五名都出自同一個本機候選庫。**本機模式通過不代表可上傳**。
* ``--partial``：只檢查局部檔案（不要求 public／private 各 400 題）；正式提交不得使用。
用法：
    python tools/ensemble_submit.py ensemble --task R2 --input RUN_A --input RUN_B --input RUN_C --out-dir OUT         [--weight 1 --weight 1 --weight 2] [--decode expected_score] [--pred-name test_predictions.parquet] [--local-ids]
    python tools/ensemble_submit.py ensemble --task R1 --input RUN_A --input RUN_B --out-dir OUT         --candidates cand_pub.csv --candidates cand_priv.csv [--r1-method rrf]
退出碼：0 = 成功且格式有效（``--local-ids`` 時為除本機題號外有效）；1 = 輸入錯誤；
3 = 格式無效，檢查報告照常寫出。
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

  
from tools import score_local as SL  # noqa: E402

ENSEMBLE_VERSION = "ensemble_submit.v1"
EXIT_INPUT, EXIT_INVALID = 1, 3
OFFICIAL_NAMES = {"R1": "submission_player.csv", "R2": "submission_rank.csv"}
PROB_COLUMNS = tuple(f"p_{lv}" for lv in SL.LEVELS)
PROB_SUM_TOL = 1e-3
TIE_DIGITS = 12          # 浮點平手：四捨五入到 1e-12 再比，避免 1/3 + 1/3 與 2/3 的末位誤差決定名次
RRF_K = 60
LOCAL_PREFIX_ISSUE = "缺 pub_／priv_ 前綴"


class EnsembleError(ValueError):
    """輸入不可用或彼此不一致。"""


# --- 讀輸入 -----------------------------------------------------------------

def _read_table(path: Path) -> tuple[list[str], list[dict[str, Any]]]:
    if not path.is_file():
        raise EnsembleError(f"找不到預測檔：{path}")
    if path.suffix == ".parquet":
        try:
            import pandas as pd   # 只有讀 parquet 才需要
            df = pd.read_parquet(path)
        except (OSError, ValueError, ImportError) as exc:
            raise EnsembleError(f"無法讀取 {path}：{type(exc).__name__}: {exc}") from exc
        return [str(c) for c in df.columns], df.to_dict("records")
    if path.suffix == ".csv":
        try:
            return SL.read_csv_rows(path)
        except SL.ScoringError as exc:
            raise EnsembleError(str(exc)) from exc
    raise EnsembleError(f"預測檔必須是 .csv 或 .parquet：{path}")


def load_input(spec: str, pred_name: str) -> dict[str, Any]:
    """Run 目錄或預測檔 → 欄位、列與來源資訊（含 Run Manifest 的任務與題目集雜湊）。"""
    p = Path(spec)
    info: dict[str, Any] = {"input": spec, "kind": "file", "run_id": None, "task": None,
                            "questions_hash": None, "seed": None}
    if p.is_dir():
        mp = p / "run_manifest.json"
        try:
            man = json.loads(mp.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise EnsembleError(f"Run 目錄 {p} 的 run_manifest.json 無法讀取：{exc}") from exc
        if not isinstance(man, dict) or man.get("task") not in ("R1", "R2"):
            raise EnsembleError(f"{mp} 缺 task（必須是 R1 或 R2）")
        info.update(kind="run_dir", run_id=man.get("run_id"), task=man["task"],
                    questions_hash=man.get("questions_hash"), seed=man.get("seed"))
        p = p / pred_name
    header, rows = _read_table(p)
    info.update(pred_file=str(p), sha256=SL.file_sha256(p), header=header, rows=rows)
    return info


def _cell(v: Any) -> str:
    """CSV 的空字串、parquet 的 None／NaN 一律視為空值。"""
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return ""
    return str(v).strip()


def _qid(row: dict[str, Any], src: str, i: int) -> str:
    q = _cell(row.get("question_id"))
    if not q:
        raise EnsembleError(f"{src} 第 {i} 列的 question_id 是空的")
    return q


def r2_distributions(info: dict[str, Any]) -> tuple[list[str], dict[str, list[float]], str]:
    """R2 輸入 → (題號順序, 題號 → 十級分布, 輸入型態 probability／one_hot)。"""
    header, rows, src = info["header"], info["rows"], info["pred_file"]
    has_probs = [c for c in PROB_COLUMNS if c in header]
    if has_probs and len(has_probs) != len(PROB_COLUMNS):
        raise EnsembleError(f"{src} 只有部分機率欄 {has_probs}；必須十欄 {list(PROB_COLUMNS)} 齊全")
    if not has_probs and "pred_rank" not in header:
        raise EnsembleError(f"{src} 缺 pred_rank，也沒有十個機率欄 {list(PROB_COLUMNS)}")
    if "question_id" not in header:
        raise EnsembleError(f"{src} 缺 question_id 欄")
    order: list[str] = []
    dist: dict[str, list[float]] = {}
    for i, r in enumerate(rows, start=1):
        q = _qid(r, src, i)
        if q in dist:
            raise EnsembleError(f"{src} 的 question_id 重複：{q}")
        if has_probs:
            try:
                p = [float(r[c]) for c in PROB_COLUMNS]
            except (TypeError, ValueError) as exc:
                raise EnsembleError(f"{src} 題 {q} 的機率不是數值：{exc}") from exc
            if any(not math.isfinite(x) or x < 0 for x in p):
                raise EnsembleError(f"{src} 題 {q} 的機率含負值或非有限值")
            s = sum(p)
            if abs(s - 1.0) > PROB_SUM_TOL:
                raise EnsembleError(f"{src} 題 {q} 的機率總和 {s:.6f} 不是 1（容許 ±{PROB_SUM_TOL}）")
            p = [x / s for x in p]
        else:
            lab = _cell(r.get("pred_rank"))
            if lab not in SL.RANK_TO_ID:
                raise EnsembleError(f"{src} 題 {q} 的 pred_rank {lab!r} 不是官方十級標籤 {list(SL.LEVELS)}")
            p = [0.0] * len(SL.LEVELS)
            p[SL.RANK_TO_ID[lab]] = 1.0
        order.append(q)
        dist[q] = p
    return order, dist, ("probability" if has_probs else "one_hot")


def r1_rankings(info: dict[str, Any]) -> tuple[list[str], dict[str, list[str]], int]:
    """R1 輸入 → (題號順序, 題號 → 名次清單, K)。K 是連續的 top_1…top_K 欄數，至少 5。"""
    header, rows, src = info["header"], info["rows"], info["pred_file"]
    if "question_id" not in header:
        raise EnsembleError(f"{src} 缺 question_id 欄")
    k = 0
    while f"top_{k + 1}" in header:
        k += 1
    if k < SL.R1_TOP_K:
        raise EnsembleError(f"{src} 只有 top_1…top_{k}；R1 至少要 top_1…top_{SL.R1_TOP_K}")
    order: list[str] = []
    ranks: dict[str, list[str]] = {}
    for i, r in enumerate(rows, start=1):
        q = _qid(r, src, i)
        if q in ranks:
            raise EnsembleError(f"{src} 的 question_id 重複：{q}")
        picks = [_cell(r.get(f"top_{j}")) for j in range(1, k + 1)]
        if any(not x for x in picks):
            raise EnsembleError(f"{src} 題 {q} 的 Top-{k} 有空值")
        if len(set(picks)) != k:
            raise EnsembleError(f"{src} 題 {q} 的 Top-{k} 有重複玩家")
        order.append(q)
        ranks[q] = picks
    return order, ranks, k


def check_consistency(infos: list[dict[str, Any]], qsets: list[list[str]]) -> tuple[str | None, list[str]]:
    """同題號集合、同題目集雜湊；回傳 (共同的 questions_hash 或 None, 警告)。"""
    warnings: list[str] = []
    first = set(qsets[0])
    for info, qs in zip(infos[1:], qsets[1:]):
        if set(qs) != first:
            only_a, only_b = sorted(first - set(qs))[:3], sorted(set(qs) - first)[:3]
            raise EnsembleError(
                f"{infos[0]['input']} 與 {info['input']} 的題號集合不同（只在前者 {only_a}…，只在後者 {only_b}…）；"
                "只能集成同一組題目的預測")
    hashes = {i["questions_hash"] for i in infos}
    if len(hashes - {None}) > 1:
        raise EnsembleError(f"Run 的 questions_hash 不一致：{sorted(h for h in hashes if h)}；只能集成同一組題目的預測")
    if None in hashes:
        warnings.append("有輸入不是帶 questions_hash 的 Run 目錄：只核對了題號集合，無法以雜湊確認題目內容相同")
        return None, warnings
    return next(iter(hashes)), warnings


def normalize_weights(weights: list[float] | None, n: int) -> list[float]:
    if weights is None:
        return [1.0 / n] * n
    if len(weights) != n:
        raise EnsembleError(f"--weight 給了 {len(weights)} 個，但 --input 有 {n} 個（必須一一對應）")
    if any(not math.isfinite(w) or w <= 0 for w in weights):
        raise EnsembleError("--weight 必須是有限的正數")
    m = max(weights)                       # 先除以最大值：[1e308, 1e308] 直接相加會溢位成 inf，權重全變 0
    scaled = [w / m for w in weights]
    s = sum(scaled)
    return [w / s for w in scaled]


# --- 合成 -------------------------------------------------------------------

def _q(x: float) -> float:
    return round(x, TIE_DIGITS)


def r2_expected_scores(p: list[float]) -> list[float]:
    """每個候選級別的正式計分期望值：命中 1、相鄰 e^-1、其餘 0。"""
    n, near = len(p), math.exp(-1)
    return [p[k] + near * ((p[k - 1] if k > 0 else 0.0) + (p[k + 1] if k + 1 < n else 0.0)) for k in range(n)]


def r2_decode(p: list[float], decode: str) -> int:
    """分布 → 官方索引。平手先比另一個準則，再取較小索引。"""
    e = r2_expected_scores(p)
    if decode == "argmax":
        key = lambda k: (-_q(p[k]), -_q(e[k]), k)         # noqa: E731
    elif decode == "expected_score":
        key = lambda k: (-_q(e[k]), -_q(p[k]), k)         # noqa: E731
    else:
        raise EnsembleError(f"未知的解碼方式 {decode!r}")
    return min(range(len(p)), key=key)


def r1_fuse(rankings: list[list[str]], weights: list[float], method: str, top_k: int = SL.R1_TOP_K) -> list[str]:
    """多份名次清單 → 融合後前 ``top_k`` 名（相異）。"""
    if method == "exp":
        f = lambda r: math.exp(-(r - 1))                 # noqa: E731
    elif method == "rrf":
        f = lambda r: 1.0 / (RRF_K + r)                  # noqa: E731
    else:
        raise EnsembleError(f"未知的 R1 融合方式 {method!r}")
    score: dict[str, float] = {}
    best: dict[str, int] = {}
    for picks, w in zip(rankings, weights):
        for r, pid in enumerate(picks, start=1):
            score[pid] = score.get(pid, 0.0) + w * f(r)
            best[pid] = min(best.get(pid, r), r)
    ordered = sorted(score, key=lambda pid: (-_q(score[pid]), best[pid], pid))
    return ordered[:top_k]


def build_ensemble(task: str, infos: list[dict[str, Any]], weights: list[float], *, decode: str = "argmax",
                   r1_method: str = "exp") -> dict[str, Any]:
    """合成提交列與診斷。題目順序沿用第一個輸入（保留 public→private 的原始順序）。"""
    for info in infos:                     # 先核對任務：R1 的 Run 不該以「缺 pred_rank」這種間接訊息被擋
        if info["task"] is not None and info["task"] != task:
            raise EnsembleError(f"{info['input']} 是 {info['task']} 的 Run，與 --task {task} 不符")
    if task == "R2":
        parsed = [r2_distributions(i) for i in infos]
        qh, warnings = check_consistency(infos, [p[0] for p in parsed])
        rows, unanimous = [], 0
        for q in parsed[0][0]:
            mix = [sum(w * d[1][q][k] for w, d in zip(weights, parsed)) for k in range(len(SL.LEVELS))]
            rows.append({"question_id": q, "pred_rank": SL.LEVELS[r2_decode(mix, decode)]})
            unanimous += len({r2_decode(d[1][q], "argmax") for d in parsed}) == 1
        method = {"decode": decode, "input_types": [p[2] for p in parsed]}
        agreement = {"unanimous_argmax_fraction": unanimous / len(rows) if rows else None}
    elif task == "R1":
        parsed = [r1_rankings(i) for i in infos]
        qh, warnings = check_consistency(infos, [p[0] for p in parsed])
        rows, unanimous = [], 0
        for q in parsed[0][0]:
            picks = r1_fuse([d[1][q] for d in parsed], weights, r1_method)
            rows.append({"question_id": q, **{f"top_{j}": p for j, p in enumerate(picks, start=1)}})
            unanimous += len({d[1][q][0] for d in parsed}) == 1
        method = {"r1_method": r1_method, "top_k_per_input": [p[2] for p in parsed]}
        agreement = {"unanimous_top1_fraction": unanimous / len(rows) if rows else None}
    else:
        raise EnsembleError(f"--task 必須是 R1 或 R2，收到 {task!r}")
    if not rows:
        raise EnsembleError("輸入沒有任何題目")
    return {"rows": rows, "questions_hash": qh, "warnings": warnings, "method": method, "agreement": agreement}


# --- 格式 Dry-run -----------------------------------------------------------

def load_candidate_pools(paths: list[str]) -> dict[str, str]:
    """候選庫 CSV → 玩家 → 池別。有 pub_／priv_ 前綴用前綴，否則以檔案的完整路徑（本機候選庫）區分。"""
    pools: dict[str, str] = {}
    for s in paths:
        p = Path(s)
        try:
            header, rows = SL.read_csv_rows(p)
        except SL.ScoringError as exc:
            raise EnsembleError(str(exc)) from exc
        if "player_id" not in header:
            raise EnsembleError(f"候選庫 {p} 缺 player_id 欄")
        for r in rows:
            pid = (r.get("player_id") or "").strip()
            if not pid:
                continue
            pool = SL.pool_of(pid) or f"local:{p.resolve()}"     # 完整路徑：不同資料夾的同名檔是不同池
            if pools.get(pid, pool) != pool:
                raise EnsembleError(f"玩家 {pid} 同時出現在 {pools[pid]} 與 {pool} 兩個候選庫")
            pools[pid] = pool
    return pools


def dry_run(task: str, submission: Path, *, candidate_pools: dict[str, str] | None, local_ids: bool,
            partial: bool, expect_rows: int | None) -> dict[str, Any]:
    """``score_local.validate_submission``＋本機題號判讀。回傳報告（含 ``exit_ok``）。"""
    rep = SL.validate_submission(task, submission, expect_rows=expect_rows, candidate_pools=candidate_pools,
                                 require_both_pools=not (partial or local_ids))
    out: dict[str, Any] = {"tool": "ensemble_submit.dry-run", "ensemble_version": ENSEMBLE_VERSION, **rep,
                           "local_ids": local_ids, "partial": partial,
                           "official_upload": "not_performed（本工具不上傳）"}
    if not local_ids:
        out["exit_ok"] = rep["format_valid"]
        return out
    known = [i for i in rep["issues"] if LOCAL_PREFIX_ISSUE in i]
    mixed: list[str] = []
    if task == "R1" and candidate_pools:
        _, rows = SL.read_csv_rows(submission)
        for r in rows:
            picks = [(r.get(f"top_{j}") or "").strip() for j in range(1, SL.R1_TOP_K + 1)]
            if len({candidate_pools.get(p) for p in picks}) > 1:
                mixed.append((r.get("question_id") or "").strip())
    out.update(known_local_issue=known, mixed_pool_questions=mixed[:20], n_mixed_pool_questions=len(mixed),
               format_valid_except_local_ids=len(known) == len(rep["issues"]) and not mixed,
               note="本機題號刻意不帶 pub_／priv_、不分兩池：前綴缺失是預期內，其餘檢查須全過；"
                    "R1 另核對每題五名出自同一本機候選庫。本機模式通過不代表可上傳")
    out["exit_ok"] = out["format_valid_except_local_ids"]
    return out


# --- 提交設定 ---------------------------------------------------------------
SELECTION_PRED_NAME = "val_predictions.parquet"     # Run 目錄內「選模集」預測的預設檔名


# --- CLI --------------------------------------------------------------------

def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _write_json(path: Path, obj: Any, *, exclusive: bool = False) -> None:
    with path.open("x" if exclusive else "w", encoding="utf-8") as fh:
        fh.write(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")


def _write_submission(task: str, path: Path, rows: list[dict[str, str]]) -> None:
    import csv
    cols = SL.R1_REQUIRED_COLUMNS if task == "R1" else SL.R2_REQUIRED_COLUMNS
    with path.open("x", encoding="utf-8", newline="") as fh:        # "x"：檔案已存在就失敗，絕不覆寫
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def _selection_snapshot(info: dict[str, Any], name: str) -> dict[str, Any]:
    """Run 目錄輸入：在 manifest 記下此刻選模集預測的路徑與 SHA-256。"""
    if info["kind"] != "run_dir":
        return {"selection_pred_file": None, "selection_sha256": None}
    sel = Path(info["input"]) / name
    return {"selection_pred_file": str(sel), "selection_sha256": SL.file_sha256(sel) if sel.is_file() else None}


def run_ensemble(args: argparse.Namespace) -> tuple[dict[str, Any], bool]:
    out_dir = Path(args.out_dir)
    sub_path = out_dir / OFFICIAL_NAMES[args.task]
    targets = [sub_path, out_dir / "ensemble_manifest.json", out_dir / "dry_run.json"]
    existing = [str(t) for t in targets if t.exists()]
    if existing:
        raise EnsembleError(f"輸出已存在，不覆寫：{existing}；請換一個 --out-dir")
    infos = [load_input(s, args.pred_name) for s in args.input]
    weights = normalize_weights(args.weight, len(infos))
    pools = load_candidate_pools(args.candidates) if args.candidates else None
    ens = build_ensemble(args.task, infos, weights, decode=args.decode, r1_method=args.r1_method)

    out_dir.mkdir(parents=True, exist_ok=True)
    _write_submission(args.task, sub_path, ens["rows"])
    dry = dry_run(args.task, sub_path, candidate_pools=pools, local_ids=args.local_ids, partial=args.partial,
                  expect_rows=args.expect_rows)
    _write_json(out_dir / "dry_run.json", dry)
    manifest = {
        "tool": "ensemble_submit.ensemble", "ensemble_version": ENSEMBLE_VERSION, "created_at": _now(),
        "task": args.task, "metric_version": SL.METRIC_VERSION, "method": ens["method"],
        "inputs": [{"input": i["input"], "kind": i["kind"], "run_id": i["run_id"], "seed": i["seed"],
                    "questions_hash": i["questions_hash"], "pred_file": i["pred_file"], "sha256": i["sha256"],
                    **_selection_snapshot(i, args.selection_pred_name),
                    "weight": (args.weight[n] if args.weight else 1.0), "normalized_weight": weights[n]}
                   for n, i in enumerate(infos)],
        "candidates": [{"path": c, "sha256": SL.file_sha256(c)} for c in args.candidates],
        "n_questions": len(ens["rows"]), "questions_hash": ens["questions_hash"],
        "agreement": ens["agreement"], "warnings": ens["warnings"],
        "output": {"submission": str(sub_path), "sha256": SL.file_sha256(sub_path), "dry_run": str(out_dir / "dry_run.json")},
        "format_valid": dry["format_valid"], "issues": dry["issues"], "exit_ok": dry["exit_ok"],
        "local_ids": args.local_ids,
        "evidence_level": "L1",
        "note": "依權重融合各輸入的預測並產生提交檔；格式檢查的結果見 dry_run.json。本工具不上傳。",
    }
    _write_json(out_dir / "ensemble_manifest.json", manifest)
    return manifest, dry["exit_ok"]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="AI CUP 2026 集成與提交檔 Dry-run")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def fmt_opts(p: argparse.ArgumentParser) -> None:
        p.add_argument("--task", required=True, choices=["R1", "R2"])
        p.add_argument("--candidates", action="append", default=[], help="R1 候選庫 CSV（player_id 欄）；可重複")
        p.add_argument("--local-ids", action="store_true", help="本機題目：前綴缺失列為預期內，其餘須全過")
        p.add_argument("--partial", action="store_true", help="只檢查局部檔案；正式提交不得使用")
        p.add_argument("--expect-rows", type=int, default=None)

    p = sub.add_parser("ensemble", help="多個 Run／預測檔合成一份提交檔並做格式 Dry-run")
    fmt_opts(p)
    p.add_argument("--input", action="append", required=True, help="Run 目錄或預測檔（.csv／.parquet）；可重複")
    p.add_argument("--weight", action="append", type=float, default=None, help="與 --input 一一對應；預設等權")
    p.add_argument("--pred-name", default="val_predictions.parquet", help="Run 目錄內的預測檔名")
    p.add_argument("--decode", choices=["argmax", "expected_score"], default="argmax", help="R2 解碼方式")
    p.add_argument("--r1-method", choices=["exp", "rrf"], default="exp", help="R1 名次融合方式")
    p.add_argument("--selection-pred-name", default=SELECTION_PRED_NAME,
                   help="Run 目錄內選模集（R1＝validation、R2＝pilot）預測的檔名；其 SHA-256 記入 Manifest")
    p.add_argument("--out-dir", required=True)

    args = ap.parse_args(argv)
    try:
        report, ok = run_ensemble(args)
    except (EnsembleError, SL.ScoringError) as exc:
        print(json.dumps({"error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return EXIT_INPUT
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if not ok:
        brief = {"format_valid": False, "issues": report.get("issues", [])[:10]}
        print(json.dumps(brief, ensure_ascii=False), file=sys.stderr)
        return EXIT_INVALID
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
