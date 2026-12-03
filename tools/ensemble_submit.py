#!/usr/bin/env python3
"""集成與提交檔 Dry-run 入口（PROJECT_PLAN.md §7.1）。12 個公開工具入口之一（P0）。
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
  權重須為有限正數，預設等權。輸出檔已存在即拒絕（不覆寫提交檔，§9.2）。
* ``dry-run``：只檢查一份提交檔（不集成），報告印出或寫到 ``--out``（已存在即拒絕，不會蓋掉被檢查的提交檔）。
兩個子指令共用的格式選項：
* ``--candidates PATH``（可重複）：R1 候選庫 CSV（``player_id`` 欄）。玩家的池別取 ``pub_``／``priv_`` 前綴；
  本機候選庫無前綴時以檔案的完整路徑區分池別。R1 未提供候選庫即不宣稱格式有效（官方：填錯池即無效提交）。
* ``--local-ids``：本機題目（``make-questions`` 的輸出）刻意不帶 ``pub_``／``priv_`` 前綴，也不分兩池。
  前綴缺失列為 ``known_local_issue``，其餘檢查須全過才算 ``format_valid_except_local_ids``；
  R1 另核對每題五名都出自同一個本機候選庫。**本機模式通過不代表可上傳**。
* ``--partial``：只檢查局部檔案（不要求 public／private 各 400 題）；正式提交不得使用。
驗證層級 **L1**：官方 Sample 2026-11-04 才發布，欄位順序與筆數只依教學 README 檢查（``docs/official_spec_audit.md`` §5）。
集成是工程能力，不是研究結論；是否採用由作者以 ``score_local compare`` 的同題配對比較決定。
**上傳防呆**（CR-20261018-01 A，W1-D08-01）。官方規則：11/04 11:00 起開放、每日至多 5 次、**以最後一次上傳計分**、
11/24 23:59:59 截止（``docs/evidence/official_site_2026-10-12.md``）。
* ``upload-check``：上傳前檢查，全部通過才退出碼 0：① ``--dry-run`` 是這份檔案（SHA-256）的正式 Dry-run 且通過
  （不得用 ``--local-ids``／``--partial``）；② 在上傳時段內；③ 今天（台灣時間）已記錄的上傳 < 5；④ 批准 ``approves`` 含
  ``official_upload``，且這個批准 ID 沒用過；⑤ 候選檔的本機分數不低於目前最後一次上傳那份，否則（含比不出高低）批准須另含
  ``replace_final_lower``。本機分數綁定這份提交檔：照 ``--ensemble-manifest``（產生它的 ``ensemble_manifest.json``；
  單一 Run 也用 ``ensemble`` 產生；它會記下各 Run 選模集預測的 SHA-256）以同一批 Run、權重與融合／解碼方式，
  在那些選模集預測上重建同一個集成並正式計分——
  R1＝validation、R2＝pilot（與 ``auto_tune`` 相同；R2 用 validation 比較等於拿 validation 做選擇，§3.6.6 第 4 點）。
  題目所屬切分由 ``questions_hash`` 對 ``data/splits/**/question_manifest.json``（另可 ``--questions-manifest``）查得，
  正解取同目錄的 ``answer_key.jsonl``；屬於其他切分、或 Manifest 與提交檔綁不起來即不通過。
  結果寫 ``upload_check_<時間>.json`` 與該命名空間 activity（``upload_check_passed``／``upload_check_blocked``）。
官方分數未取得記 ``null``）
  ``--score-for <submission_id>`` 補記平台回覆的 Public 分數（``official_score_recorded``，另追加一筆，不改舊事件）。
* ``upload-status``：唯讀——今天已用／剩餘、目前計分版本（最後一次上傳）、歷次 Public 分數、距截止時間。
上傳紀錄讀本機 ``exp/<命名空間>/`` 與 ``records/<命名空間>/``（另一台電腦收工匯出的副本），以 ``event_id`` 去重
（``score_local.namespace_events``，與 Holdout 防呆共用）；
只計 ``record-upload`` 記過的上傳。R1、R2 的每日 5 次各自計算
待核假設（官網未明文）：「每日」以台灣時間 00:00 切換。
用法：
    python tools/ensemble_submit.py ensemble --task R2 --input RUN_A --input RUN_B --input RUN_C --out-dir OUT \
        [--weight 1 --weight 1 --weight 2] [--decode expected_score] [--pred-name test_predictions.parquet] [--local-ids]
    python tools/ensemble_submit.py ensemble --task R1 --input RUN_A --input RUN_B --out-dir OUT \
        --candidates cand_pub.csv --candidates cand_priv.csv [--r1-method rrf]
    python tools/ensemble_submit.py dry-run --task R2 --submission submission_rank.csv [--local-ids] [--out report.json]
    python tools/ensemble_submit.py upload-check --mode R2 --submission OUT/submission_rank.csv --dry-run OUT/dry_run.json \
        --ensemble-manifest OUT/ensemble_manifest.json --approval APR-...
    python tools/ensemble_submit.py record-upload --mode R2 --submission OUT/submission_rank.csv \
        --check OUT/upload_check_<時間>.json --uploaded-at 2026-11-05T21:30:00+08:00
    python tools/ensemble_submit.py record-upload --mode R2 --score-for SUB-... --official-public-score 0.41 \
        --official-response-ref reply.png
    python tools/ensemble_submit.py upload-status --mode R2
退出碼：0 = 成功且格式有效（``--local-ids`` 時為「除本機題號外有效」）、``upload-check`` 全部通過；1 = 輸入錯誤；
3 = 格式無效、``upload-check`` 未通過（報告照常寫出）。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common.event_store import EventStore, new_event_id  # noqa: E402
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
                           "official_upload": "not_performed（上傳需使用者批准，§9.2）"}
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


# --- 上傳防呆（CR-20261018-01 A） --------------------------------------------
# 官方時程與次數：docs/evidence/official_site_2026-10-12.md。台灣不實施夏令時間，固定 UTC+8。
TW_TZ = timezone(timedelta(hours=8))
UPLOADS_PER_DAY = 5
UPLOAD_OPENS = datetime(2026, 11, 4, 11, 0, 0, tzinfo=TW_TZ)
UPLOAD_DEADLINE = datetime(2026, 11, 24, 23, 59, 59, tzinfo=TW_TZ)
# 候選比較只用各題的選模集，與 auto_tune.SELECTION_PARTITION 相同（測試核對兩者一致）。
SELECTION_PARTITION = {"R1": "validation", "R2": "pilot"}
APPROVE_UPLOAD, APPROVE_LOWER = "official_upload", "replace_final_lower"
UPLOAD_ACTION, SCORE_ACTION = "upload_recorded", "official_score_recorded"
CHECK_TOOL, DRY_RUN_TOOL = "ensemble_submit.upload-check", "ensemble_submit.dry-run"
SELECTION_PRED_NAME = "val_predictions.parquet"     # Run 目錄內「選模集」預測的預設檔名（W1 範本與 auto_tune 皆同）
FUTURE_SKEW = timedelta(minutes=5)       # 記錄的上傳時間最多比本機時鐘快這麼多
ASSUMPTIONS = (
    "「每日」以台灣時間 00:00 切換（官網未明文，11/04 平台開放後核對）",
    "R1、R2 各自計每日 5 次（兩題上傳不同檔案；若平台合計，須改為合計）",
    "只計 record-upload 記錄過的上傳；在平台上傳卻沒記錄的次數，本工具看不到",
)


def _utc_iso(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _parse_time(value: Any, what: str) -> datetime:
    """ISO 8601 → 帶時區的 datetime。沒有時區就拒絕：同一個鐘點在台灣與 UTC 差 8 小時，足以算錯日期。"""
    try:
        dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError as exc:
        raise EnsembleError(f"{what} 不是 ISO 8601 時間：{value!r}") from exc
    if dt.tzinfo is None:
        raise EnsembleError(f"{what} 必須帶時區（例：2026-11-05T21:30:00+08:00）：{value!r}")
    return dt


def _tw_date(dt: datetime) -> str:
    return dt.astimezone(TW_TZ).date().isoformat()


def recorded_uploads(root: Path, mode: str) -> list[dict[str, Any]]:
    """已記錄的上傳，依上傳時間排序（同一時間依記錄時間）；最後一筆就是目前計分的版本。"""
    ups = [e for e in SL.namespace_events(root, mode, "submissions") if e.get("action") == UPLOAD_ACTION]
    return sorted(ups, key=lambda e: (_parse_time(e.get("uploaded_at"), f"{e.get('event_id')} 的 uploaded_at"),
                                      str(e.get("timestamp"))))


def _uploads_on(ups: list[dict[str, Any]], date_tw: str) -> list[dict[str, Any]]:
    return [u for u in ups if _tw_date(_parse_time(u.get("uploaded_at"), "uploaded_at")) == date_tw]


def question_partitions(root: Path, extra: list[str]) -> dict[str, dict[str, Any]]:
    """``questions_hash`` → 出題 Manifest 的任務與切分。掃 ``data/splits/**/question_manifest.json``，另加 ``extra``。"""
    paths = sorted((root / "data" / "splits").glob("**/question_manifest.json")) + [Path(p) for p in extra]
    out: dict[str, dict[str, Any]] = {}
    for p in paths:
        try:
            m = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise EnsembleError(f"無法讀取出題 Manifest {p}：{exc}") from exc
        qh = m.get("questions_hash") if isinstance(m, dict) else None
        if not isinstance(qh, str) or not qh:
            continue
        info = {"task": m.get("task"), "partition": m.get("partition"), "manifest": str(p),
                "n_questions": m.get("n_questions_built")}
        prior = out.get(qh)
        if prior and (prior["task"], prior["partition"]) != (info["task"], info["partition"]):
            raise EnsembleError(f"questions_hash {qh} 同時出現在 {prior['manifest']}（{prior['partition']}）"
                                f"與 {p}（{info['partition']}）")
        out[qh] = info
    return out


def pipeline_evidence(task: str, ensemble_manifest: Path | None, submission_sha: str, root: Path,
                      manifests: list[str]) -> dict[str, Any]:
    """候選檔的本機分數：照提交檔的 ``ensemble_manifest.json``，以**同一批 Run、權重與融合／解碼方式**，
    在各 Run 的選模集預測（``ensemble`` 當時記下的檔案）上重建同一個集成，再用選模集正解正式計分。

    * **綁定**（``bound``）：Manifest 記錄的輸出 SHA-256 必須等於這份提交檔；每個輸入的測試預測檔與選模集預測檔的
      SHA-256 也必須仍與 Manifest 相同——產生提交檔之後 Run 若被接續或重新評估，選模集預測就不再對應這份提交檔。
      綁不起來是錯誤，不只是「比不出高低」。
    * 剩餘限制：Run 目錄的預測檔沒有記錄是哪個 Checkpoint 產生的；``ensemble`` 之前同一個 Run 的測試與選模集預測
      是否出自同一個模型版本，是作者管線的責任（``docs/experiment_protocol.md`` §7）。
    * 比較的是**集成本身**的分數，不是成員分數的平均（兩者在 R1 名次融合與 R2 分布融合／解碼下都可能不同）。
    * 比不出高低（``comparable`` 為 False）：沒有 Manifest（提交檔不是 ``ensemble`` 產生的；單一 Run 也可用它產生）、
      輸入是預測檔而非 Run 目錄、Run 沒有選模集預測、找不到選模集的出題 Manifest 或正解、題目與正解不完全一致。
      ``scored_set_hash`` 記錄實際計分的題目集。
    """
    out: dict[str, Any] = {"ensemble_manifest": str(ensemble_manifest) if ensemble_manifest else None, "task": task,
                           "selection_partition": SELECTION_PARTITION[task],
                           "metric_version": SL.METRIC_VERSION, "run_ids": [], "questions_hash": None, "partition": None,
                           "n_questions": None, "scored_set_hash": None, "score": None, "bound": None,
                           "wrong_partition": False, "issues": [], "binding_errors": []}
    issues, binding = out["issues"], out["binding_errors"]

    def done() -> dict[str, Any]:
        out["comparable"] = not issues and not binding and not out["wrong_partition"]
        return out

    if ensemble_manifest is None:
        issues.append("沒有 --ensemble-manifest：提交檔不是由 ensemble_submit ensemble 產生（單一 Run 也可用它產生），"
                      "取不到同一管線在選模集上的分數")
        return done()
    try:
        man = json.loads(ensemble_manifest.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise EnsembleError(f"無法讀取 {ensemble_manifest}：{exc}") from exc
    if not isinstance(man, dict) or man.get("tool") != "ensemble_submit.ensemble":
        raise EnsembleError(f"{ensemble_manifest} 不是 ensemble_submit ensemble 的 Manifest")
    if man.get("task") != task:
        raise EnsembleError(f"{ensemble_manifest} 是 {man.get('task')} 的集成，不是 {task}")
    inputs = man.get("inputs") or []
    out["run_ids"] = [i.get("run_id") for i in inputs]
    if (man.get("output") or {}).get("sha256") != submission_sha:
        binding.append("ensemble_manifest 記錄的輸出不是這份提交檔（SHA-256 不同）")
    for i in inputs:
        pf = Path(str(i.get("pred_file")))
        if not pf.is_file() or SL.file_sha256(pf) != i.get("sha256"):
            binding.append(f"{i.get('input')} 的測試預測檔已不存在或內容已變（與 Manifest 的 SHA-256 不同）")
        sel = i.get("selection_pred_file")
        if i.get("selection_sha256") and (not Path(str(sel)).is_file() or SL.file_sha256(sel) != i["selection_sha256"]):
            binding.append(f"{i.get('input')} 的選模集預測在產生提交檔之後已變（Run 被接續或重新評估？）")
    out["bound"] = not binding
    if binding:
        return done()
    files = [i.get("input") for i in inputs if i.get("kind") != "run_dir"]
    if files:
        issues.append(f"集成輸入有預測檔而非 Run 目錄（{files[:3]}），取不到它們在選模集上的預測")
        return done()
    unrecorded = [i.get("input") for i in inputs if not i.get("selection_sha256")]
    if unrecorded:
        issues.append(f"ensemble 當時沒有記下 {unrecorded[:3]} 的選模集預測（檔案不存在或舊版 Manifest），"
                      "無法確認它對應這份提交檔")
        return done()
    out["selection_pred_files"] = [i["selection_pred_file"] for i in inputs]
    method = man.get("method") or {}
    try:
        infos = []
        for i in inputs:
            sel = Path(i["selection_pred_file"])
            if sel.parent.resolve() != Path(str(i["input"])).resolve():
                raise EnsembleError(f"{sel} 不在 Run 目錄 {i['input']} 內")
            infos.append(load_input(str(i["input"]), sel.name))
        ens = build_ensemble(task, infos, [float(i["normalized_weight"]) for i in inputs],
                             decode=method.get("decode", "argmax"), r1_method=method.get("r1_method", "exp"))
    except (EnsembleError, KeyError, TypeError, ValueError) as exc:
        issues.append(f"無法在選模集預測上重建同一個集成：{exc}")
        return done()
    qh = ens["questions_hash"]
    out["questions_hash"] = qh
    info = question_partitions(root, manifests).get(qh) if qh else None
    if info and info["task"] not in (None, task):
        raise EnsembleError(f"題目集 {qh} 是 {info['task']} 的題目，不能用於 {task}")
    if not qh:
        issues.append("選模集預測的 Run 沒有一致的 questions_hash，無法確認是選模集")
        return done()
    if info is None:
        issues.append(f"找不到 questions_hash {qh} 的出題 Manifest（可用 --questions-manifest 指定），無法確認是選模集")
        return done()
    out["partition"] = info["partition"]
    out["wrong_partition"] = info["partition"] != SELECTION_PARTITION[task]
    if out["wrong_partition"]:
        return done()      # 不讀它的正解、不計分：算出分數本身就是一次未經批准的評估（例如 Holdout、R2 的 validation）
    truth_path = Path(info["manifest"]).parent / "answer_key.jsonl"
    try:
        truth = SL.load_truth(truth_path, task) if truth_path.is_file() else None
        if truth is None:
            issues.append(f"找不到選模集正解 {truth_path}（不進 Git；依 docs/validation_protocol.md 重建）")
            return done()
        # 非 strict：本機選模集沒有官方候選庫可查（strict 的 R1 會要求），題目不一致與結構違規改由 violations 判定。
        rep = (SL.score_r2(ens["rows"], truth) if task == "R2" else SL.score_r1(ens["rows"], truth)).as_dict()
    except SL.ScoringError as exc:
        issues.append(f"選模集上的集成預測無法計分：{exc}")
        return done()
    if rep["violations"]:
        issues.append(f"選模集上的集成預測與正解不一致（{len(rep['violations'])} 項）：{rep['violations'][:3]}")
        return done()
    expected = info.get("n_questions")
    if not isinstance(expected, int) or isinstance(expected, bool):
        issues.append(f"出題 Manifest {info['manifest']} 沒有題數（n_questions_built），無法確認計分涵蓋整個選模集")
    elif rep["n_questions"] != expected:
        issues.append(f"正解有 {rep['n_questions']} 題，出題 Manifest 記 {expected} 題：只涵蓋部分題目的分數不可比較")
    qids = sorted(q["question_id"] for q in rep["per_question"])
    out.update(n_questions=rep["n_questions"], score=rep["score"],
               scored_set_hash=hashlib.sha256("\n".join(qids).encode("utf-8")).hexdigest())
    return done()


def compare_to_final(cand: dict[str, Any], final: dict[str, Any] | None) -> dict[str, Any]:
    """候選檔 vs 目前最後一次上傳。比不出高低（尺、題目集、實際計分題目不同或缺分數）一律視為較低。"""
    if final is None:
        return {"current_final": None, "comparable": None, "lower": False, "reason": "尚無上傳紀錄（第一次上傳）"}
    fe = final.get("local_evidence") or {}
    same = (cand["comparable"] and fe.get("comparable") is True and isinstance(fe.get("score"), (int, float))
            and isinstance(cand["score"], (int, float))
            and (fe.get("metric_version"), fe.get("questions_hash"), fe.get("scored_set_hash"))
            == (cand["metric_version"], cand["questions_hash"], cand["scored_set_hash"]))
    out = {"current_final": final.get("submission_id"), "current_final_sha256": final.get("sha256"),
           "candidate_score": cand["score"], "final_score": fe.get("score"), "comparable": bool(same)}
    if not same:
        out.update(lower=True, reason="比不出高低（尺、題目集、實際計分題目或選模集不同，或缺分數）：一律視為較低")
    elif cand["score"] < fe["score"]:
        out.update(lower=True, reason=f"本機分數 {cand['score']:.6f} 低於目前最後一版的 {fe['score']:.6f}")
    else:
        out.update(lower=False, reason=f"本機分數 {cand['score']:.6f} 不低於目前最後一版的 {fe['score']:.6f}")
    return out


def _window(now: datetime) -> str:
    return "not_open" if now < UPLOAD_OPENS else "closed" if now > UPLOAD_DEADLINE else "open"


def _pending_checks(root: Path, mode: str, ups: list[dict[str, Any]], date_tw: str) -> list[str]:
    """今天通過、卻還沒有 record-upload 的檢查：若其實已上傳，剩餘次數會算多。"""
    done = {u.get("check_id") for u in ups}
    return [str(e.get("check_id")) for e in SL.namespace_events(root, mode, "activity")
            if e.get("action") == "upload_check_passed" and e.get("check_id") not in done
            and e.get("timestamp") and _tw_date(_parse_time(e["timestamp"], "timestamp")) == date_tw]


def upload_check(root: Path, mode: str, submission: Path, dry_run_path: Path, ensemble_manifest: Path | None,
                 approval_id: str, *, manifests: list[str] = (), now: datetime | None = None) -> dict[str, Any]:
    """上傳前檢查（不上傳）。回傳報告；``passed`` 為 False 時 ``failures`` 列出全部原因。"""
    now = now or datetime.now(timezone.utc)
    if not submission.is_file():
        raise EnsembleError(f"找不到提交檔：{submission}")
    sha = SL.file_sha256(submission)
    failures: list[str] = []
    warnings: list[str] = []
    try:
        dry = json.loads(dry_run_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise EnsembleError(f"無法讀取 Dry-run 報告 {dry_run_path}：{exc}") from exc
    if not isinstance(dry, dict) or dry.get("tool") != DRY_RUN_TOOL:
        failures.append(f"{dry_run_path} 不是 ensemble_submit dry-run 的報告")
    else:
        if dry.get("task") != mode:
            failures.append(f"Dry-run 檢查的是 {dry.get('task')}，不是 {mode}")
        if dry.get("sha256") != sha:
            failures.append("Dry-run 檢查的不是這份檔案（SHA-256 不同）")
        if dry.get("local_ids") or dry.get("partial"):
            failures.append("Dry-run 用了 --local-ids 或 --partial，不是正式提交的格式檢查")
        if dry.get("exit_ok") is not True:
            failures.append("Dry-run 未通過（格式無效）")
    if submission.name != OFFICIAL_NAMES[mode]:
        warnings.append(f"檔名 {submission.name} 不是官方檔名 {OFFICIAL_NAMES[mode]}")

    window = _window(now)
    if window == "not_open":
        failures.append(f"官方上傳尚未開放（{UPLOAD_OPENS.isoformat()} 起）")
    elif window == "closed":
        failures.append(f"已過上傳截止（{UPLOAD_DEADLINE.isoformat()}）")

    ups = recorded_uploads(root, mode)
    today = _tw_date(now)
    used = len(_uploads_on(ups, today))
    if used >= UPLOADS_PER_DAY:
        failures.append(f"今天（台灣時間 {today}）已記錄 {used} 次上傳，達每日上限 {UPLOADS_PER_DAY}")
    pending = _pending_checks(root, mode, ups, today)
    if pending:
        warnings.append(f"今天有 {len(pending)} 次通過的檢查還沒有 record-upload：若已在平台上傳，請先記錄，否則剩餘次數會算多")

    cand = pipeline_evidence(mode, ensemble_manifest, sha, root, list(manifests))
    if cand["binding_errors"]:
        failures.append("本機證據與這份提交檔綁不起來：" + "；".join(cand["binding_errors"]))
    if cand["wrong_partition"]:
        failures.append(f"本機證據的題目屬於 {cand['partition']}；{mode} 的候選比較只能用 "
                        f"{SELECTION_PARTITION[mode]}（企劃 §3.6.6 第 4 點、§4.2）")
    final = ups[-1] if ups else None
    comparison = compare_to_final(cand, final)
    if final and final.get("sha256") == sha:
        warnings.append("這份檔案與目前最後一次上傳相同：上傳不會改變計分版本，只會用掉一次額度")

    kinds = SL.approval_kinds(root, mode, approval_id)
    if kinds is None:
        failures.append(f"{approval_id} 不是 {mode} 命名空間的使用者批准（本機 activity 找不到 human_approval_granted）")
    else:
        if APPROVE_UPLOAD not in kinds:
            failures.append(f"{approval_id} 的 approves 不含 {APPROVE_UPLOAD}")
        if comparison["lower"] and APPROVE_LOWER not in kinds:
            failures.append(f"{comparison['reason']}；以最後一次上傳計分，批准須另含 {APPROVE_LOWER}")
    reused = [u.get("submission_id") for u in ups if u.get("approval_id") == approval_id]
    if reused:
        failures.append(f"{approval_id} 已用於上傳 {reused[0]}；每次上傳須各自批准")

    return {"tool": CHECK_TOOL, "ensemble_version": ENSEMBLE_VERSION, "check_id": new_event_id("UCK"),
            "checked_at": _utc_iso(now), "checked_at_tw": now.astimezone(TW_TZ).isoformat(timespec="seconds"),
            "task": mode, "submission": str(submission), "file_name": submission.name, "sha256": sha,
            "dry_run": str(dry_run_path), "approval_id": approval_id,
            "window": {"state": window, "opens": UPLOAD_OPENS.isoformat(), "deadline": UPLOAD_DEADLINE.isoformat()},
            "quota": {"date_tw": today, "used": used, "limit": UPLOADS_PER_DAY, "pending_checks": pending},
            "local_evidence": cand, "comparison": comparison, "failures": failures, "warnings": warnings,
            "passed": not failures, "assumptions": list(ASSUMPTIONS),
            "official_upload": "not_performed（本工具永不上傳；通過後由使用者在平台手動上傳，再 record-upload）"}


def _check_official_score(score: float | None, ref: str | None) -> None:
    if score is not None and (not math.isfinite(score) or not 0.0 <= score <= 1.0):
        raise EnsembleError(f"官方 Public 分數必須介於 0 與 1：{score}")
    if score is not None and not ref:
        raise EnsembleError("記錄官方分數須附 --official-response-ref（平台回覆的截圖或原文）")
    if ref and not Path(ref).is_file():
        raise EnsembleError(f"找不到平台回覆檔：{ref}")


def record_upload(root: Path, mode: str, submission: Path, check_path: Path, uploaded_at: str, *,
                  public_score: float | None = None, response_ref: str | None = None, note: str | None = None,
                  now: datetime | None = None) -> dict[str, Any]:
    """
    檢查只對它當時比較的「目前最後一版」有效：之後若已記錄了別的上傳，就必須重新檢查，
    否則兩份候選檔各自對同一個舊版通過，就能不經 ``replace_final_lower`` 降級。
    """
    now = now or datetime.now(timezone.utc)
    try:
        check = json.loads(check_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise EnsembleError(f"無法讀取檢查報告 {check_path}：{exc}") from exc
    if not isinstance(check, dict) or check.get("tool") != CHECK_TOOL:
        raise EnsembleError(f"{check_path} 不是 upload-check 的報告")
    if check.get("task") != mode:
        raise EnsembleError(f"檢查報告是 {check.get('task')} 的，不是 {mode}")
    if check.get("passed") is not True:
        raise EnsembleError("這份檢查沒有通過，不能據此記錄上傳")
    if not submission.is_file():
        raise EnsembleError(f"找不到提交檔：{submission}")
    sha = SL.file_sha256(submission)
    if sha != check.get("sha256"):
        raise EnsembleError("這份檔案不是通過檢查的那份（SHA-256 不同）")
    ts = _parse_time(uploaded_at, "--uploaded-at")
    checked = _parse_time(check.get("checked_at"), "檢查報告的 checked_at")
    if ts < checked:
        raise EnsembleError(f"上傳時間 {ts.isoformat()} 早於檢查時間 {checked.isoformat()}")
    if ts > now + FUTURE_SKEW:
        raise EnsembleError(f"上傳時間 {ts.isoformat()} 在未來")
    if _tw_date(ts) != _tw_date(checked):
        raise EnsembleError(f"檢查的額度是台灣時間 {_tw_date(checked)} 的，上傳在 {_tw_date(ts)}：請重新 upload-check")
    if _window(ts) != "open":
        raise EnsembleError(f"上傳時間 {ts.isoformat()} 不在官方上傳時段內")
    ups = recorded_uploads(root, mode)
    for u in ups:
        if u.get("check_id") == check.get("check_id"):
            raise EnsembleError(f"這次檢查已記錄過上傳 {u.get('submission_id')}")
        if u.get("approval_id") == check.get("approval_id"):
            raise EnsembleError(f"{check.get('approval_id')} 已用於上傳 {u.get('submission_id')}")
    compared = (check.get("comparison") or {}).get("current_final")
    final_now = ups[-1].get("submission_id") if ups else None
    if final_now != compared:
        raise EnsembleError(f"目前最後一次上傳已是 {final_now}，檢查時比較的是 {compared}：請重新 upload-check"
                            "（若平台上其實先上傳了這份，請依上傳順序記錄）")
    same_day = len(_uploads_on(ups, _tw_date(ts)))
    if same_day >= UPLOADS_PER_DAY:
        raise EnsembleError(f"台灣時間 {_tw_date(ts)} 已記錄 {same_day} 次上傳，達每日上限")
    _check_official_score(public_score, response_ref)
    ev = check.get("local_evidence") or {}
    sid = new_event_id("SUB")
    event = {"event_id": sid, "submission_id": sid, "actor": "claude", "uploaded_by": "user", "mode": mode,
             "action": UPLOAD_ACTION, "task": mode, "file_name": submission.name, "sha256": sha,
             "uploaded_at": _utc_iso(ts), "uploaded_at_tw": ts.astimezone(TW_TZ).isoformat(timespec="seconds"),
             "upload_index_on_day": same_day + 1, "approval_id": check.get("approval_id"),
             "check_id": check.get("check_id"), "check_ref": str(check_path),
             "local_evidence": {k: ev.get(k) for k in ("ensemble_manifest", "run_ids", "selection_pred_files",
                                                       "metric_version", "questions_hash", "partition", "n_questions",
                                                       "scored_set_hash", "score", "comparable")},
             "official_public_score": public_score, "official_response_ref": response_ref, "note": note}
    if public_score is not None:
        event["evidence_level"] = "Official"
    res = EventStore(mode, project_root=root).append("submissions", event)
    return {"tool": "ensemble_submit.record-upload", "status": res.status, **event}


def record_score(root: Path, mode: str, submission_id: str, public_score: float, response_ref: str, *,
                 correction: str | None = None) -> dict[str, Any]:
    """補記平台回覆的 Public 分數（另追加一筆；已有分數時須附更正原因）。"""
    if not any(u.get("submission_id") == submission_id for u in recorded_uploads(root, mode)):
        raise EnsembleError(f"{mode} 沒有上傳紀錄 {submission_id}")
    _check_official_score(public_score, response_ref)
    events = SL.namespace_events(root, mode, "submissions")
    has_score = any(e.get("submission_id") == submission_id and e.get("official_public_score") is not None
                    for e in events if e.get("action") in (UPLOAD_ACTION, SCORE_ACTION))
    if has_score and not correction:
        raise EnsembleError(f"{submission_id} 已記錄官方分數；要更正請加 --correction 說明原因")
    event = {"event_id": new_event_id("SUB"), "actor": "claude", "mode": mode, "action": SCORE_ACTION,
             "submission_id": submission_id, "official_public_score": public_score,
             "official_response_ref": response_ref, "correction": correction, "evidence_level": "Official"}
    res = EventStore(mode, project_root=root).append("submissions", event)
    return {"tool": "ensemble_submit.record-upload", "status": res.status, **event}


def upload_status(root: Path, mode: str, *, now: datetime | None = None) -> dict[str, Any]:
    """唯讀：今天已用／剩餘、目前計分版本、歷次 Public 分數、距截止時間。"""
    now = now or datetime.now(timezone.utc)
    ups = recorded_uploads(root, mode)
    scores: dict[str, Any] = {u["submission_id"]: u.get("official_public_score") for u in ups}
    for e in sorted(SL.namespace_events(root, mode, "submissions"), key=lambda e: str(e.get("timestamp"))):
        if e.get("action") == SCORE_ACTION and e.get("submission_id") in scores:
            scores[e["submission_id"]] = e.get("official_public_score")
    history = [{"submission_id": u["submission_id"], "uploaded_at_tw": u.get("uploaded_at_tw"),
                "file_name": u.get("file_name"), "sha256": u.get("sha256"),
                "local_score": (u.get("local_evidence") or {}).get("score"),
                "official_public_score": scores[u["submission_id"]]} for u in ups]
    today = _tw_date(now)
    used = len(_uploads_on(ups, today))
    window = _window(now)
    left = UPLOAD_DEADLINE - now
    scored = [h for h in history if isinstance(h["official_public_score"], (int, float))]
    return {"tool": "ensemble_submit.upload-status", "task": mode, "now_tw": now.astimezone(TW_TZ).isoformat(timespec="seconds"),
            "window": window, "opens": UPLOAD_OPENS.isoformat(), "deadline": UPLOAD_DEADLINE.isoformat(),
            "time_to_deadline": (f"{left.days} 天 {left.seconds // 3600} 小時" if left.total_seconds() > 0 else "已截止"),
            "today_tw": today, "uploads_today": used,
            "remaining_today": max(0, UPLOADS_PER_DAY - used) if window == "open" else 0,
            "pending_checks_today": _pending_checks(root, mode, ups, today),
            "current_final": history[-1] if history else None,
            "best_public": max(scored, key=lambda h: h["official_public_score"]) if scored else None,
            "history": history, "assumptions": list(ASSUMPTIONS),
            "note": "最終分數取最後一次上傳（current_final），不是 best_public"}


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
    """Run 目錄輸入：記下此刻選模集預測的路徑與 SHA-256，upload-check 據此確認之後沒被重新評估換掉。"""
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
        "note": "集成是工程能力，不是研究結論；是否採用由作者以 score_local compare 判斷。格式檢查只到 L1（官方 Sample 11/04 發布）。"
                "未上傳、未寫 submissions.jsonl",
    }
    _write_json(out_dir / "ensemble_manifest.json", manifest)
    return manifest, dry["exit_ok"]


def run_upload_check(args: argparse.Namespace) -> tuple[dict[str, Any], bool]:
    root = Path(args.project_root).resolve()
    sub = Path(args.submission)
    rep = upload_check(root, args.mode, sub, Path(args.dry_run),
                       Path(args.ensemble_manifest) if args.ensemble_manifest else None, args.approval,
                       manifests=args.questions_manifest)
    out = Path(args.out) if args.out else \
        sub.parent / f"upload_check_{rep['checked_at'].replace(':', '').replace('-', '').replace('.', '')}.json"
    if out.exists():
        raise EnsembleError(f"{out} 已存在，不覆寫")
    _write_json(out, rep, exclusive=True)
    rep["report"] = str(out)
    EventStore(args.mode, project_root=root).log_activity(
        "upload_check_passed" if rep["passed"] else "upload_check_blocked", check_id=rep["check_id"],
        sha256=rep["sha256"], approval_id=args.approval, evidence_level="L1", evidence_ref=str(out),
        summary=("通過，可由使用者手動上傳" if rep["passed"] else "未通過：" + "；".join(rep["failures"]))[:500])
    return rep, rep["passed"]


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
                   help="Run 目錄內選模集（R1＝validation、R2＝pilot）預測的檔名；其 SHA-256 記入 Manifest 供 upload-check 綁定")
    p.add_argument("--out-dir", required=True)

    p = sub.add_parser("dry-run", help="只檢查一份提交檔的格式")
    fmt_opts(p)
    p.add_argument("--submission", required=True)
    p.add_argument("--out", help="報告寫到此檔（預設只印出）")

    def ns_opts(p: argparse.ArgumentParser) -> None:
        p.add_argument("--mode", required=True, choices=["R1", "R2"], help="提交紀錄所屬命名空間（R1＝exp/t1、R2＝exp/t2）")
        p.add_argument("--project-root", default=str(PROJECT_ROOT), help="讀寫紀錄的專案根目錄（測試用）")

    p = sub.add_parser("upload-check", help="上傳前檢查 Dry-run、時段、每日額度、本機分數與批准（不上傳）")
    ns_opts(p)
    p.add_argument("--submission", required=True)
    p.add_argument("--dry-run", required=True, help="這份檔案的 dry-run 報告（ensemble 的 dry_run.json 或 dry-run --out）")
    p.add_argument("--ensemble-manifest", help="產生這份提交檔的 ensemble_manifest.json；沒有時本機分數比不出高低")
    p.add_argument("--questions-manifest", action="append", default=[],
                   help="data/splits 以外的出題 Manifest，用來查 questions_hash 所屬切分")
    p.add_argument("--approval", required=True, help="批准 ID：approves 含 official_upload（較低時另含 replace_final_lower）")
    p.add_argument("--out", help="檢查報告路徑（預設提交檔旁的 upload_check_<時間>.json）")

    p = sub.add_parser("record-upload", help="使用者在平台上傳後記錄到 submissions.jsonl；--score-for 補記官方分數")
    ns_opts(p)
    p.add_argument("--submission")
    p.add_argument("--check", help="通過的 upload-check 報告")
    p.add_argument("--uploaded-at", help="平台顯示的上傳時間，ISO 8601 且帶時區")
    p.add_argument("--score-for", metavar="SUBMISSION_ID", help="只補記這筆上傳的官方分數")
    p.add_argument("--official-public-score", type=float)
    p.add_argument("--official-response-ref", help="平台回覆的截圖或原文檔")
    p.add_argument("--correction", help="已有分數時的更正原因")
    p.add_argument("--note")

    p = sub.add_parser("upload-status", help="唯讀：今日額度、目前計分版本、歷次 Public 分數")
    ns_opts(p)

    args = ap.parse_args(argv)
    try:
        if args.cmd == "ensemble":
            report, ok = run_ensemble(args)
        elif args.cmd == "upload-check":
            report, ok = run_upload_check(args)
        elif args.cmd == "record-upload":
            root = Path(args.project_root).resolve()
            if args.score_for:
                if args.submission or args.check or args.uploaded_at:
                    raise EnsembleError("--score-for 只補記分數，不可同時給 --submission／--check／--uploaded-at")
                if args.official_public_score is None:
                    raise EnsembleError("--score-for 需要 --official-public-score")
                report = record_score(root, args.mode, args.score_for, args.official_public_score,
                                      args.official_response_ref, correction=args.correction)
            else:
                if not (args.submission and args.check and args.uploaded_at):
                    raise EnsembleError("記錄上傳需要 --submission、--check、--uploaded-at（補記分數改用 --score-for）")
                report = record_upload(root, args.mode, Path(args.submission), Path(args.check), args.uploaded_at,
                                       public_score=args.official_public_score,
                                       response_ref=args.official_response_ref, note=args.note)
            ok = True
        elif args.cmd == "upload-status":
            report, ok = upload_status(Path(args.project_root).resolve(), args.mode), True
        else:
            if args.out and Path(args.out).exists():
                same = Path(args.out).resolve() == Path(args.submission).resolve()
                raise EnsembleError(f"--out {args.out} 已存在，不覆寫" + ("（它就是被檢查的提交檔）" if same else ""))
            pools = load_candidate_pools(args.candidates) if args.candidates else None
            try:
                report = dry_run(args.task, Path(args.submission), candidate_pools=pools, local_ids=args.local_ids,
                                 partial=args.partial, expect_rows=args.expect_rows)
            except SL.ScoringError as exc:
                raise EnsembleError(str(exc)) from exc
            ok = report["exit_ok"]
            if args.out:
                _write_json(Path(args.out), report, exclusive=True)
    except (EnsembleError, SL.ScoringError) as exc:
        print(json.dumps({"error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return EXIT_INPUT
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if not ok:
        brief = ({"passed": False, "failures": report["failures"]} if args.cmd == "upload-check"
                 else {"format_valid": False, "issues": report.get("issues", [])[:10]})
        print(json.dumps(brief, ensure_ascii=False), file=sys.stderr)
        return EXIT_INVALID
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
