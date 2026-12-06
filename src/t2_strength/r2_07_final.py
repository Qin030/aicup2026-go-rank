"""官方測試題的格式轉換，以及管線設定、讓子數與 HumanSL 表格的讀取工具。

``prepare-test`` 讀取官方測試 CSV（``question_id``、``num_games``、``sgf_1``…``sgf_20``、
``color_1``…``color_20``），核對欄位與題號後寫出 ``questions.csv`` 與 ``question_manifest.json``。
輸出目錄的 ``partition`` 為 ``test``，不含答案；輸出檔已存在或格式不符時拒絕執行。
其他函式供程式匯入，用來核對設定、題目 Manifest、棋譜 HD 與 HumanSL 抽取表。

用法：
    python -m src.t2_strength.r2_07_final prepare-test --config configs/experiments/R2-07-final.yaml \
        --csv rank_prediction_test_public.csv --csv rank_prediction_test_private.csv --out-dir <題目目錄>"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from src.common.event_store import utc_now
from src.t2_strength import r2_00_baseline as B
from src.t2_strength import r2_04_decode as D
from src.t2_strength import r2_07_ensemble as E
from src.t2_strength import r2_08_calibration as C
from src.t2_strength import r2_11_humansl as H
from src.t2_strength import r2_11_trainfit as T
from src.t2_strength import r2_offline_decode as O
from src.t2_strength.minimal_baseline import BaselineError
from tools import score_local
from tools.dataset_audit import AuditInputError, data_hash, file_sha256, resolve_inputs

AGGREGATES = ("board_mean", "game_mean")
_NAME = re.compile(r"[A-Za-z][A-Za-z0-9_]{0,31}")
FINAL_KEYS = {"se_models", "r2_00_seeds", "hsl", "hsl_opponent", "trainfit", "pipelines", "control", "data", "gauss", "metric_version", "decision", "note"}
FINAL_OPTIONAL = {"note", "hsl_opponent", "trainfit"}
TRAINFIT_SOURCES = ("j_lr", "set_model")                         # 管線開關，順序即融合時附加的順序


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
            raise R2FinalError(f"final.pipelines.{name} 的 se 是空的：只能是只用 R2-00 的對照管線（r2_00: true、hsl: false）")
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


# --- 題目讀取 ---------------------------------------------------------------

def _questions_meta(qdir: Path, split_manifest: dict[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    rows, qm = H.question_rows(qdir)
    if qm.get("split_hash") != split_manifest.get("split_hash"):
        raise R2FinalError("題目與切分的 split_hash 不同")
    return rows, qm


# --- 讓子數與 HumanSL 逐局表 -------------------------------------------------


_HD = re.compile(r"^\s*\(\s*;[^;]*?HD\[(\d+)\]")


def _hd_of(sgf: str) -> int:
    """棋譜 Root 的讓子數；沒有 HD 就拒絕（不默默當 0，否則 v1.0 題目會被當成全部不讓子）。"""
    m = _HD.match(sgf)
    if not m:
        raise R2FinalError("管線用到讓子數（hd: true），但棋譜 Root 沒有 HD[n]；題目須出自官方 v1.1 格式")
    return int(m.group(1))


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
    ``side`` 是 ``own`` 或 ``opponent``：抽取 Run 記錄的 ``target_side`` 必須相同；兩邊每局手數必須相同。
    回傳 (Calibration, 目標, {profiles, positions_per_game})。"""
    hs = fin["hsl"] if side == "own" else {**fin["hsl"], **fin["hsl_opponent"]}
    hc, hc_man = H._hsl(hs["calibration"], "calibration", split_manifest, qm)
    if hsl_tgt_run is None:
        raise R2FinalError(f"管線用到 HumanSL（{side}），需要 --target-hsl 或 --target-hsl-opponent（目標題目的抽取 Run）")
    tman = json.loads((hsl_tgt_run / "run_manifest.json").read_text(encoding="utf-8"))
    if tman.get("questions_hash") != qm.get("questions_hash") or tman.get("profiles") != hc_man["profiles"]:
        raise R2FinalError("目標題目的 HumanSL 抽取 Run 與題目或 Calibration 抽取的 profiles 不同")
    try:                                                    # 手數不同時平均 log 機率的尺度不同，擬合與套用對不起來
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


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="官方測試題 CSV 轉成題目目錄")
    sub = ap.add_subparsers(dest="cmd", required=True)
    pt = sub.add_parser("prepare-test")
    pt.add_argument("--config", required=True)
    pt.add_argument("--csv", required=True, action="append", help="官方測試題 CSV；Public、Private 各給一次")
    pt.add_argument("--out-dir", required=True)
    args = ap.parse_args(argv)
    try:
        result = prepare_test(args)
    except (R2FinalError, E.R2EnsembleError, C.R2CalibrationError, O.R2OfflineError, H.R2HumanSLError, T.R2TrainFitError, D.R2DecodeError,
            B.R2BaselineError, BaselineError, AuditInputError) as exc:
        print(json.dumps({"error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
