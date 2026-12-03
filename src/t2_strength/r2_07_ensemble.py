"""R2-07/step-01：SE 式分數與 R2-00 的合併判級（R2-TODO-07；R2-07、R2-08）。PROJECT_PLAN.md §3.6.4 E04、E06。

兩個模型看的東西不同：SE（RUN-R2-04-train-02）在局數少的題目較好，R2-00＋R2-08 在 15～20 局較好（RUN-R2-04-decode-03）。
本模組在 Pilot 上比較 gate 事先列出的候選：

* ``se_anchor``（對照）：SE 題目分數（全部盤面平均）取最近的每級錨點——重現 RUN-R2-04-decode-03 的 anchor_nearest。
* ``r2_00_<ck>``：R2-00 的 Checkpoint ``ck``（best／last）單獨，R2-08 最佳判級 ``temp_bias/sum_logprob/expected_score``。
* ``loglinear_<ck>``：十級對數機率的對數線性合併 ``softmax(a·log p_R2-00 + b·log p_SE)``，期望分數判級。
  ``p_R2-00``＝上一項的題目後驗；``p_SE``＝SE 題目分數在每級常態分布（平均依等級、變異數依等級與局數 N）下的均勻先驗後驗。

擬合只用 Calibration：R2-00 的溫度與每級偏差在 Calibration **切分**全部棋局估（同 R2-08）；SE 錨點在 Calibration 切分全部盤面估；
SE 常態分布與合併係數 ``(a, b)`` 在 Calibration **題目**上估（各級等權 NLL，LBFGS，固定起點 (1, 1)）。選擇只用 Pilot。
R2-00 的 Checkpoint 必須是 R2-00 Manifest 記錄的 best／last（核對 SHA-256）；SE 分數來源核對模型 SHA-256、切分與兩份題目。

紀律：結果只寫進本次 Run 目錄（不覆寫）、不寫 Registry。合併後的十級機率另存，供 R2-08 的 ``r2_rank_distribution`` Artifact 使用。

step-05 種子集成模式（``gate.mode: seed_ensemble``）：``gate.pipelines`` 每條管線列出自己的 SE 種子判級 Run，``gate.r2_00_seeds``
是所有管線共用的 R2-00 種子（各取 last）。每個種子各自在 Calibration 擬合十級機率映射後等權平均，再對數線性合併；
候選是 ``merged_<管線>``（第一條是對照），``report_only`` 的 ``se_<管線>``／``r2_00_ensemble`` 與各種子分數只描述、不判定。
step-08：SE 種子可另標 ``tta``（``r2_04_decode --tta``；省略＝1），執行時核對判級 Run 紀錄的值；同一模型可在不同 ``tta`` 的
管線各出現一次（唯一性以「模型 SHA-256＋tta」判定），用來比較同一批模型做與不做 TTA。
step-10：管線可標 ``r2_00: false``——候選 ``merged_<管線>`` 直接用該管線的 SE 集成機率（不合併 R2-00），用來比較 SE 單獨與合併；
同一模型可在合併與不合併的管線各出現一次（唯一性再加上這個旗標）。

用法：
    python -m src.t2_strength.r2_07_ensemble --config configs/experiments/R2-07.yaml --run-dir exp/t2/runs/<id>
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml

from src.common.event_store import utc_now
from src.common.schema import LEVELS, RANK_TO_ID
from src.common.trainer import seed_everything
from src.t2_strength import r2_00_baseline as B
from src.t2_strength import r2_04_decode as D
from src.t2_strength import r2_08_calibration as C
from src.t2_strength import r2_offline_decode as O
from src.t2_strength.minimal_baseline import BaselineError, environment, load_questions
from tools import score_local
from tools.dataset_audit import AuditInputError, file_sha256, load_partition, read_partition_games, resolve_inputs

R2_07_VERSION = "r2_07_ensemble.v1"
# step-05 種子集成模式（gate.mode: seed_ensemble；企劃 v25 §3.6.4 E04「規模與種子」、R2-TODO-22）：
# 每條管線＝自己的 SE 種子集成＋同一份 R2-00 種子集成。每個種子先各自在 Calibration 擬合十級機率映射
# （SE：每級常態分布；R2-00：溫度與每級偏差），等權平均機率，再對數線性合併（係數在 Calibration 題目擬合）、期望分數判級。
# 不直接平均各種子的 SE 原始分數（各種子尺度不同）。Holm 家族只含 merged_<管線>；單獨集成與各種子分數只描述。
SEED_MODE = "seed_ensemble"
_PIPE_NAME = re.compile(r"[a-z][a-z0-9_]{0,31}")
CHECKPOINTS = ("best", "last")
CANDIDATES = ("se_anchor", "r2_00_best", "r2_00_last", "loglinear_best", "loglinear_last")
CONTROL = "se_anchor"
# step-03 多來源模式（gate 有 se_extra）：對照＝目前最佳（SE 主來源＋R2-00 last），候選加入第二個 SE
CANDIDATES_MULTI = ("loglinear_last", "loglinear3_last", "se_pair")
CONTROL_MULTI = "loglinear_last"
R2_08_DECODING = "temp_bias/sum_logprob/expected_score"
N_LEVELS = len(LEVELS)


class R2EnsembleError(RuntimeError):
    """設定、輸入或來源 Run 不允許執行。"""


# --- 合併 -------------------------------------------------------------------

def r2_00_question_logprobs(game_logits: np.ndarray, games: list[list[int]], params: dict[str, Any]) -> np.ndarray:
    """每題的 R2-00 十級對數後驗（溫度＋每級偏差、對數機率加總再正規化＝R2-08 的 temp_bias/sum_logprob）。
    無法解析的局（NaN）不算；整題都無法解析時該列為 NaN。"""
    out = np.full((len(games), N_LEVELS), np.nan)
    for i, g in enumerate(games):
        z = game_logits[g]
        z = z[~np.isnan(z[:, 0])]
        if len(z):
            out[i] = np.log(np.clip(C.aggregate(C.game_logprobs(z, "temp_bias", params), "sum_logprob"), 1e-300, None))
    return out


def fit_loglinear(l1: np.ndarray, l2: np.ndarray, y: np.ndarray, *, max_iter: int = 200) -> dict[str, Any]:
    """``softmax(a·l1 + b·l2)`` 的 (a, b)：各級等權的 NLL，LBFGS，固定起點 (1, 1)；結果只由輸入決定。"""
    ok = ~(np.isnan(l1).any(axis=1) | np.isnan(l2).any(axis=1))
    if not ok.any():
        raise R2EnsembleError("合併係數沒有可用的 Calibration 題目")
    x1, x2 = (torch.from_numpy(np.asarray(v[ok], dtype=np.float64)) for v in (l1, l2))
    t = torch.from_numpy(np.asarray(y[ok], dtype=np.int64))
    counts = torch.bincount(t, minlength=N_LEVELS).double()
    if (counts == 0).any():
        raise R2EnsembleError("合併係數需要每一級都有 Calibration 題目")
    w = (len(t) / (N_LEVELS * counts))[t]
    ab = torch.ones(2, dtype=torch.float64, requires_grad=True)

    def nll(p: torch.Tensor) -> torch.Tensor:
        return (F.cross_entropy(p[0] * x1 + p[1] * x2, t, reduction="none") * w).sum() / w.sum()

    opt = torch.optim.LBFGS([ab], lr=1.0, max_iter=max_iter, line_search_fn="strong_wolfe")

    def closure() -> torch.Tensor:
        opt.zero_grad()
        loss = nll(ab)
        loss.backward()
        return loss

    with torch.no_grad():
        before = float(nll(torch.ones(2, dtype=torch.float64)))
    opt.step(closure)
    with torch.no_grad():
        a, b = (float(v) for v in ab)
        after = float(nll(ab))
    if not all(math.isfinite(v) for v in (a, b, after)):
        raise R2EnsembleError(f"合併係數非有限：a={a}, b={b}")
    return {"a": a, "b": b, "nll_before": before, "nll_after": after, "n_questions": int(ok.sum())}


def combine(l1: np.ndarray, l2: np.ndarray, coef: dict[str, Any]) -> np.ndarray:
    """合併後的十級機率；任一邊缺值的題目為 NaN。"""
    z = coef["a"] * l1 + coef["b"] * l2
    z = z - np.nanmax(z, axis=1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(axis=1, keepdims=True)


def fit_loglinear_multi(ls: list[np.ndarray], y: np.ndarray, *, max_iter: int = 200) -> dict[str, Any]:
    """``softmax(Σ_i w_i·l_i)`` 的權重（step-03 多來源）：同 ``fit_loglinear``——各級等權的 NLL、LBFGS、固定起點全 1。"""
    ok = ~np.any([np.isnan(v).any(axis=1) for v in ls], axis=0)
    if not ok.any():
        raise R2EnsembleError("合併係數沒有可用的 Calibration 題目")
    xs = [torch.from_numpy(np.asarray(v[ok], dtype=np.float64)) for v in ls]
    t = torch.from_numpy(np.asarray(y[ok], dtype=np.int64))
    counts = torch.bincount(t, minlength=N_LEVELS).double()
    if (counts == 0).any():
        raise R2EnsembleError("合併係數需要每一級都有 Calibration 題目")
    w = (len(t) / (N_LEVELS * counts))[t]
    ws = torch.ones(len(ls), dtype=torch.float64, requires_grad=True)

    def nll(p: torch.Tensor) -> torch.Tensor:
        z = p[0] * xs[0]
        for i in range(1, len(xs)):
            z = z + p[i] * xs[i]
        return (F.cross_entropy(z, t, reduction="none") * w).sum() / w.sum()

    opt = torch.optim.LBFGS([ws], lr=1.0, max_iter=max_iter, line_search_fn="strong_wolfe")

    def closure() -> torch.Tensor:
        opt.zero_grad()
        loss = nll(ws)
        loss.backward()
        return loss

    with torch.no_grad():
        before = float(nll(torch.ones(len(ls), dtype=torch.float64)))
    opt.step(closure)
    with torch.no_grad():
        weights = [float(v) for v in ws]
        after = float(nll(ws))
    if not all(math.isfinite(v) for v in (*weights, after)):
        raise R2EnsembleError(f"合併係數非有限：{weights}")
    return {"w": weights, "nll_before": before, "nll_after": after, "n_questions": int(ok.sum())}


def combine_multi(ls: list[np.ndarray], coef: dict[str, Any]) -> np.ndarray:
    z = coef["w"][0] * ls[0]
    for wi, li in zip(coef["w"][1:], ls[1:]):
        z = z + wi * li
    z = z - np.nanmax(z, axis=1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(axis=1, keepdims=True)


def se_posteriors(cal: dict[str, Any], cal_q: dict[str, Any], pil: dict[str, Any], gate: dict[str, Any], how: str = "board_mean") -> dict[str, Any]:
    """一個 SE 來源：錨點、題目分數（``how``：預設全部盤面平均；``game_mean``＝各局平均再平均）、每級常態分布（Calibration 題目擬合）與兩邊的十級對數後驗。"""
    anchors = O.fit_anchors("all/board_mean/pooled", cal, cal_q)
    sums_c, counts_c = O.game_stats(cal["values"], cal["offsets"], np.ones(len(cal["values"]), dtype=bool))
    sums_p, counts_p = O.game_stats(pil["values"], pil["offsets"], np.ones(len(pil["values"]), dtype=bool))
    s_cal = np.array([O.aggregate(g, sums_c, counts_c, how) for g in cal_q["games"]])
    s_pil = np.array([O.aggregate(g, sums_p, counts_p, how) for g in pil["games"]])
    n_cal = np.array([len(g) for g in cal_q["games"]])
    ok_cal = ~np.isnan(s_cal)                                # 沒有 SE 盤面的校準題目不參與擬合（同 r2_04_decode.fit_all）
    gauss = D.fit_gauss(s_cal[ok_cal], cal_q["levels"][ok_cal], n_cal[ok_cal], balanced=gate["data"]["class_balanced_fit"],
                        min_per_cell=gate["gauss"]["min_questions_per_cell"])
    return {"anchors": anchors, "gauss": gauss,
            "l_cal": np.log(np.clip(D.gauss_probs(s_cal, n_cal, gauss), 1e-300, None)),
            "l_pil": np.log(np.clip(D.gauss_probs(s_pil, pil["n"], gauss), 1e-300, None))}


def se_anchor_rows(qids: list[str], anchors: np.ndarray, pil: dict[str, Any]) -> list[dict[str, Any]]:
    """對照（SE 錨點取最近）的提交列：沒有任何 SE 盤面的題目不作答。"""
    _, pred = O.predict("all/board_mean/pooled", anchors, pil)
    return [{"question_id": q, "pred_rank": LEVELS[int(k)]} for q, k in zip(qids, pred) if k >= 0]


def decode_rows(qids: list[str], probs: np.ndarray, how: str) -> tuple[list[dict[str, Any]], np.ndarray]:
    pred = np.full(len(qids), -1, dtype=np.int64)
    for i, p in enumerate(probs):
        if not np.isnan(p).any():
            pred[i] = C.decode(p, how)
    return [{"question_id": q, "pred_rank": LEVELS[int(k)]} for q, k in zip(qids, pred) if k >= 0], pred


# --- 設定 -------------------------------------------------------------------

def seed_candidates(gate: dict[str, Any]) -> tuple[str, ...]:
    """種子集成模式的候選：每條管線一個 ``merged_<名稱>``，順序同 ``gate.pipelines``，第一條是對照。"""
    return tuple(f"merged_{p}" for p in gate["pipelines"])


def _check_seed_gate(gate: dict[str, Any]) -> None:
    pipes = gate.get("pipelines")
    if not isinstance(pipes, dict) or len(pipes) < 2:
        raise R2EnsembleError("gate.pipelines 至少要兩條管線（第一條是對照）")
    shas: list[tuple[str, int, bool]] = []
    for name, p in pipes.items():
        if not isinstance(name, str) or not _PIPE_NAME.fullmatch(name):
            raise R2EnsembleError(f"管線名稱只能是小寫英文、數字與底線：{name!r}")
        if not isinstance(p, dict) or not set(p) <= {"se", "r2_00"} or not isinstance(p.get("r2_00", True), bool):
            raise R2EnsembleError(f"gate.pipelines.{name} 只能有 se 與選用的 r2_00（true／false）")
        merge = p.get("r2_00", True)
        se = p.get("se")
        if not isinstance(se, list) or not se or not all(
                isinstance(s, dict) and {"run", "model_sha256"} <= set(s) <= {"run", "model_sha256", "tta"}
                and isinstance(s["run"], str) and isinstance(s["model_sha256"], str) and O._SHA.fullmatch(s["model_sha256"])
                and (type(s.get("tta", 1)) is int and s.get("tta", 1) in D.TTA_CHOICES) for s in se):
            raise R2EnsembleError(f"gate.pipelines.{name}.se 必須是非空清單，每項只有 run、model_sha256 與選用的 tta "
                                  f"（{list(D.TTA_CHOICES)}）")
        shas += [(s["model_sha256"], s.get("tta", 1), merge) for s in se]
    if len(set(shas)) != len(shas):
        raise R2EnsembleError("SE 種子不可重複（模型 SHA-256、tta 與 r2_00 都相同），也不可跨管線共用")
    r2 = gate.get("r2_00_seeds")
    if not isinstance(r2, list) or not r2 or not all(
            isinstance(s, dict) and set(s) == {"run", "last"} and isinstance(s["run"], str)
            and isinstance(s["last"], str) and O._SHA.fullmatch(s["last"]) for s in r2):
        raise R2EnsembleError("gate.r2_00_seeds 必須是非空清單，每項只有 run 與 last（last.ckpt 的 SHA-256）")
    if len({s["run"] for s in r2}) != len(r2) or len({s["last"] for s in r2}) != len(r2):
        raise R2EnsembleError("gate.r2_00_seeds 的 Run 與 Checkpoint 不可重複")
    cands = seed_candidates(gate)
    C.validate_gate(gate, cands, cands[0])
    if gate.get("control") != cands[0] or gate.get("metric_version") != score_local.METRIC_VERSION:
        raise R2EnsembleError(f"gate.control 必須是 {cands[0]!r}、gate.metric_version 必須是 {score_local.METRIC_VERSION!r}")
    report = gate.get("report_only", [])
    allowed = {f"se_{p}" for p in pipes} | {"r2_00_ensemble"}
    if not isinstance(report, list) or len(set(report)) != len(report) or not set(report) <= allowed:
        raise R2EnsembleError(f"gate.report_only 只能是 {sorted(allowed)} 的不重複子集（只描述、不判定）")


def load_config(path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    gate, run = C.read_config(path)
    if gate.get("mode") == SEED_MODE:
        _check_seed_gate(gate)
        return gate, _check_common(gate, run)
    multi = "se_extra" in gate
    cands, control = (CANDIDATES_MULTI, CONTROL_MULTI) if multi else (CANDIDATES, CONTROL)
    C.validate_gate(gate, cands, control)
    if gate.get("control") != control or gate.get("metric_version") != score_local.METRIC_VERSION:
        raise R2EnsembleError(f"gate.control 必須是 {control!r}、gate.metric_version 必須是 {score_local.METRIC_VERSION!r}")
    sources = [gate.get("se_source") or {}]
    if multi:
        extra = gate["se_extra"]
        if not isinstance(extra, list) or len(extra) != 1:
            raise R2EnsembleError("gate.se_extra 必須是只含一個 SE 來源的清單（三方合併）")
        sources += extra
    for src in sources:
        if not isinstance(src, dict) or not isinstance(src.get("run"), str) or not isinstance(src.get("model_sha256"), str) \
                or not O._SHA.fullmatch(src["model_sha256"]):
            raise R2EnsembleError("gate.se_source／se_extra 每一項都需要 run 與 model_sha256")
    if len({s["model_sha256"] for s in sources}) != len(sources):
        raise R2EnsembleError("SE 來源不可重複（模型 SHA-256 相同）")
    r2 = gate.get("r2_00") or {}
    cks = r2.get("checkpoints") or {}
    if not isinstance(r2.get("run"), str) or set(cks) != set(CHECKPOINTS) \
            or not all(isinstance(v, str) and O._SHA.fullmatch(v) for v in cks.values()):
        raise R2EnsembleError(f"gate.r2_00 需要 run 與 checkpoints（{list(CHECKPOINTS)} → SHA-256）")
    return gate, _check_common(gate, run)


def _check_common(gate: dict[str, Any], run: dict[str, Any]) -> dict[str, Any]:
    for k in ("split_dir", "questions_dir", "calibration_questions_dir"):
        if not isinstance(gate["data"].get(k), str):
            raise R2EnsembleError(f"gate.data.{k} 必須是路徑字串")
    if not isinstance((gate.get("gauss") or {}).get("min_questions_per_cell"), int):
        raise R2EnsembleError("gate.gauss.min_questions_per_cell 必須是整數")
    for k, typ in (("input", str), ("data_kind", str), ("workers", int)):
        if not isinstance(run.get(k), typ) or isinstance(run.get(k), bool):
            raise R2EnsembleError(f"run.{k} 型別應為 {typ.__name__}")
    if run["workers"] < 0 or run["data_kind"] not in ("real", "synthetic"):
        raise R2EnsembleError("run.workers 不可為負；run.data_kind 只能是 real 或 synthetic")
    return run


# --- 執行 -------------------------------------------------------------------

def _r2_00_models(gate: dict[str, Any], device: torch.device) -> tuple[dict[str, torch.nn.Module], dict[str, Any], dict[str, Any]]:
    r2_dir = Path(gate["r2_00"]["run"])
    cfg = json.loads((r2_dir / "resolved_config.json").read_text(encoding="utf-8"))
    mdir = r2_dir / "models" / r2_dir.name
    paths = {k: str(mdir / f"{k}.ckpt") for k in CHECKPOINTS}
    for k, p in paths.items():
        if not Path(p).is_file() or file_sha256(Path(p)) != gate["r2_00"]["checkpoints"][k]:
            raise R2EnsembleError(f"R2-00 的 {k}.ckpt 不存在或 SHA-256 與 gate 不符")
    models, info = C._models({"checkpoints": paths}, r2_dir, cfg, device)   # 另核對 R2-00 Manifest 與訓練已完成
    return models, info, cfg


def _r2_00_inputs(gate: dict[str, Any], runcfg: dict[str, Any], meta: dict[str, Any], se_run: Path,
                  hist: int) -> tuple[B.PlanesDataset, B.PlanesDataset]:
    """R2-00 要推論的棋局：Calibration 切分全部棋局（擬合溫度與偏差）＋Pilot 題目棋局；順序與 SE 分數檔相同。"""
    files = resolve_inputs([runcfg["input"]])
    _, wanted, _ = load_partition(Path(gate["data"]["split_dir"]), task="r2", data_kind=runcfg["data_kind"],
                                  partition=C.FIT_PARTITION, files=files)
    records, sgf = read_partition_games(files, wanted, game_key=False)
    records = [r for r in records if r["rank"] in RANK_TO_ID]
    src_games = pd.read_parquet(se_run / "scores" / "calibration_partition_games.parquet")
    if [(r["source"], r["row"]) for r in records] != list(zip(src_games["source"], src_games["row"].astype(int))):
        raise R2EnsembleError("Calibration 切分的棋局順序與 SE 分數檔不同")
    cal_ds = B.PlanesDataset(B.GameTexts([sgf[(r["source"], r["row"])] for r in records]), np.arange(len(records)), hist)
    del sgf
    q_rows, _, _ = load_questions(Path(gate["data"]["questions_dir"]), meta["split_manifest"])
    p_texts = [r[f"sgf_{k}"] for r in q_rows for k in range(1, r["num_games"] + 1)]
    return cal_ds, B.PlanesDataset(B.GameTexts(p_texts), np.arange(len(p_texts)), hist)


def _decode_tta(run: Path) -> int | None:
    """判級 Run 用的 tta：run_manifest 的 cli_overrides.tta；沒有（step-17 之前或未覆寫）＝1，讀不到紀錄為 None。"""
    try:
        man = json.loads((run / "run_manifest.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return (man.get("cli_overrides") or {}).get("tta", 1)


def _mean_log(logs: list[np.ndarray]) -> np.ndarray:
    """各種子十級對數後驗 → 等權平均機率的對數；任一種子缺值的題目為 NaN（種子共用同一組題目與盤面）。
    一律以 float64 計算：float32 輸入時 exp(−110) 會下溢成 0，1e-300 的下限也無法以 float32 表示，結果變成 −inf（R2-07/step-215）。"""
    return np.log(np.clip(np.mean([np.exp(np.asarray(v, dtype=np.float64)) for v in logs], axis=0), 1e-300, None))


def _describe(scores: list[float]) -> dict[str, Any]:
    return {"scores": scores, "mean": float(np.mean(scores)), "sd": float(np.std(scores, ddof=1)) if len(scores) > 1 else None}


def run_seed_ensemble(args: argparse.Namespace, gate: dict[str, Any], runcfg: dict[str, Any], cfg_path: Path, step: str,
                      run_dir: Path, t0: float) -> dict[str, Any]:
    """step-05：各管線的 SE 種子集成＋同一份 R2-00 種子集成（見模組開頭 SEED_MODE 的說明）。"""
    pipes = gate["pipelines"]
    cands = seed_candidates(gate)
    control = cands[0]
    # SE：每個種子的判級 Run（核對模型、切分、題目）；所有種子的題目與棋局順序必須相同
    se: dict[str, list[dict[str, Any]]] = {}
    ref = None
    for name, p in pipes.items():
        se[name] = []
        for src in p["se"]:
            tta = src.get("tta", 1)
            if _decode_tta(Path(src["run"])) != tta:
                raise R2EnsembleError(f"SE 來源 {src['run']} 判級時的 tta 與 gate 的 {tta} 不符")
            cal, cal_q, pil, meta = O.load_inputs({"source": src, "data": gate["data"]})
            if ref is None:
                ref = (cal, cal_q, pil, meta, Path(src["run"]))
            elif pil["qids"] != ref[2]["qids"] or cal_q["games"] != ref[1]["games"] \
                    or not np.array_equal(cal["levels"], ref[0]["levels"]):
                raise R2EnsembleError(f"SE 來源 {src['run']} 的題目或棋局順序與第一個來源不同")
            post = se_posteriors(cal, cal_q, pil, gate)
            se[name].append({"run": src["run"], "model_sha256": src["model_sha256"], "tta": tta, **post})
    cal, cal_q, pil, meta, ref_run = ref
    truth, clusters, qm = meta["truth"], meta["clusters"], meta["qm"]
    device = B.resolve_device(args.device)
    # R2-00：每個種子的 last；推論設定（history／batch／精度）必須相同，才共用同一份資料
    r2cfgs = [json.loads((Path(s["run"]) / "resolved_config.json").read_text(encoding="utf-8")) for s in gate["r2_00_seeds"]]
    for s, c in zip(gate["r2_00_seeds"], r2cfgs):
        if c.get("split_hash") != meta["split_manifest"].get("split_hash"):
            raise R2EnsembleError(f"R2-00 {s['run']} 訓練用的切分與本次不同（split_hash 不符）")
        if (c["history"], c["batch_size"], c["precision"]) != (r2cfgs[0]["history"], r2cfgs[0]["batch_size"], r2cfgs[0]["precision"]):
            raise R2EnsembleError("R2-00 各種子的 history／batch_size／precision 必須相同")
    seed_everything(int(r2cfgs[0]["seed"]), deterministic=bool(r2cfgs[0]["deterministic"]))
    hist, bs, prec = int(r2cfgs[0]["history"]), int(r2cfgs[0]["batch_size"]), r2cfgs[0]["precision"]
    cal_ds, pil_ds = _r2_00_inputs(gate, runcfg, meta, ref_run, hist)
    kw = {"device": device, "batch_size": bs, "workers": runcfg["workers"], "precision": prec}
    t_inf = time.perf_counter()
    r2: list[dict[str, Any]] = []
    for s, c in zip(gate["r2_00_seeds"], r2cfgs):
        r2_dir = Path(s["run"])
        path = r2_dir / "models" / r2_dir.name / "last.ckpt"
        if not path.is_file() or file_sha256(path) != s["last"]:
            raise R2EnsembleError(f"R2-00 {s['run']} 的 last.ckpt 不存在或 SHA-256 與 gate 不符")
        models, info = C._models({"checkpoints": {"last": str(path)}}, r2_dir, c, device)
        cl, pl = C.collect_logits(models, cal_ds, **kw)["last"], C.collect_logits(models, pil_ds, **kw)["last"]
        del models
        ok = ~np.isnan(cl[:, 0])
        tb = C.fit_temp_bias(cl[ok], cal["levels"][ok], class_balanced=gate["data"]["class_balanced_fit"])
        r2.append({"run": s["run"], "checkpoint": info["last"], "seed": c.get("seed"), "temp_bias": tb,
                   "l_cal": r2_00_question_logprobs(cl, cal_q["games"], tb),
                   "l_pil": r2_00_question_logprobs(pl, pil["games"], tb)})
    inference_seconds = time.perf_counter() - t_inf
    r2_cal, r2_pil = _mean_log([r["l_cal"] for r in r2]), _mean_log([r["l_pil"] for r in r2])
    n_of = dict(zip(pil["qids"], pil["n"].tolist()))

    def scored(probs: np.ndarray) -> dict[str, Any]:
        rows, _ = decode_rows(pil["qids"], probs, "expected_score")
        return C._score(rows, truth, n_of)

    scores, probs_out, coefs = {}, {}, {}
    for name in pipes:
        se_cal, se_pil = _mean_log([s["l_cal"] for s in se[name]]), _mean_log([s["l_pil"] for s in se[name]])
        if pipes[name].get("r2_00", True):
            coefs[name] = fit_loglinear(r2_cal, se_cal, cal_q["levels"])
            probs_out[f"merged_{name}"] = combine(r2_pil, se_pil, coefs[name])
        else:                                               # step-10：不合併 R2-00
            coefs[name] = {"r2_00": False}
            probs_out[f"merged_{name}"] = np.exp(se_pil)
        probs_out[f"se_{name}"] = np.exp(se_pil)
    probs_out["r2_00_ensemble"] = np.exp(r2_pil)
    report = list(gate.get("report_only", []))
    for name in (*cands, *report):
        scores[name] = scored(probs_out[name])
    per_seed = {f"se_{name}": _describe([scored(np.exp(s["l_pil"]))["score"] for s in se[name]]) for name in pipes}
    per_seed["r2_00"] = _describe([scored(np.exp(r["l_pil"]))["score"] for r in r2])
    base = scores[control]["per_question"]
    diffs = {c: {q: scores[c]["per_question"].get(q, 0.0) - base.get(q, 0.0) for q in truth} for c in cands[1:]}
    vs_control = C.judge(diffs, clusters, gate["decision"])
    run_dir.mkdir(parents=True, exist_ok=True)
    for name in (*cands, *report):
        _, pred = decode_rows(pil["qids"], probs_out[name], "expected_score")
        pd.DataFrame([{"question_id": q, "pred_rank": LEVELS[int(k)], "num_games": int(n),
                       **{f"p_{lv}": float(p[j]) for j, lv in enumerate(LEVELS)}}
                      for q, k, n, p in zip(pil["qids"], pred, pil["n"], probs_out[name]) if k >= 0]).to_parquet(
            run_dir / f"pred_{name}.parquet", index=False)
    for v in scores.values():
        del v["per_question"]
    params = {"loglinear": coefs,
              "se": {name: [{"run": s["run"], "model_sha256": s["model_sha256"], "tta": s["tta"], "gauss": s["gauss"],
                             "anchors": s["anchors"][0].tolist()} for s in se[name]] for name in pipes},
              "r2_00": [{"run": r["run"], "seed": r["seed"], "checkpoint": r["checkpoint"], "temp_bias": r["temp_bias"]} for r in r2]}
    summary = {
        "run_id": run_dir.name, "experiment_id": "R2-07", "step": step, "mode": SEED_MODE, "r2_07_version": R2_07_VERSION,
        "control": control, "scores": {c: scores[c]["score"] for c in cands},
        "by_num_games": {c: scores[c]["by_num_games"] for c in cands},
        "report_only": {c: {"score": scores[c]["score"], "by_num_games": scores[c]["by_num_games"]} for c in report},
        "per_seed_descriptive": per_seed,
        "decision_vs_control": {c: {k: s[k] for k in ("mean_diff", "ci_uncorrected", "p_better", "p_better_holm", "better",
                                                     "p_noninferior", "p_noninferior_holm", "non_inferior")}
                                for c, s in vs_control.items()},
        "loglinear": coefs, "exploratory": True, "metric_version": score_local.METRIC_VERSION, "registry": "not_written"}
    man = {"run_id": run_dir.name, "task": "R2", "experiment_id": "R2-07", "step": step, "mode": SEED_MODE,
           "r2_07_version": R2_07_VERSION,
           "purpose": "SE 種子集成＋R2-00 種子集成的合併判級（擬合只用 Calibration、選擇只用 Pilot；探索性）",
           "evidence_level": meta["source_manifest"].get("evidence_level", "L2"),
           "pipelines": {name: [{"run": s["run"], "model_sha256": s["model_sha256"], "tta": s["tta"]} for s in se[name]]
                         for name in pipes},
           "pipelines_r2_00": {name: pipes[name].get("r2_00", True) for name in pipes},
           "r2_00_seeds": [{"run": r["run"], "seed": r["seed"], "checkpoint": r["checkpoint"]} for r in r2],
           "config_file": args.config, "config_sha256": file_sha256(cfg_path), "git_commit": B._git("rev-parse", "HEAD"),
           "git_dirty": bool(B._git("status", "--porcelain")), "metric_version": score_local.METRIC_VERSION,
           "data_hash": meta["split_manifest"].get("data_hash"), "split_hash": meta["split_manifest"].get("split_hash"),
           "questions_hash": qm.get("questions_hash"), "calibration_questions_hash": meta["cqm"].get("questions_hash"),
           "fit_partition": C.FIT_PARTITION, "selection_partition": B.SELECTION_PARTITION, "created_at": utc_now(),
           "registry": "not_written"}
    B._write_json(run_dir / "run_manifest.json", man)
    B._write_json(run_dir / "environment.json", {**environment(), "device": str(device), "workers": runcfg["workers"]})
    B._write_json(run_dir / "params.json", params)
    B._write_json(run_dir / "results.json", {"candidates": scores, "vs_control": vs_control})
    B._write_json(run_dir / "resource_usage.json", {
        "device": str(device), "wall_seconds_total": round(time.perf_counter() - t0, 2),
        "inference_seconds": round(inference_seconds, 2), "calibration_games": len(cal_ds), "pilot_games": len(pil_ds),
        "r2_00_seeds": len(r2), "workers": runcfg["workers"],
        "peak_gpu_memory_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
        "paid_gpu_cost": None})
    B._write_json(run_dir / "comparison.json", summary)
    return summary


def run(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.perf_counter()
    cfg_path = Path(args.config)
    gate, runcfg = load_config(cfg_path)
    step = str((yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}).get("step", ""))
    run_dir = Path(args.run_dir)
    if run_dir.exists() and any(run_dir.iterdir()):
        raise R2EnsembleError(f"{run_dir} 已有內容；結果不覆寫，請換目錄")
    if gate.get("mode") == SEED_MODE:
        return run_seed_ensemble(args, gate, runcfg, cfg_path, step, run_dir, t0)
    # SE：逐盤面分數與題目（核對模型、切分、題目）
    cal, cal_q, pil, meta = O.load_inputs({"source": gate["se_source"], "data": gate["data"]})
    truth, clusters, qm = meta["truth"], meta["clusters"], meta["qm"]
    device = B.resolve_device(args.device)
    models, ck_info, r2cfg = _r2_00_models(gate, device)
    if r2cfg.get("split_hash") != meta["split_manifest"].get("split_hash"):
        raise R2EnsembleError("R2-00 訓練用的切分與本次不同（split_hash 不符）")
    seed_everything(int(r2cfg["seed"]), deterministic=bool(r2cfg["deterministic"]))
    hist, bs, prec = int(r2cfg["history"]), int(r2cfg["batch_size"]), r2cfg["precision"]
    cal_ds, pil_ds = _r2_00_inputs(gate, runcfg, meta, Path(gate["se_source"]["run"]), hist)
    t_inf = time.perf_counter()
    kw = {"device": device, "batch_size": bs, "workers": runcfg["workers"], "precision": prec}
    cal_logits, pil_logits = C.collect_logits(models, cal_ds, **kw), C.collect_logits(models, pil_ds, **kw)
    inference_seconds = time.perf_counter() - t_inf
    cal_labels = cal["levels"]
    multi = "se_extra" in gate
    cand_list, control = (CANDIDATES_MULTI, CONTROL_MULTI) if multi else (CANDIDATES, CONTROL)
    # SE：錨點（對照）與常態分布後驗
    se = se_posteriors(cal, cal_q, pil, gate)
    l_se_cal, l_se_pil = se["l_cal"], se["l_pil"]
    n_of = dict(zip(pil["qids"], pil["n"].tolist()))
    params, cands, probs_out = {"se_anchors": se["anchors"][0].tolist(), "gauss": se["gauss"]}, {}, {}
    if not multi:
        cands[CONTROL] = C._score(se_anchor_rows(pil["qids"], se["anchors"], pil), truth, n_of)
    r2_logs: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for ck in CHECKPOINTS:
        ok = ~np.isnan(cal_logits[ck][:, 0])
        tb = C.fit_temp_bias(cal_logits[ck][ok], cal_labels[ok], class_balanced=gate["data"]["class_balanced_fit"])
        l_r2_cal = r2_00_question_logprobs(cal_logits[ck], cal_q["games"], tb)
        l_r2_pil = r2_00_question_logprobs(pil_logits[ck], pil["games"], tb)
        r2_logs[ck] = (l_r2_cal, l_r2_pil)
        coef = fit_loglinear(l_r2_cal, l_se_cal, cal_q["levels"])
        params[ck] = {"temp_bias": tb, "loglinear": coef, "checkpoint": ck_info[ck]}
        for name, probs in ((f"r2_00_{ck}", np.exp(l_r2_pil)), (f"loglinear_{ck}", combine(l_r2_pil, l_se_pil, coef))):
            if name not in cand_list:
                continue
            rows, _ = decode_rows(pil["qids"], probs, "expected_score")
            cands[name] = C._score(rows, truth, n_of)
            probs_out[name] = probs
    if multi:
        # 第二個 SE 來源：題目與棋局順序必須和主來源相同；係數同樣只在 Calibration 題目擬合
        cal2, cal_q2, pil2, _ = O.load_inputs({"source": gate["se_extra"][0], "data": gate["data"]})
        if pil2["qids"] != pil["qids"] or cal_q2["games"] != cal_q["games"] or not np.array_equal(cal2["levels"], cal["levels"]):
            raise R2EnsembleError("第二個 SE 來源的題目或棋局順序與主來源不同")
        se2 = se_posteriors(cal2, cal_q2, pil2, gate)
        params["se_extra"] = {"anchors": se2["anchors"][0].tolist(), "gauss": se2["gauss"]}
        l_r2_cal, l_r2_pil = r2_logs["last"]
        for name, cal_ls, pil_ls in (("loglinear3_last", [l_r2_cal, l_se_cal, se2["l_cal"]], [l_r2_pil, l_se_pil, se2["l_pil"]]),
                                     ("se_pair", [l_se_cal, se2["l_cal"]], [l_se_pil, se2["l_pil"]])):
            coef = fit_loglinear_multi(cal_ls, cal_q["levels"])
            params[name] = coef
            probs = combine_multi(pil_ls, coef)
            rows, _ = decode_rows(pil["qids"], probs, "expected_score")
            cands[name] = C._score(rows, truth, n_of)
            probs_out[name] = probs
    base = cands[control]["per_question"]
    diffs = {c: {q: cands[c]["per_question"].get(q, 0.0) - base.get(q, 0.0) for q in truth} for c in cand_list[1:]}
    vs_control = C.judge(diffs, clusters, gate["decision"])
    run_dir.mkdir(parents=True, exist_ok=True)
    for name, probs in probs_out.items():
        _, pred = decode_rows(pil["qids"], probs, "expected_score")
        pd.DataFrame([{"question_id": q, "pred_rank": LEVELS[int(k)], "num_games": int(n),
                       **{f"p_{lv}": float(p[j]) for j, lv in enumerate(LEVELS)}}
                      for q, k, n, p in zip(pil["qids"], pred, pil["n"], probs) if k >= 0]).to_parquet(
            run_dir / f"pred_{name}.parquet", index=False)
    for c in cands.values():
        del c["per_question"]
    summary = {
        "run_id": run_dir.name, "experiment_id": "R2-07", "step": step, "r2_07_version": R2_07_VERSION, "control": control,
        "scores": {c: cands[c]["score"] for c in cand_list}, "by_num_games": {c: cands[c]["by_num_games"] for c in cand_list},
        "best_on_pilot": max(cand_list, key=lambda c: (cands[c]["score"], -cand_list.index(c))),
        "decision_vs_control": {c: {k: s[k] for k in ("mean_diff", "ci_uncorrected", "p_better", "p_better_holm", "better",
                                                     "p_noninferior", "p_noninferior_holm", "non_inferior")}
                                for c, s in vs_control.items()},
        "loglinear": {ck: params[ck]["loglinear"] for ck in CHECKPOINTS},
        **({"loglinear_multi": {k: params[k] for k in ("loglinear3_last", "se_pair")}} if multi else {}),
        "exploratory": True, "metric_version": score_local.METRIC_VERSION, "registry": "not_written"}
    src_man = meta["source_manifest"]
    man = {"run_id": run_dir.name, "task": "R2", "experiment_id": "R2-07", "step": step, "r2_07_version": R2_07_VERSION,
           "purpose": "SE＋R2-00 合併判級（擬合只用 Calibration、選擇只用 Pilot；探索性）",
           "evidence_level": src_man.get("evidence_level", "L2"), "se_source_run": gate["se_source"]["run"],
           "se_model_sha256": gate["se_source"]["model_sha256"], "se_extra": gate.get("se_extra", []),
           "r2_00_run": gate["r2_00"]["run"], "r2_00_checkpoints": ck_info,
           "config_file": args.config, "config_sha256": file_sha256(cfg_path), "git_commit": B._git("rev-parse", "HEAD"),
           "git_dirty": bool(B._git("status", "--porcelain")), "metric_version": score_local.METRIC_VERSION,
           "data_hash": meta["split_manifest"].get("data_hash"), "split_hash": meta["split_manifest"].get("split_hash"),
           "questions_hash": qm.get("questions_hash"), "calibration_questions_hash": meta["cqm"].get("questions_hash"),
           "fit_partition": C.FIT_PARTITION, "selection_partition": B.SELECTION_PARTITION, "created_at": utc_now(),
           "registry": "not_written"}
    B._write_json(run_dir / "run_manifest.json", man)
    B._write_json(run_dir / "environment.json", {**environment(), "device": str(device), "workers": runcfg["workers"]})
    B._write_json(run_dir / "params.json", params)
    B._write_json(run_dir / "results.json", {"candidates": cands, "vs_control": vs_control})
    B._write_json(run_dir / "resource_usage.json", {
        "device": str(device), "wall_seconds_total": round(time.perf_counter() - t0, 2), "inference_seconds": round(inference_seconds, 2),
        "calibration_games": len(cal_ds), "pilot_games": len(pil_ds), "checkpoints": len(models), "workers": runcfg["workers"],
        "peak_gpu_memory_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
        "paid_gpu_cost": 0})
    B._write_json(run_dir / "comparison.json", summary)
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="R2-07/step-01：SE 與 R2-00 的合併判級")
    ap.add_argument("--config", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args(argv)
    try:
        result = run(args)
    except (R2EnsembleError, O.R2OfflineError, C.R2CalibrationError, D.R2DecodeError, B.R2BaselineError, BaselineError,
            AuditInputError) as exc:
        print(json.dumps({"error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
