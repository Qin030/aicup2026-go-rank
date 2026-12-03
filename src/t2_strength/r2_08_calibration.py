"""R2-08/step-01：R2-00 的機率校準與判級方式比較（探索性）。PROJECT_PLAN.md §3.6、§3.6.6。

R2-00 第 3、4 Epoch 的 Pilot 分數從 0.43 掉到 0.29，分析（``exp/t2/analysis/R2-00-epoch-swing/``）顯示每局猜中率
幾乎不變，掉分來自題目層級的等級偏移：多局機率平均後大量猜成 6D。本模組不重訓，只用 R2-00 的 Checkpoint 重新推論，
比較 ``configs/experiments/R2-08.yaml`` 的 ``gate`` 事先列出的 8 組判級方式：

* **校準**：``none``，或 ``temp_bias``——每局 logits 除以溫度 T 再加每級偏差 b，以 **Calibration 切分**的棋局最小化
  （各級等權的）Cross-Entropy 估 T 與 b。Pilot 不參與任何擬合（§3.6.6 第 4 點）。
* **多局合併**：``mean_prob``（各局機率平均，官方做法），或 ``sum_logprob``（各局對數機率加總再正規化，
  即假設各局獨立、等級先驗均勻時的後驗）。
* **判級**：``argmax``，或 ``expected_score``——依比賽計分（正確 1、相鄰一級 e^-1、其他 0）取期望得分最高的等級
  ``argmax_k p_k + e^-1 (p_{k-1} + p_{k+1})``，邊界外機率為 0。

對照是 ``none/mean_prob/argmax``（官方判級）。判定只用 ``primary`` Checkpoint（R2-00 的 Best）：每個候選與對照在 Pilot
同題配對，以 ``answer_key.jsonl`` 的 ``cluster_id``（出題玩家）分群重抽做 Bootstrap；「較優」（差值 > 0）與「不劣」
（差值 > −delta）各自的單側 p 值都以 Holm 校正（家族＝7 個非對照候選）。信賴區間未校正，只供描述。其他 Checkpoint 套同一套計算，只描述穩定性，不另做選擇。

紀律：結果只寫進本次 Run 目錄（不覆寫）；``exp/t2/registry.jsonl`` 由作者確認後經 ``event_store`` 寫入。
R2-00 尚未訓練完成（``last`` 的 Epoch 少於設定）時拒絕執行。

用法：
    python -m src.t2_strength.r2_08_calibration --config configs/experiments/R2-08.yaml --run-dir exp/t2/runs/<id>
"""

from __future__ import annotations

import argparse
import json
import math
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
from src.t2_strength.minimal_baseline import BaselineError, environment, load_questions
from tools import score_local
from tools.dataset_audit import (ANSWER_KEY, AuditInputError, file_sha256, load_partition, read_partition_games,
                                 resolve_inputs)

R2_08_VERSION = "r2_08_calibration.v1"
CALIBRATIONS = ("none", "temp_bias")
AGGREGATIONS = ("mean_prob", "sum_logprob")
DECODINGS = ("argmax", "expected_score")
CANDIDATES = tuple(f"{c}/{a}/{d}" for c in CALIBRATIONS for a in AGGREGATIONS for d in DECODINGS)
CONTROL = "none/mean_prob/argmax"
FIT_PARTITION = "calibration"
NEIGHBOR_WEIGHT = math.exp(-1)          # 官方 R2 計分：相鄰一級得 e^-1
TIE_DIGITS = 12                         # 與 tools/ensemble_submit.TIE_DIGITS 相同：四捨五入到 1e-12 再比（R2-07/step-215）


class R2CalibrationError(RuntimeError):
    """設定、輸入或 R2-00 Run 的狀態不允許執行。"""


# --- 校準、合併、判級 -------------------------------------------------------

def fit_temp_bias(logits: np.ndarray, labels: np.ndarray, *, class_balanced: bool, max_iter: int = 200) -> dict[str, Any]:
    """以 Cross-Entropy 估溫度 T 與每級偏差 b（``softmax(z / T + b)``）。``class_balanced`` 時各級總權重相同。

    b 加上同一個常數不改變機率，所以回傳前把 b 置中（平均為 0）；結果只由輸入決定（LBFGS、固定起點）。
    """
    if logits.ndim != 2 or logits.shape[1] != len(LEVELS) or len(logits) != len(labels) or not len(labels):
        raise R2CalibrationError("校準資料的形狀不對或為空")
    z = torch.from_numpy(np.asarray(logits, dtype=np.float64))
    y = torch.from_numpy(np.asarray(labels, dtype=np.int64))
    counts = torch.bincount(y, minlength=len(LEVELS)).double()
    if class_balanced:
        if (counts == 0).any():
            missing = [LEVELS[i] for i in range(len(LEVELS)) if counts[i] == 0]
            raise R2CalibrationError(f"各級等權需要每一級都有校準資料：缺 {missing}")
        w = (len(y) / (len(LEVELS) * counts))[y]
    else:
        w = torch.ones(len(y), dtype=torch.float64)
    log_t = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    b = torch.zeros(len(LEVELS), dtype=torch.float64, requires_grad=True)

    def nll(t: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
        return (F.cross_entropy(z / t + bias, y, reduction="none") * w).sum() / w.sum()

    before = float(nll(torch.ones(1, dtype=torch.float64), torch.zeros(len(LEVELS), dtype=torch.float64)))
    opt = torch.optim.LBFGS([log_t, b], lr=1.0, max_iter=max_iter, line_search_fn="strong_wolfe")

    def closure() -> torch.Tensor:
        opt.zero_grad()
        loss = nll(log_t.exp(), b)
        loss.backward()
        return loss

    opt.step(closure)
    with torch.no_grad():
        t = float(log_t.exp())
        bias = (b - b.mean()).numpy()
        after = float(nll(log_t.exp(), b))
    if not (math.isfinite(t) and t > 0 and np.isfinite(bias).all() and math.isfinite(after)):
        raise R2CalibrationError(f"校準參數非有限：T={t}, b={bias}")
    return {"temperature": t, "bias": {lv: float(v) for lv, v in zip(LEVELS, bias)}, "nll_before": before,
            "nll_after": after, "n_games": int(len(y)), "class_balanced": class_balanced,
            "label_counts": {lv: int(c) for lv, c in zip(LEVELS, counts.tolist())}}


def game_logprobs(logits: np.ndarray, calibration: str, params: dict[str, Any] | None) -> np.ndarray:
    z = torch.from_numpy(np.asarray(logits, dtype=np.float64))
    if calibration == "temp_bias":
        if params is None:
            raise R2CalibrationError("temp_bias 需要校準參數")
        z = z / params["temperature"] + torch.tensor([params["bias"][lv] for lv in LEVELS], dtype=torch.float64)
    elif calibration != "none":
        raise R2CalibrationError(f"未知的校準方式：{calibration!r}")
    return F.log_softmax(z, dim=-1).numpy()


def aggregate(logp: np.ndarray, how: str) -> np.ndarray:
    """一題各局的對數機率 ``(n_games, 10)`` → 該題的十級機率。"""
    if how == "mean_prob":
        return np.exp(logp).mean(axis=0)
    if how == "sum_logprob":
        s = logp.sum(axis=0)
        return np.exp(s - (s.max() + np.log(np.exp(s - s.max()).sum())))
    raise R2CalibrationError(f"未知的合併方式：{how!r}")


def decode(p: np.ndarray, how: str) -> int:
    """十級機率 → 官方索引。平手規則與提交工具 tools/ensemble_submit.r2_decode 相同：主準則與另一準則都先四捨五入到
    1e-12，主準則平手比另一準則，仍平手取較小索引（R2-07/step-215；舊版直接 np.argmax 原始浮點，近似平手時可能與提交不同）。"""
    if how not in ("argmax", "expected_score"):
        raise R2CalibrationError(f"未知的判級方式：{how!r}")
    p = np.asarray(p, dtype=np.float64)
    left = np.concatenate([[0.0], p[:-1]])                  # p_{k-1}，邊界外為 0
    right = np.concatenate([p[1:], [0.0]])                  # p_{k+1}
    e = p + NEIGHBOR_WEIGHT * (left + right)
    q = lambda x: round(float(x), TIE_DIGITS)               # noqa: E731
    main, other = (p, e) if how == "argmax" else (e, p)
    return min(range(len(p)), key=lambda k: (-q(main[k]), -q(other[k]), k))


def predict(question_logits: dict[str, np.ndarray], candidate: str, params: dict[str, Any] | None
            ) -> tuple[list[dict[str, Any]], dict[str, np.ndarray]]:
    """每題各局 logits（無法解析的局已剔除）→ 提交列與每題十級機率。某題沒有可用棋局就不作答（計分器記為違規）。"""
    calibration, agg, dec = candidate.split("/")
    rows, probs = [], {}
    for qid, z in question_logits.items():
        if not len(z):
            continue
        p = aggregate(game_logprobs(z, calibration, params), agg)
        probs[qid] = p
        rows.append({"question_id": qid, "pred_rank": LEVELS[decode(p, dec)]})
    return rows, probs


# --- 判定 -------------------------------------------------------------------

def cluster_bootstrap(diffs: dict[str, float], clusters: dict[str, str], *, n_boot: int, seed: int,
                      confidence: float, delta: float = 0.0) -> dict[str, Any]:
    """「候選 − 對照」的逐題差值，以玩家群集為單位重抽。

    回傳平均差、**未校正**的雙側信賴區間（描述用）與兩個單側 Bootstrap p 值：``p_better``（H0：差值 ≤ 0）、
    ``p_noninferior``（H0：差值 ≤ −delta）。多個候選的判定要對 p 值做 Holm 校正（``judge``），不可直接用區間下限。
    """
    missing = [q for q in diffs if not clusters.get(q)]
    if missing:
        raise R2CalibrationError(f"{len(missing)} 題沒有 cluster_id（例如 {missing[:3]}）")
    groups: dict[str, list[float]] = {}
    for q in sorted(diffs):
        groups.setdefault(clusters[q], []).append(diffs[q])
    keys = sorted(groups)
    sums = np.array([sum(groups[k]) for k in keys])
    cnts = np.array([len(groups[k]) for k in keys], dtype=np.float64)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(keys), size=(n_boot, len(keys)))
    boots = sums[idx].sum(axis=1) / cnts[idx].sum(axis=1)
    alpha = 1.0 - confidence
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    return {"mean_diff": float(sum(diffs.values()) / len(diffs)), "ci_uncorrected": [float(lo), float(hi)],
            "p_better": float((np.sum(boots <= 0) + 1) / (n_boot + 1)),
            "p_noninferior": float((np.sum(boots <= -delta) + 1) / (n_boot + 1)), "delta": delta,
            "n_clusters": len(keys), "n_questions": len(diffs), "n_boot": n_boot, "seed": seed, "confidence": confidence}


def holm(pvals: dict[str, float], alpha: float) -> dict[str, dict[str, Any]]:
    """Holm 逐步校正：調整後 p 值單調不減；調整後 p ≤ alpha 即拒絕該虛無假設。"""
    order = sorted(pvals, key=lambda k: (pvals[k], k))
    m = len(order)
    out, running = {}, 0.0
    for i, k in enumerate(order):
        running = max(running, min(1.0, (m - i) * pvals[k]))
        out[k] = {"p": pvals[k], "p_holm": running, "reject": running <= alpha}
    return out


def judge(diffs_by_candidate: dict[str, dict[str, float]], clusters: dict[str, str], dec: dict[str, Any]
          ) -> dict[str, dict[str, Any]]:
    """§3.6.6 第 3 點：每個候選對對照做分群 Bootstrap；「較優」與「不劣」各自以 Holm 校正（家族＝全部列出的候選）。
    ``ci_uncorrected`` 只供描述：多個候選時不可用它的下限判定不劣。
    """
    stats = {c: cluster_bootstrap(d, clusters, n_boot=dec["n_boot"], seed=dec["bootstrap_seed"],
                                  confidence=dec["confidence"], delta=dec["non_inferiority_delta"])
             for c, d in diffs_by_candidate.items()}
    better = holm({c: s["p_better"] for c, s in stats.items()}, dec["holm_alpha"])
    noninf = holm({c: s["p_noninferior"] for c, s in stats.items()}, dec["holm_alpha"])
    for c, s in stats.items():
        s.update(p_better_holm=better[c]["p_holm"], better=better[c]["reject"],
                 p_noninferior_holm=noninf[c]["p_holm"], non_inferior=noninf[c]["reject"])
    return stats


# --- 設定 -------------------------------------------------------------------

def read_config(path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """讀 ``gate`` 與 ``run`` 兩個區段（都必須是 mapping）。"""
    try:
        cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError) as exc:
        raise R2CalibrationError(f"無法讀取設定 {path}：{exc}") from exc
    gate, run = cfg.get("gate") if isinstance(cfg, dict) else None, cfg.get("run") if isinstance(cfg, dict) else None
    if not isinstance(gate, dict) or not isinstance(run, dict):
        raise R2CalibrationError(f"{path} 需要 gate 與 run 兩個區段")
    return gate, run


def validate_gate(gate: dict[str, Any], candidates: tuple[str, ...] = CANDIDATES, control: str = CONTROL) -> None:
    """判級比較的 gate（R2-08 與沿用它的實驗共用；候選集合不同的實驗傳自己的 ``candidates``／``control``）：
    候選與程式內建的完全相同（含順序、對照在第一個）、校準只用 Calibration、選擇只用 Pilot、判定參數合法。"""
    if list(gate.get("candidates") or []) != list(candidates):
        raise R2CalibrationError(f"gate.candidates 必須正是 {list(candidates)}（對照 {control} 在第一個）")
    data = gate.get("data") or {}
    if data.get("fit_partition") != FIT_PARTITION:
        raise R2CalibrationError(f"校準參數只能在 {FIT_PARTITION!r} 切分估：設定是 {data.get('fit_partition')!r}")
    if data.get("selection_partition") != B.SELECTION_PARTITION:
        raise R2CalibrationError(f"比較只能在 {B.SELECTION_PARTITION!r}：設定是 {data.get('selection_partition')!r}")
    if not isinstance(data.get("class_balanced_fit"), bool):
        raise R2CalibrationError("gate.data.class_balanced_fit 必須是 true／false")
    dec = gate.get("decision") or {}
    for key, typ in (("n_boot", int), ("bootstrap_seed", int)):
        if not isinstance(dec.get(key), typ) or isinstance(dec.get(key), bool) or dec[key] < 1:
            raise R2CalibrationError(f"gate.decision.{key} 必須是正整數")
    for key in ("confidence", "holm_alpha"):
        if not isinstance(dec.get(key), (int, float)) or not 0 < dec[key] < 1:
            raise R2CalibrationError(f"gate.decision.{key} 必須介於 0 與 1")
    if not isinstance(dec.get("non_inferiority_delta"), (int, float)) or dec["non_inferiority_delta"] < 0:
        raise R2CalibrationError("gate.decision.non_inferiority_delta 必須是非負數")


def load_config(path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    """R2-08 的設定：gate 依 ``validate_gate``；run 區段須有含 ``primary`` 的 ``checkpoints``。"""
    gate, run = read_config(path)
    validate_gate(gate)
    ckpts = run.get("checkpoints")
    if not isinstance(ckpts, dict) or not ckpts or run.get("primary") not in ckpts:
        raise R2CalibrationError("run.checkpoints 必須是「標籤: 路徑」且含 run.primary")
    if not isinstance(run.get("workers", 0), int) or run.get("workers", 0) < 0:
        raise R2CalibrationError("run.workers 必須是非負整數")
    return gate, run


# --- 執行 -------------------------------------------------------------------

def _models(run: dict[str, Any], r2_00: Path, cfg: dict[str, Any], device: torch.device
            ) -> tuple[dict[str, torch.nn.Module], dict[str, Any]]:
    """載入各 Checkpoint；best／last 的 SHA-256 必須等於 R2-00 Manifest 的紀錄。R2-00 未訓練完就拒絕。"""
    man = json.loads((r2_00 / "models" / r2_00.name / "checkpoint_manifest.json").read_text(encoding="utf-8"))
    files = man.get("files") or {}
    done = int((files.get("last") or {}).get("epoch", 0))
    if done < int(cfg["epochs"]):
        raise R2CalibrationError(f"R2-00 只完成 {done}／{cfg['epochs']} 個 Epoch：訓練結束後再執行")
    models, info = {}, {}
    for label, path in run["checkpoints"].items():
        p = Path(path)
        if not p.is_file():
            raise R2CalibrationError(f"找不到 Checkpoint {label}：{p}")
        sha = file_sha256(p)
        kind = p.name.removesuffix(".ckpt")
        if p.parent == r2_00 / "models" / r2_00.name and kind in files and files[kind].get("sha256") != sha:
            raise R2CalibrationError(f"{label} 的 SHA-256 與 R2-00 Manifest 不符：Checkpoint 被換過")
        ck = torch.load(p, map_location="cpu", weights_only=True)
        if ck.get("model_id") != r2_00.name:
            raise R2CalibrationError(f"{label} 不是 {r2_00.name} 的 Checkpoint（model_id={ck.get('model_id')!r}）")
        m = B.GoRankNet(cfg["history"], cfg["channels"], cfg["blocks"])
        m.load_state_dict(ck["model"])
        models[label] = m.to(device).eval()
        info[label] = {"path": str(p), "sha256": sha, "epoch": ck.get("epoch"), "kind": ck.get("kind"),
                       "saved_score": ck.get("score")}
    return models, info


def collect_logits(models: dict[str, torch.nn.Module], ds: B.PlanesDataset, *, device: torch.device, batch_size: int,
                   workers: int, precision: str) -> dict[str, np.ndarray]:
    """一次讀過資料、所有模型同時推論。無法解析的局整列為 NaN。"""
    out = {k: np.full((len(ds), len(LEVELS)), np.nan, dtype=np.float32) for k in models}
    loader = B.make_loader(ds, batch_size=batch_size, workers=workers, device=device, shuffle=False)
    with torch.no_grad():
        for x, idx, _ in loader:
            if x is None:
                continue
            xb = x.to(device, non_blocking=True).float()
            for k, m in models.items():
                with B.autocast(device, precision):
                    out[k][idx.numpy()] = m(xb).float().cpu().numpy()
    return out


def _score(rows: list[dict[str, Any]], truth: dict[str, str], n_of: dict[str, int]) -> dict[str, Any]:
    report = score_local.score_r2(rows, [{"question_id": q, "rank": a} for q, a in truth.items()])
    per_q = {r["question_id"]: r["score"] for r in report.per_question}
    by_n: dict[int, list[float]] = {}
    for q, n in n_of.items():
        by_n.setdefault(n, []).append(per_q.get(q, 0.0))           # 未作答計 0（同正式分數）
    pred = {r["question_id"]: RANK_TO_ID[r["pred_rank"]] for r in rows}
    signed = [pred[q] - RANK_TO_ID[truth[q]] for q in pred]
    return {"score": report.score, "violations": list(report.violations), "per_question": per_q,
            "by_num_games": {str(n): float(np.mean(v)) for n, v in sorted(by_n.items())},
            "mean_signed_error_levels": float(np.mean(signed)) if signed else None,
            "pred_level_counts": {lv: sum(1 for v in pred.values() if v == i) for i, lv in enumerate(LEVELS)},
            "diagnostics": report.diagnostics}


def run(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.perf_counter()
    gate, runcfg = load_config(Path(args.config))
    run_dir = Path(args.run_dir)
    if run_dir.exists() and any(run_dir.iterdir()):
        raise R2CalibrationError(f"{run_dir} 已有內容；結果不覆寫，請換目錄")
    r2_00 = Path(runcfg["r2_00_run"])
    cfg = json.loads((r2_00 / "resolved_config.json").read_text(encoding="utf-8"))
    r2_00_man = json.loads((r2_00 / "run_manifest.json").read_text(encoding="utf-8"))
    data = gate["data"]
    split_dir = Path(data["split_dir"])
    split_manifest = json.loads((split_dir / "split_manifest.json").read_text(encoding="utf-8"))
    if split_manifest.get("split_hash") != cfg["split_hash"]:
        raise R2CalibrationError("切分與 R2-00 訓練時不同（split_hash 不符）")
    qdir = Path(data["questions_dir"])
    q_rows, truth, qm = load_questions(qdir, split_manifest)
    if qm.get("partition") != B.SELECTION_PARTITION or qm.get("questions_hash") != cfg["questions_hash"]:
        raise R2CalibrationError("Pilot 題目必須與 R2-00 選 Best 用的同一份（partition／questions_hash 不符）")
    clusters = {a["question_id"]: a.get("cluster_id") for a in
                (json.loads(line) for line in (qdir / ANSWER_KEY).read_text(encoding="utf-8").splitlines() if line)}

    device = B.resolve_device(args.device)
    seed_info = seed_everything(int(cfg["seed"]), deterministic=bool(cfg["deterministic"]))
    models, ck_info = _models(runcfg, r2_00, cfg, device)
    workers = int(runcfg.get("workers", 2))
    batch_size, precision, history = int(cfg["batch_size"]), cfg["precision"], int(cfg["history"])

    # Calibration 切分的棋局（只用來估 T 與 b）
    files = resolve_inputs([args.input])
    _, wanted, _ = load_partition(split_dir, task="r2", data_kind=cfg["data_kind"], partition=FIT_PARTITION, files=files)
    records, sgf = read_partition_games(files, wanted, game_key=False)
    records = [r for r in records if r["rank"] in RANK_TO_ID]
    cal_ds = B.PlanesDataset(B.GameTexts([sgf[(r["source"], r["row"])] for r in records]),
                             np.arange(len(records)), history)
    cal_labels = np.array([RANK_TO_ID[r["rank"]] for r in records], dtype=np.int64)
    del sgf
    t_inf = time.perf_counter()
    cal_logits = collect_logits(models, cal_ds, device=device, batch_size=batch_size, workers=workers, precision=precision)

    games = [(r["question_id"], r[f"sgf_{k}"]) for r in q_rows for k in range(1, r["num_games"] + 1)]
    pilot_ds = B.PlanesDataset(B.GameTexts([g for _, g in games]), np.arange(len(games)), history)
    pilot_logits = collect_logits(models, pilot_ds, device=device, batch_size=batch_size, workers=workers,
                                  precision=precision)
    inference_seconds = time.perf_counter() - t_inf
    owner = np.array([q for q, _ in games])
    n_of = {r["question_id"]: r["num_games"] for r in q_rows}

    dec = gate["decision"]
    results: dict[str, Any] = {}
    for label in models:
        ok = ~np.isnan(cal_logits[label][:, 0])
        params = fit_temp_bias(cal_logits[label][ok], cal_labels[ok], class_balanced=data["class_balanced_fit"])
        params["games_failed"] = int((~ok).sum())
        z = pilot_logits[label]
        q_logits = {r["question_id"]: z[(owner == r["question_id"]) & ~np.isnan(z[:, 0])] for r in q_rows}
        cands = {}
        for cand in CANDIDATES:
            rows, probs = predict(q_logits, cand, params)
            cands[cand] = {**_score(rows, truth, n_of), "rows": rows, "probs": probs}
        control = cands[CONTROL]["per_question"]
        diffs = {cand: {q: cands[cand]["per_question"].get(q, 0.0) - control.get(q, 0.0) for q in truth}
                 for cand in CANDIDATES[1:]}
        results[label] = {"params": params, "candidates": cands, "vs_control": judge(diffs, clusters, dec)}

    run_dir.mkdir(parents=True, exist_ok=True)
    primary = runcfg["primary"]
    for label, res in results.items():
        for cand, c in res["candidates"].items():
            if label == primary:
                pd.DataFrame([{**r, "num_games": n_of[r["question_id"]],
                               **{f"p_{lv}": float(c["probs"][r["question_id"]][i]) for i, lv in enumerate(LEVELS)}}
                              for r in c["rows"]]).to_parquet(run_dir / f"pred_{cand.replace('/', '__')}.parquet",
                                                              index=False)
            del c["rows"], c["probs"]
    control_best = results[primary]["candidates"][CONTROL]["score"]
    r2_00_cmp = json.loads((r2_00 / "comparison.json").read_text(encoding="utf-8")) if (r2_00 / "comparison.json").is_file() else {}
    summary = {
        "run_id": run_dir.name, "experiment_id": "R2-08", "step": "step-01", "r2_08_version": R2_08_VERSION,
        "primary": primary, "control": CONTROL,
        "control_reproduces_r2_00": {"r2_00_final_score": r2_00_cmp.get("final_score"), "this_run": control_best,
                                     "abs_diff": None if r2_00_cmp.get("final_score") is None
                                     else abs(control_best - r2_00_cmp["final_score"])},
        "primary_decision": {c: {k: s[k] for k in ("mean_diff", "ci_uncorrected", "p_better", "p_better_holm", "better",
                                                     "p_noninferior", "p_noninferior_holm", "non_inferior")}
                             for c, s in results[primary]["vs_control"].items()},
        "scores": {label: {c: res["candidates"][c]["score"] for c in CANDIDATES} for label, res in results.items()},
        "checkpoint_epochs": {label: ck_info[label]["epoch"] for label in ck_info},
        "exploratory": True, "metric_version": score_local.METRIC_VERSION, "registry": "not_written"}
    for label, res in results.items():
        for c in res["candidates"].values():
            del c["per_question"]
    man = {"run_id": run_dir.name, "task": "R2", "experiment_id": "R2-08", "step": "step-01",
           "r2_08_version": R2_08_VERSION, "purpose": "R2-00 的機率校準與判級方式比較（探索性，選擇只用 Pilot）",
           "evidence_level": r2_00_man.get("evidence_level"), "r2_00_run": str(r2_00),
           "r2_00_git_commit": r2_00_man.get("git_commit"), "config_file": args.config,
           "config_sha256": file_sha256(Path(args.config)), "checkpoints": ck_info,
           "git_commit": B._git("rev-parse", "HEAD"), "git_dirty": bool(B._git("status", "--porcelain")),
           "metric_version": score_local.METRIC_VERSION, "data_hash": split_manifest.get("data_hash"),
           "split_hash": cfg["split_hash"], "questions_hash": cfg["questions_hash"], "fit_partition": FIT_PARTITION,
           "seed": seed_info, "created_at": utc_now(), "registry": "not_written"}
    B._write_json(run_dir / "run_manifest.json", man)
    B._write_json(run_dir / "environment.json", {**environment(), "device": str(device), "workers": workers})
    B._write_json(run_dir / "results.json", results)
    B._write_json(run_dir / "resource_usage.json", {
        "device": str(device), "wall_seconds_total": round(time.perf_counter() - t0, 2),
        "inference_seconds": round(inference_seconds, 2), "calibration_games": len(cal_ds), "pilot_games": len(pilot_ds),
        "checkpoints": len(models), "workers": workers, "batch_size": batch_size, "precision": precision,
        "peak_gpu_memory_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
        "paid_gpu_cost": 0})
    B._write_json(run_dir / "comparison.json", summary)
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="R2-08/step-01：R2-00 的機率校準與判級方式比較（探索性）")
    ap.add_argument("--config", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--input", default="training", help="官方 train_*.csv 目錄（建立切分時的同一份）")
    ap.add_argument("--device", default="auto")
    args = ap.parse_args(argv)
    try:
        result = run(args)
    except (R2CalibrationError, B.R2BaselineError, BaselineError, AuditInputError) as exc:
        print(json.dumps({"error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
