"""SE 式逐盤面分數的離線判級比較（R2-10／E02 推論窗口、R2-14 聚合、R2-12 執色錨點）。PROJECT_PLAN.md §3.6.4 E02、E04、E07。

不跑模型：讀 ``r2_04_decode`` 判級 Run 已存的逐盤面分數（``scores/``：每局目標玩家每一手剛落子後的分數與手數），
依 gate 事先列出的候選重算 Calibration 的錨點與 Pilot 的題目分數，以 SE 錨點取最近判級。候選寫成 ``窗口/聚合/錨點``：

* **窗口**（哪些盤面進來）：``all``、``skip30``／``skip50``（去掉第 30／50 手以前）、``moves51_150``、``last50``
  （該局目標玩家最後一手往前 50 手內）、``first50``。
* **聚合**（一題 N 局 → 一個分數）：``board_mean``（全部盤面平均，SE 評估法）、``game_mean``（各局先平均、各局等權）、
  ``game_median``（各局平均的中位數）、``game_trim20``（各局平均去掉兩端各 20% 後平均；N＝5 時各去 1 局）。
* **錨點**：``pooled``（各級一個）或 ``by_color``（各級、各執色一個；比賽每題只有一種執色）。
  ``board_mean`` 的錨點＝Calibration **切分**該級（與執色）窗口內全部盤面的平均（SE 法，同 ``r2_04_decode``）；
  其他聚合的錨點＝Calibration **題目**以同一聚合算出的題目分數、該級（與執色）的平均。

對照是 gate 的第一個候選；每個候選與對照在 Pilot 同題配對、以出題玩家分群 Bootstrap，「較優」「不劣」各自 Holm 校正（同 R2-08）。
擬合只用 Calibration，選擇只用 Pilot，結果只寫進本次 Run 目錄（不覆寫）、不寫 Registry。

用法：
    python -m src.t2_strength.r2_offline_decode --config configs/experiments/R2-10.yaml --run-dir exp/t2/runs/<id>
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import yaml

from src.common.event_store import utc_now
from src.common.schema import LEVELS, RANK_TO_ID
from src.t2_strength import r2_00_baseline as B
from src.t2_strength import r2_04_decode as D
from src.t2_strength import r2_08_calibration as C
from src.t2_strength.minimal_baseline import BaselineError, environment, load_questions
from tools import score_local
from tools.dataset_audit import ANSWER_KEY, AuditInputError, file_sha256

R2_OFFLINE_VERSION = "r2_offline_decode.v1"
WINDOWS = ("all", "skip30", "skip50", "moves51_150", "last50", "first50")
AGGREGATIONS = ("board_mean", "game_mean", "game_median", "game_trim20")
ANCHORS = ("pooled", "by_color")
COLORS = ("b", "w")
N_LEVELS = len(LEVELS)
_SHA = re.compile(r"[0-9a-f]{64}")


class R2OfflineError(RuntimeError):
    """設定、輸入或來源 Run 不允許執行。"""


# --- 候選 -------------------------------------------------------------------

def parse_candidate(c: str) -> tuple[str, str, str]:
    parts = str(c).split("/")
    if len(parts) != 3 or parts[0] not in WINDOWS or parts[1] not in AGGREGATIONS or parts[2] not in ANCHORS:
        raise R2OfflineError(f"候選格式為 窗口/聚合/錨點（{WINDOWS}／{AGGREGATIONS}／{ANCHORS}）：{c!r}")
    return parts[0], parts[1], parts[2]


def window_mask(move_no: np.ndarray, offsets: np.ndarray, window: str) -> np.ndarray:
    """每個盤面是否在窗口內。``last50`` 以該局目標玩家最後一手的手數為準。"""
    if window == "all":
        return np.ones(len(move_no), dtype=bool)
    if window in ("skip30", "skip50"):
        return move_no > int(window[4:])
    if window == "moves51_150":
        return (move_no > 50) & (move_no <= 150)
    if window == "first50":
        return move_no <= 50
    if window == "last50":
        gi = np.repeat(np.arange(len(offsets) - 1), np.diff(offsets))
        last = np.zeros(len(offsets) - 1, dtype=np.int64)
        np.maximum.at(last, gi, move_no.astype(np.int64))
        return move_no > last[gi] - 50
    raise R2OfflineError(f"未知的窗口：{window!r}")


def game_stats(values: np.ndarray, offsets: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """每局窗口內盤面的（總和, 個數）。"""
    gi = np.repeat(np.arange(len(offsets) - 1), np.diff(offsets))
    sums = np.bincount(gi[mask], weights=values[mask].astype(np.float64), minlength=len(offsets) - 1)
    counts = np.bincount(gi[mask], minlength=len(offsets) - 1)
    return sums, counts


def aggregate(games: Sequence[int], sums: np.ndarray, counts: np.ndarray, how: str) -> float:
    """一題（局序號清單）→ 題目分數；窗口內沒有任何盤面時為 NaN。"""
    g = np.asarray(games, dtype=np.int64)
    if how == "board_mean":
        n = counts[g].sum()
        return float(sums[g].sum() / n) if n else float("nan")
    ok = counts[g] > 0
    means = sums[g][ok] / counts[g][ok]
    if not len(means):
        return float("nan")
    if how == "game_mean":
        return float(means.mean())
    if how == "game_median":
        return float(np.median(means))
    if how == "game_trim20":
        k = int(np.floor(0.2 * len(means)))
        m = np.sort(means)
        return float(m[k:len(m) - k].mean()) if len(m) > 2 * k else float(m.mean())
    raise R2OfflineError(f"未知的聚合：{how!r}")


def fit_anchors(candidate: str, cal: dict[str, Any], cal_q: dict[str, Any]) -> np.ndarray:
    """錨點陣列 ``(2, 10)``：第 0 維是執色（pooled 時兩列相同）。缺任何一格就報錯（fail closed）。"""
    window, agg, anchor = parse_candidate(candidate)
    out = np.full((len(COLORS), N_LEVELS), np.nan)
    if agg == "board_mean":
        mask = window_mask(cal["move_no"], cal["offsets"], window)
        per_board_lv = np.repeat(cal["levels"], np.diff(cal["offsets"]))
        per_board_col = np.repeat(cal["colors"], np.diff(cal["offsets"]))
        for ci, col in enumerate(COLORS):
            for c in range(N_LEVELS):
                sel = mask & (per_board_lv == c) & ((per_board_col == col) if anchor == "by_color" else True)
                if sel.any():
                    out[ci, c] = cal["values"][sel].astype(np.float64).mean()
    else:
        sums, counts = game_stats(cal["values"], cal["offsets"], window_mask(cal["move_no"], cal["offsets"], window))
        s = np.array([aggregate(g, sums, counts, agg) for g in cal_q["games"]])
        for ci, col in enumerate(COLORS):
            for c in range(N_LEVELS):
                sel = (cal_q["levels"] == c) & ((cal_q["colors"] == col) if anchor == "by_color" else True) & ~np.isnan(s)
                if sel.any():
                    out[ci, c] = s[sel].mean()
    if np.isnan(out).any():
        raise R2OfflineError(f"{candidate}：Calibration 有等級（或執色）沒有任何資料，無法估錨點")
    return out


def predict(candidate: str, anchors: np.ndarray, pil: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
    """Pilot 題目 → （題目分數, 等級序號；題目在窗口內沒有盤面時為 -1）。"""
    window, agg, _ = parse_candidate(candidate)
    sums, counts = game_stats(pil["values"], pil["offsets"], window_mask(pil["move_no"], pil["offsets"], window))
    s = np.array([aggregate(g, sums, counts, agg) for g in pil["games"]])
    ci = np.array([COLORS.index(c) for c in pil["colors"]])
    pred = np.full(len(s), -1, dtype=np.int64)
    ok = ~np.isnan(s)
    pred[ok] = np.argmin(np.abs(s[ok, None] - anchors[ci[ok]]), axis=1)
    return s, pred


# --- 設定 -------------------------------------------------------------------

def load_config(path: Path) -> dict[str, Any]:
    """回傳 gate（另加 ``experiment_id``：設定檔最上層的實驗編號）。"""
    gate, _run = C.read_config(path)
    cands = gate.get("candidates")
    if not isinstance(cands, list) or len(cands) < 2 or len(set(cands)) != len(cands):
        raise R2OfflineError("gate.candidates 必須是至少兩個、互不重複的候選（第一個是對照）")
    for c in cands:
        parse_candidate(c)
    if gate.get("control") != cands[0]:
        raise R2OfflineError("gate.control 必須等於 gate.candidates 的第一個")
    C.validate_gate(gate, tuple(cands), cands[0])
    if gate.get("metric_version") != score_local.METRIC_VERSION:
        raise R2OfflineError(f"gate.metric_version 必須是 {score_local.METRIC_VERSION!r}")
    src = gate.get("source") or {}
    if not isinstance(src.get("run"), str) or not isinstance(src.get("model_sha256"), str) \
            or not _SHA.fullmatch(src["model_sha256"]):
        raise R2OfflineError("gate.source 需要 run（r2_04_decode 的 Run 目錄）與 model_sha256（64 位小寫十六進位）")
    for k in ("split_dir", "questions_dir", "calibration_questions_dir"):
        if not isinstance(gate["data"].get(k), str):
            raise R2OfflineError(f"gate.data.{k} 必須是路徑字串")
    top = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(top.get("experiment_id"), str) or not re.fullmatch(r"R2-\d{2}", top["experiment_id"]):
        raise R2OfflineError("設定檔最上層需要 experiment_id（例如 R2-10）")
    return {**gate, "experiment_id": top["experiment_id"]}


# --- 執行 -------------------------------------------------------------------

def _answer_key(qdir: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in (qdir / ANSWER_KEY).read_text(encoding="utf-8").splitlines() if line]


def load_inputs(gate: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    """來源 Run 的逐盤面分數＋題目。核對來源 Run 的模型、切分與兩份題目都和 gate 相同。"""
    data, src = gate["data"], Path(gate["source"]["run"])
    try:
        man = json.loads((src / "run_manifest.json").read_text(encoding="utf-8"))
        cz, pz = np.load(src / "scores" / "calibration_partition.npz"), np.load(src / "scores" / "pilot_questions.npz")
        cg = pd.read_parquet(src / "scores" / "calibration_partition_games.parquet")
        pg = pd.read_parquet(src / "scores" / "pilot_questions_games.parquet")
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        raise R2OfflineError(f"讀不到來源 Run 的逐盤面分數 {src}：{exc}") from exc
    if (man.get("model") or {}).get("sha256") != gate["source"]["model_sha256"]:
        raise R2OfflineError("來源 Run 的模型 SHA-256 與 gate 不符：分數不是 gate 指定的模型算的")
    split_dir = Path(data["split_dir"])
    split_manifest = json.loads((split_dir / "split_manifest.json").read_text(encoding="utf-8"))
    q_rows, truth, qm = load_questions(Path(data["questions_dir"]), split_manifest)
    c_rows, c_truth, cqm = load_questions(Path(data["calibration_questions_dir"]), split_manifest)
    if qm.get("partition") != B.SELECTION_PARTITION or cqm.get("partition") != C.FIT_PARTITION:
        raise R2OfflineError("比較只能用 pilot 題目、錨點擬合只能用 calibration 題目")
    if (man.get("split_hash"), man.get("questions_hash"), man.get("calibration_questions_hash")) != \
            (split_manifest.get("split_hash"), qm.get("questions_hash"), cqm.get("questions_hash")):
        raise R2OfflineError("來源 Run 的切分或題目與 gate 不同（split_hash／questions_hash 不符）")
    # Pilot：分數依 questions.csv 的題目順序、每題 sgf_1…sgf_N 串接（r2_04_decode 的寫法）
    qid = pg["question_id"].to_numpy()
    if len(qid) != len(pz["offsets"]) - 1 or len(cg) != len(cz["offsets"]) - 1:
        raise R2OfflineError("逐盤面分數的局數與局表不一致")
    start, games = 0, []
    for r in q_rows:
        n = r["num_games"]
        if list(qid[start:start + n]) != [r["question_id"]] * n:
            raise R2OfflineError(f"Pilot 分數的局順序與題目檔不符（{r['question_id']}）")
        games.append(list(range(start, start + n)))
        start += n
    pil = {"values": pz["values"], "move_no": pz["move_no"], "offsets": pz["offsets"], "games": games,
           "qids": [r["question_id"] for r in q_rows], "n": np.array([r["num_games"] for r in q_rows]),
           "colors": [r["color_1"].strip().lower() for r in q_rows]}
    pos = {(s, int(rw)): i for i, (s, rw) in enumerate(zip(cg["source"], cg["row"]))}
    cal = {"values": cz["values"], "move_no": cz["move_no"], "offsets": cz["offsets"],
           "levels": np.array([RANK_TO_ID[r] for r in cg["rank"]]), "colors": np.array([c.strip().lower() for c in cg["color"]])}
    cal_games, cal_lv, cal_col = [], [], []
    for a in _answer_key(Path(data["calibration_questions_dir"])):
        try:
            cal_games.append([pos[(g["source"], int(g["row"]))] for g in a["games"]])
        except KeyError as exc:
            raise R2OfflineError(f"校準題目 {a['question_id']} 的棋局不在來源 Run 的 Calibration 分數裡") from exc
        cal_lv.append(RANK_TO_ID[a["answer"]])
        cal_col.append(str(a.get("color", "")).strip().lower())
    cal_q = {"games": cal_games, "levels": np.array(cal_lv), "colors": np.array(cal_col)}
    if set(cal_q["colors"]) - set(COLORS) or set(pil["colors"]) - set(COLORS):
        raise R2OfflineError("題目的執色只能是 B 或 W")
    clusters = {a["question_id"]: a.get("cluster_id") for a in _answer_key(Path(data["questions_dir"]))}
    meta = {"split_manifest": split_manifest, "qm": qm, "cqm": cqm, "source_manifest": man, "truth": truth,
            "clusters": clusters}
    return cal, cal_q, pil, meta


def run(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.perf_counter()
    cfg_path = Path(args.config)
    gate = load_config(cfg_path)
    run_dir = Path(args.run_dir)
    if run_dir.exists() and any(run_dir.iterdir()):
        raise R2OfflineError(f"{run_dir} 已有內容；結果不覆寫，請換目錄")
    cal, cal_q, pil, meta = load_inputs(gate)
    truth, clusters = meta["truth"], meta["clusters"]
    n_of = dict(zip(pil["qids"], pil["n"].tolist()))
    cands: dict[str, Any] = {}
    anchors_out, preds = {}, {}
    for cand in gate["candidates"]:
        a = fit_anchors(cand, cal, cal_q)
        s, pred = predict(cand, a, pil)
        anchors_out[cand] = {"b": a[0].tolist(), "w": a[1].tolist()}
        preds[cand] = (s, pred)
        rows = [{"question_id": q, "pred_rank": LEVELS[int(p)]} for q, p in zip(pil["qids"], pred) if p >= 0]
        cands[cand] = {**C._score(rows, truth, n_of), "questions_without_boards": int((pred < 0).sum())}
    control = gate["candidates"][0]
    base = cands[control]["per_question"]
    diffs = {c: {q: cands[c]["per_question"].get(q, 0.0) - base.get(q, 0.0) for q in truth} for c in gate["candidates"][1:]}
    vs_control = C.judge(diffs, clusters, gate["decision"])
    run_dir.mkdir(parents=True, exist_ok=True)
    for cand, (s, pred) in preds.items():
        pd.DataFrame([{"question_id": q, "pred_rank": LEVELS[int(p)], "num_games": int(n), "score": float(v)}
                      for q, p, n, v in zip(pil["qids"], pred, pil["n"], s) if p >= 0]).to_parquet(
            run_dir / f"pred_{cand.replace('/', '__')}.parquet", index=False)
    for c in cands.values():
        del c["per_question"]
    src_man = meta["source_manifest"]
    summary = {
        "run_id": run_dir.name, "experiment_id": gate["experiment_id"], "r2_offline_version": R2_OFFLINE_VERSION,
        "source_run": gate["source"]["run"], "model": src_man.get("model"), "control": control,
        "scores": {c: cands[c]["score"] for c in gate["candidates"]},
        "by_num_games": {c: cands[c]["by_num_games"] for c in gate["candidates"]},
        "best_on_pilot": max(gate["candidates"], key=lambda c: (cands[c]["score"], -gate["candidates"].index(c))),
        "decision_vs_control": {c: {k: s[k] for k in ("mean_diff", "ci_uncorrected", "p_better", "p_better_holm", "better",
                                                     "p_noninferior", "p_noninferior_holm", "non_inferior")}
                                for c, s in vs_control.items()},
        "exploratory": True, "metric_version": score_local.METRIC_VERSION, "registry": "not_written"}
    evidence = src_man.get("evidence_level", "L2")
    man = {"run_id": run_dir.name, "task": "R2", "experiment_id": summary["experiment_id"], "r2_offline_version": R2_OFFLINE_VERSION,
           "purpose": "離線判級比較（不跑模型；擬合只用 Calibration、選擇只用 Pilot；探索性）", "evidence_level": evidence,
           "source_run": gate["source"]["run"], "source_model_sha256": gate["source"]["model_sha256"],
           "config_file": args.config, "config_sha256": file_sha256(cfg_path), "git_commit": B._git("rev-parse", "HEAD"),
           "git_dirty": bool(B._git("status", "--porcelain")), "metric_version": score_local.METRIC_VERSION,
           "data_hash": meta["split_manifest"].get("data_hash"), "split_hash": meta["split_manifest"].get("split_hash"),
           "questions_hash": meta["qm"].get("questions_hash"), "calibration_questions_hash": meta["cqm"].get("questions_hash"),
           "fit_partition": C.FIT_PARTITION, "selection_partition": B.SELECTION_PARTITION, "created_at": utc_now(),
           "registry": "not_written"}
    B._write_json(run_dir / "run_manifest.json", man)
    B._write_json(run_dir / "environment.json", environment())
    B._write_json(run_dir / "anchors.json", anchors_out)
    B._write_json(run_dir / "results.json", {"candidates": cands, "vs_control": vs_control})
    B._write_json(run_dir / "resource_usage.json", {"device": "cpu", "wall_seconds_total": round(time.perf_counter() - t0, 2),
                                                    "paid_gpu_cost": 0})
    B._write_json(run_dir / "comparison.json", summary)
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="SE 式逐盤面分數的離線判級比較（窗口、聚合、執色錨點）")
    ap.add_argument("--config", required=True)
    ap.add_argument("--run-dir", required=True)
    args = ap.parse_args(argv)
    try:
        result = run(args)
    except (R2OfflineError, C.R2CalibrationError, D.R2DecodeError, B.R2BaselineError, BaselineError, AuditInputError) as exc:
        print(json.dumps({"error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
