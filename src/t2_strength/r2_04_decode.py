"""R2-04/step-02：SE 式逐盤面分數的判級（E04 第二步；含 R2-12 校準方法比較與 R2-08 的期望分數判級）。
PROJECT_PLAN.md §3.6「Strength Estimator 式排序」（判級 B1）、E04 C／D、§3.6.6。

* **逐盤面分數**：``gate.model`` 凍結的 R2-04 Checkpoint（核對 SHA-256、特徵版本與切分），對每局目標玩家**全部**落子
  （剛落子後的盤面，同 step-01）算分數並存檔（``scores/``：每局分數依手順串接＋offsets＋手數），供 E02 窗口、E07 聚合離線重算。
  算三份：Calibration 切分全部棋局、Calibration 題目（取自前者）、Pilot 題目（只讀 ``questions.csv``，不讀答案）。
  step-17（``--tta 8``，R2-TODO-08）：每個盤面套 8 種 D4 對稱（定義同訓練增強 ``r2_04_se.symmetry``）各算一次、取平均；
  預設 1＝不做，結果與 step-16 之前逐位元相同。
* **題目分數**：一題 N 局全部目標落子盤面的分數平均（SE 評估法；``gate.question_score: board_mean``）。
* **判級方式**（``gate.candidates`` 事先列出；參數只在 Calibration 擬合，選擇只用 Pilot）：

  - ``anchor_nearest``（對照，SE 法）：每級錨點＝Calibration **切分**該級全部盤面分數的平均，判為最近的錨點。
  - ``equal_bins``（負面對照）：Calibration 題目分數最小～最大等分 10 段。
  - ``quantile``：Calibration 題目分數的分位數（第 k/10，各級等權）當 9 個閾值。
  - ``isotonic``：Calibration 題目上「等級序號 ~ 分數」的單調（不減）迴歸（PAV，各級等權），四捨五入成等級。
  - ``threshold_opt``：9 個遞增閾值，以座標上升最大化 Calibration 題目上各級等權的正式分數（起點＝``quantile`` 的閾值）。
  - ``gauss/argmax``、``gauss/expected_score``：每級題目分數為常態分布（平均依等級、變異數依等級與題目局數 N），
    以均勻先驗（``class_balanced_fit: false`` 時用 Calibration 題目的等級比例）求後驗，接 R2-08 的 argmax／期望分數判級。

* **判定**（同 R2-08）：每個候選與對照在 Pilot 同題配對、以出題玩家分群 Bootstrap；「較優」「不劣」各自 Holm 校正。
  另與 ``gate.reference``（R2-00＋R2-08 的一個判級）同題配對**只作描述**：冒煙模型不做跨模型選擇。

紀律：結果只寫進本次 Run 目錄（不覆寫）；不寫 Registry。

用法：
    python -m src.t2_strength.r2_04_decode --config configs/experiments/R2-04-decode.yaml --run-dir exp/t2/runs/<id>
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import torch

from src.common.event_store import utc_now
from src.common.schema import LEVELS, RANK_TO_ID
from src.common.trainer import seed_everything
from src.t2_strength import r2_00_baseline as B
from src.t2_strength import r2_04_se as S
from src.t2_strength import r2_08_calibration as C
from src.t2_strength.minimal_baseline import BaselineError, environment, load_questions
from tools import score_local
from tools.dataset_audit import (ANSWER_KEY, AuditInputError, file_sha256, load_partition, read_partition_games,
                                 resolve_inputs)

R2_04_DECODE_VERSION = "r2_04_decode.v1"
CANDIDATES = ("anchor_nearest", "equal_bins", "quantile", "isotonic", "threshold_opt", "gauss/argmax",
              "gauss/expected_score")
CONTROL = "anchor_nearest"
FIT_PARTITION = C.FIT_PARTITION
N_LEVELS = len(LEVELS)
# 正式 R2 計分：猜中 1、相鄰一級 e^-1、其他 0（SCORE[猜的, 正解]）
SCORE = np.array([[1.0 if i == j else C.NEIGHBOR_WEIGHT if abs(i - j) == 1 else 0.0 for j in range(N_LEVELS)]
                  for i in range(N_LEVELS)])


class R2DecodeError(RuntimeError):
    """設定、輸入或模型 Run 的狀態不允許執行。"""


# --- 逐盤面分數 -------------------------------------------------------------

@dataclass
class BoardScores:
    """每局目標玩家全部落子的分數（依手順串接）：第 i 局是 ``values[offsets[i]:offsets[i+1]]``，手數在 ``move_no``。"""
    values: np.ndarray
    move_no: np.ndarray
    offsets: np.ndarray

    def __len__(self) -> int:
        return len(self.offsets) - 1

    def game(self, i: int) -> np.ndarray:
        return self.values[self.offsets[i]:self.offsets[i + 1]]

    def n_boards(self) -> np.ndarray:
        return np.diff(self.offsets)

    def game_means(self) -> np.ndarray:
        n = self.n_boards()
        cs = np.concatenate([[0.0], np.cumsum(self.values.astype(np.float64))])
        sums = cs[self.offsets[1:]] - cs[self.offsets[:-1]]
        return np.where(n > 0, sums / np.maximum(n, 1), np.nan)

    def save(self, path: Path) -> None:
        np.savez(path, values=self.values, move_no=self.move_no, offsets=self.offsets)


class BoardDataset(torch.utils.data.Dataset):
    """一局 → ``(序號, 目標玩家每手剛落子後的盤面 (n,18,19,19) uint8, 手數 (n,))``；無法解析或沒有目標落子時後兩項為 None。"""

    def __init__(self, texts: B.GameTexts, colors: Sequence[str], features: Sequence[str] = ()):
        if len(texts) != len(colors):
            raise R2DecodeError("棋譜與執色筆數不同")
        self.texts, self.colors = texts, [c.strip().lower() for c in colors]
        self.features = S.normalize_features(features)      # step-19：與模型訓練時相同的輸入特徵層

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, i: int):
        g = S._game(self.texts[i], self.colors[i])
        if g is None:
            return i, None, None
        states, _, moves = g
        x = np.stack([S.score_state(states, m, self.colors[i], self.features) for m in moves])
        return i, torch.from_numpy(x), torch.tensor(moves, dtype=torch.int16)


def _items(batch: list) -> list:
    return batch


TTA_CHOICES = (1, S.N_SYMMETRIES)


def symmetry_t(x: torch.Tensor, k: int) -> torch.Tensor:
    """``r2_04_se.symmetry`` 的 Tensor 版：最後兩維旋轉 k mod 4 次 90°，k ≥ 4 再左右翻轉。"""
    x = torch.rot90(x, k % 4, dims=(-2, -1))
    return torch.flip(x, dims=(-1,)) if k >= 4 else x


@torch.no_grad()
def board_scores(model: S.SENet, texts: B.GameTexts, colors: Sequence[str], *, device: torch.device, precision: str,
                 workers: int, games_per_batch: int, batch_boards: int, tta: int = 1,
                 features: Sequence[str] = ()) -> BoardScores:
    """評估模式（BatchNorm 用訓練時的移動平均），所以每個盤面的分數與同批次放了哪些盤面無關。
    ``tta`` 個對稱各算一次分數再平均（1＝原盤面，與 step-17 之前相同）；``features``＝模型的輸入特徵（step-19）。"""
    if tta not in TTA_CHOICES:
        raise R2DecodeError(f"tta 只能是 {TTA_CHOICES}：{tta!r}")
    model.eval()
    ds = BoardDataset(texts, colors, features)
    extra: dict[str, Any] = {"persistent_workers": False, "prefetch_factor": 2} if workers > 0 else {}
    loader = torch.utils.data.DataLoader(ds, batch_size=games_per_batch, shuffle=False, num_workers=workers,
                                         collate_fn=_items, pin_memory=device.type == "cuda", **extra)
    vals: list[np.ndarray | None] = [None] * len(ds)
    moves: list[np.ndarray | None] = [None] * len(ds)
    for items in loader:
        ok = [(i, x, m) for i, x, m in items if x is not None]
        if not ok:
            continue
        x = torch.cat([x for _, x, _ in ok])
        out = []
        for k in range(0, len(x), batch_boards):
            xb = x[k:k + batch_boards].to(device, non_blocking=True).float()
            if tta == 1:
                with B.autocast(device, precision):
                    out.append(model.score(xb).float().cpu())
                continue
            acc = torch.zeros(len(xb), dtype=torch.float32, device=xb.device)
            for j in range(tta):
                with B.autocast(device, precision):
                    acc += model.score(symmetry_t(xb, j).contiguous()).float()
            out.append((acc / tta).cpu())
        s = torch.cat(out).numpy().astype(np.float32)
        pos = 0
        for i, xi, m in ok:
            vals[i], moves[i] = s[pos:pos + len(xi)], m.numpy()
            pos += len(xi)
    lengths = np.array([0 if v is None else len(v) for v in vals], dtype=np.int64)
    present = [v for v in vals if v is not None]
    return BoardScores(values=np.concatenate(present) if present else np.zeros(0, np.float32),
                       move_no=np.concatenate([m for m in moves if m is not None]) if present else np.zeros(0, np.int16),
                       offsets=np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64))


def question_score(bs: BoardScores, games: Sequence[int]) -> float:
    """一題 N 局全部目標落子盤面的平均（SE 評估法）；沒有任何盤面時為 NaN。"""
    v = np.concatenate([bs.game(i) for i in games]) if games else np.zeros(0)
    return float(v.astype(np.float64).mean()) if len(v) else float("nan")


# --- 判級方式 ---------------------------------------------------------------

def class_weights(y: np.ndarray, balanced: bool) -> np.ndarray:
    counts = np.bincount(y, minlength=N_LEVELS)
    if (counts == 0).any():
        raise R2DecodeError(f"Calibration 題目缺等級：{[LEVELS[i] for i in range(N_LEVELS) if counts[i] == 0]}")
    return 1.0 / counts[y] if balanced else np.ones(len(y))


def level_anchors(bs: BoardScores, levels: np.ndarray) -> np.ndarray:
    """每級錨點＝該級全部盤面分數的平均（SE 評估法；盤面等權）。"""
    per_board = np.repeat(levels, bs.n_boards())
    out = np.array([bs.values[per_board == c].astype(np.float64).mean() if np.any(per_board == c) else np.nan
                    for c in range(N_LEVELS)])
    if np.isnan(out).any():
        raise R2DecodeError(f"Calibration 切分有等級沒有任何盤面：{[LEVELS[c] for c in np.flatnonzero(np.isnan(out))]}")
    return out


def decode_nearest(s: np.ndarray, anchors: np.ndarray) -> np.ndarray:
    return np.argmin(np.abs(s[:, None] - anchors[None, :]), axis=1)


def decode_thresholds(s: np.ndarray, t: np.ndarray) -> np.ndarray:
    """``t`` 為 9 個遞增閾值：分數 ≥ t_k 就高於第 k 級。"""
    return np.searchsorted(t, s, side="right")


def equal_bin_edges(s: np.ndarray) -> np.ndarray:
    lo, hi = float(s.min()), float(s.max())
    return lo + (hi - lo) * np.arange(1, N_LEVELS) / N_LEVELS


def quantile_edges(s: np.ndarray, w: np.ndarray) -> np.ndarray:
    """加權分位數：累積權重首次達到 k/10 的分數與下一個分數的中點（k = 1…9；容許浮點誤差 1e-12）。"""
    o = np.argsort(s, kind="stable")
    xs, cw = s[o], np.cumsum(w[o]) / w.sum()
    out = []
    for k in range(1, N_LEVELS):
        j = min(int(np.searchsorted(cw, k / N_LEVELS - 1e-12, side="left")), len(xs) - 1)
        out.append((xs[j] + xs[j + 1]) / 2 if j + 1 < len(xs) else xs[j])
    return np.array(out)


def isotonic_fit(s: np.ndarray, y: np.ndarray, w: np.ndarray) -> dict[str, list[float]]:
    """加權 PAV：等級序號對分數的不減迴歸。回傳各區塊的右端分數與擬合值（階梯函數）。
    同分的題目先合併成一點（權重加總、等級取加權平均），結果才與題目順序無關。"""
    xs, inv = np.unique(s, return_inverse=True)
    ws = np.bincount(inv, weights=w)
    ys = np.bincount(inv, weights=w * y) / ws
    vals: list[float] = []
    wts: list[float] = []
    right: list[float] = []
    for xi, yi, wi in zip(xs, ys, ws):
        vals.append(float(yi))
        wts.append(float(wi))
        right.append(float(xi))
        while len(vals) > 1 and vals[-2] > vals[-1]:
            v2, w2, r2 = vals.pop(), wts.pop(), right.pop()
            v1, w1 = vals.pop(), wts.pop()
            right.pop()
            vals.append((v1 * w1 + v2 * w2) / (w1 + w2))
            wts.append(w1 + w2)
            right.append(r2)
    return {"right": right, "value": vals}


def decode_isotonic(s: np.ndarray, fit: dict[str, list[float]]) -> np.ndarray:
    right, value = np.asarray(fit["right"]), np.asarray(fit["value"])
    b = np.minimum(np.searchsorted(right, s, side="left"), len(right) - 1)
    return np.clip(np.floor(value[b] + 0.5), 0, N_LEVELS - 1).astype(np.int64)


def threshold_objective(s: np.ndarray, y: np.ndarray, w: np.ndarray, t: np.ndarray) -> float:
    return float((w * SCORE[decode_thresholds(s, t), y]).sum() / w.sum())


def optimize_thresholds(s: np.ndarray, y: np.ndarray, w: np.ndarray, init: np.ndarray, *, max_sweeps: int
                        ) -> tuple[np.ndarray, dict[str, Any]]:
    """座標上升：每次只動一個閾值 t_k，只影響分數落在 [t_{k-1}, t_{k+1}) 的題目（判為 k 或 k+1），
    在這些題目排序後的所有切點中取目標最高者（平手時保留原位，再平手取最左），新閾值放在相鄰兩個分數的中點。
    目標不減；某一輪沒有任何閾值改變就停。結果只由輸入決定。"""
    o = np.argsort(s, kind="stable")
    s, y, w = s[o], y[o], w[o]
    t = np.sort(np.asarray(init, dtype=np.float64))
    history = [threshold_objective(s, y, w, t)]
    sweeps = 0
    for sweeps in range(1, max_sweeps + 1):
        changed = False
        for k in range(N_LEVELS - 1):
            lo = t[k - 1] if k > 0 else -np.inf
            hi = t[k + 1] if k < N_LEVELS - 2 else np.inf
            i0, i1 = int(np.searchsorted(s, lo, side="left")), int(np.searchsorted(s, hi, side="left"))
            if i1 <= i0:
                continue
            ss, yy, ww = s[i0:i1], y[i0:i1], w[i0:i1]
            a, b = ww * SCORE[k, yy], ww * SCORE[k + 1, yy]
            f = np.concatenate([[0.0], np.cumsum(a)]) + np.concatenate([[b.sum()], b.sum() - np.cumsum(b)])
            valid = np.ones(len(f), dtype=bool)
            valid[1:-1] = ss[1:] > ss[:-1]                 # 同分的題目不能被閾值分開
            cur = int(np.searchsorted(ss, t[k], side="left"))
            best = cur if valid[cur] else None
            for j in np.flatnonzero(valid):
                if best is None or f[j] > f[best] + 1e-12:
                    best = int(j)
            if best == cur:
                continue
            if 0 < best < len(ss):
                new = (ss[best - 1] + ss[best]) / 2
            elif best == 0:
                new = lo if np.isfinite(lo) else ss[0] - 1.0
            else:
                new = hi if np.isfinite(hi) else ss[-1] + 1.0
            t[k] = new
            changed = True
        history.append(threshold_objective(s, y, w, t))
        if history[-1] < history[-2] - 1e-12:
            raise R2DecodeError("閾值最佳化的目標下降：實作錯誤")
        if not changed:
            break
    return t, {"objective_start": history[0], "objective_end": history[-1], "sweeps": sweeps,
               "converged": not changed}


def fit_gauss(s: np.ndarray, y: np.ndarray, n: np.ndarray, *, balanced: bool, min_per_cell: int) -> dict[str, Any]:
    """每級平均＝該級題目分數平均；變異數依（等級, 局數 N）分格估（ddof=1），每格至少 ``min_per_cell`` 題。"""
    mean = np.array([s[y == c].mean() for c in range(N_LEVELS)])
    var: dict[str, list[float]] = {}
    for nn in sorted(set(n.tolist())):
        cell = []
        for c in range(N_LEVELS):
            v = s[(y == c) & (n == nn)]
            if len(v) < min_per_cell:
                raise R2DecodeError(f"常態分布的變異數要每格至少 {min_per_cell} 題：{LEVELS[c]}、N={nn} 只有 {len(v)} 題")
            cell.append(float(max(v.var(ddof=1), 1e-12)))
        var[str(nn)] = cell
    counts = np.bincount(y, minlength=N_LEVELS).astype(np.float64)
    prior = np.full(N_LEVELS, 1.0 / N_LEVELS) if balanced else counts / counts.sum()
    return {"mean": mean.tolist(), "var_by_num_games": var, "prior": prior.tolist(), "min_per_cell": min_per_cell}


def gauss_probs(s: np.ndarray, n: np.ndarray, g: dict[str, Any]) -> np.ndarray:
    mean, prior = np.asarray(g["mean"]), np.asarray(g["prior"])
    missing = sorted({int(v) for v in n} - {int(k) for k in g["var_by_num_games"]})
    if missing:
        raise R2DecodeError(f"Calibration 題目沒有局數 {missing} 的題目，無法估該局數的變異數")
    var = np.array([g["var_by_num_games"][str(int(v))] for v in n], dtype=np.float64).reshape(-1, N_LEVELS)  # 0 題時仍是 (0, 10)
    logp = -0.5 * np.log(2 * np.pi * var) - (s[:, None] - mean[None, :]) ** 2 / (2 * var) + np.log(prior)[None, :]
    logp -= logp.max(axis=1, keepdims=True)
    p = np.exp(logp)
    return p / p.sum(axis=1, keepdims=True)


def fit_all(cal_bs: BoardScores, cal_levels: np.ndarray, s: np.ndarray, y: np.ndarray, n: np.ndarray, *,
            balanced: bool, max_sweeps: int, min_per_cell: int) -> dict[str, Any]:
    """全部判級方式的參數；只用 Calibration（切分的盤面＋題目）。分數為 NaN 的題目不參與擬合。"""
    ok = ~np.isnan(s)
    s, y, n = s[ok], y[ok], n[ok]
    w = class_weights(y, balanced)
    q = quantile_edges(s, w)
    t, info = optimize_thresholds(s, y, w, q, max_sweeps=max_sweeps)
    return {"anchors": level_anchors(cal_bs, cal_levels).tolist(), "equal_bins": equal_bin_edges(s).tolist(),
            "quantile": q.tolist(), "isotonic": isotonic_fit(s, y, w), "threshold_opt": t.tolist(),
            "threshold_opt_info": info,
            "gauss": fit_gauss(s, y, n, balanced=balanced, min_per_cell=min_per_cell),
            "n_questions": int(len(s)), "questions_without_boards": int((~ok).sum()), "class_balanced": balanced}


def predict(candidate: str, params: dict[str, Any], s: np.ndarray, n: np.ndarray
            ) -> tuple[np.ndarray, np.ndarray | None]:
    """題目分數 → 等級序號（分數為 NaN 的題目為 -1，不作答）；``gauss/*`` 另回傳十級機率。"""
    ok = ~np.isnan(s)
    pred = np.full(len(s), -1, dtype=np.int64)
    probs = None
    x = s[ok]
    if candidate == "anchor_nearest":
        pred[ok] = decode_nearest(x, np.asarray(params["anchors"]))
    elif candidate in ("equal_bins", "quantile", "threshold_opt"):
        pred[ok] = decode_thresholds(x, np.asarray(params[candidate]))
    elif candidate == "isotonic":
        pred[ok] = decode_isotonic(x, params["isotonic"])
    elif candidate.startswith("gauss/"):
        probs = np.full((len(s), N_LEVELS), np.nan)
        probs[ok] = gauss_probs(x, n[ok], params["gauss"])
        pred[ok] = [C.decode(p, candidate.split("/", 1)[1]) for p in probs[ok]]
    else:
        raise R2DecodeError(f"未知的判級方式：{candidate!r}")
    return pred, probs


# --- 設定 -------------------------------------------------------------------

RUN_KEYS = {"input": str, "data_kind": str, "workers": int, "games_per_batch": int, "batch_boards": int}
_SHA = re.compile(r"[0-9a-f]{64}")


def load_config(path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    gate, run = C.read_config(path)
    C.validate_gate(gate, CANDIDATES, CONTROL)
    if gate.get("control") != CONTROL:
        raise R2DecodeError(f"gate.control 必須是 {CONTROL!r}")
    if gate.get("metric_version") != score_local.METRIC_VERSION:
        raise R2DecodeError(f"gate.metric_version 必須是 {score_local.METRIC_VERSION!r}")
    if gate.get("question_score") != "board_mean":
        raise R2DecodeError("gate.question_score 只支援 board_mean（一題全部目標落子盤面的平均）")
    model = gate.get("model") or {}
    if not isinstance(model.get("run"), str) or model.get("checkpoint") not in ("last", "best") \
            or not isinstance(model.get("sha256"), str) or not _SHA.fullmatch(model["sha256"]):
        raise R2DecodeError("gate.model 需要 run（Run 目錄）、checkpoint（last／best）、sha256（64 位小寫十六進位）")
    data = gate["data"]
    for k in ("split_dir", "questions_dir", "calibration_questions_dir"):
        if not isinstance(data.get(k), str):
            raise R2DecodeError(f"gate.data.{k} 必須是路徑字串")
    ref = gate.get("reference") or {}
    if not isinstance(ref.get("run"), str) or ref.get("candidate") not in C.CANDIDATES:
        raise R2DecodeError(f"gate.reference 需要 run 與 candidate（{list(C.CANDIDATES)} 之一）")
    for sec, key, low in (("threshold_opt", "max_sweeps", 1), ("gauss", "min_questions_per_cell", 2)):
        v = (gate.get(sec) or {}).get(key)
        if not isinstance(v, int) or isinstance(v, bool) or v < low:
            raise R2DecodeError(f"gate.{sec}.{key} 必須是 ≥ {low} 的整數")
    unknown = sorted(set(run) - set(RUN_KEYS))
    if unknown:
        raise R2DecodeError(f"run 有不認得的鍵：{unknown}")
    for k, typ in RUN_KEYS.items():
        if not isinstance(run.get(k), typ) or isinstance(run.get(k), bool):
            raise R2DecodeError(f"run.{k} 型別應為 {typ.__name__}：{run.get(k)!r}")
    if run["data_kind"] not in ("real", "synthetic"):
        raise R2DecodeError("run.data_kind 只能是 real 或 synthetic")
    if run["workers"] < 0 or run["games_per_batch"] < 1 or run["batch_boards"] < 1:
        raise R2DecodeError("run.workers 不可為負；games_per_batch、batch_boards 須為正")
    return gate, run


# --- 執行 -------------------------------------------------------------------

def load_model(spec: dict[str, Any], split_manifest: dict[str, Any], device: torch.device
               ) -> tuple[S.SENet, dict[str, Any], dict[str, Any]]:
    """凍結的 R2-04 Checkpoint：SHA-256 必須等於 gate 與 Checkpoint Manifest 的紀錄；特徵版本與切分必須相同。"""
    run_dir = Path(spec["run"])
    mdir = run_dir / "models" / run_dir.name
    try:
        man = json.loads((mdir / "checkpoint_manifest.json").read_text(encoding="utf-8"))
        cfg = json.loads((run_dir / "resolved_config.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise R2DecodeError(f"讀不到模型 Run 的紀錄 {run_dir}：{exc}") from exc
    snap = spec.get("snapshot")
    if snap is None:
        p = mdir / f"{spec['checkpoint']}.ckpt"
        recorded = ((man.get("files") or {}).get(spec["checkpoint"]) or {}).get("sha256")
    else:   # step-16：訓練中途快照（R2-04 train 每段末複製一份，SHA-256 記在 snapshots.jsonl）
        p, recorded = _snapshot(run_dir, snap)
    if not p.is_file():
        raise R2DecodeError(f"找不到 Checkpoint：{p}")
    sha = file_sha256(p)
    if sha != spec["sha256"] or recorded != sha:
        raise R2DecodeError("Checkpoint 的 SHA-256 與 gate 或 Checkpoint Manifest（快照：snapshots.jsonl）不符：模型被換過")
    if cfg.get("r2_04_version") != S.R2_04_VERSION:
        raise R2DecodeError(f"模型的特徵版本 {cfg.get('r2_04_version')!r} 與目前 {S.R2_04_VERSION!r} 不同")
    if cfg.get("split_hash") != split_manifest.get("split_hash"):
        raise R2DecodeError("模型訓練用的切分與本次不同（split_hash 不符）")
    if ("train" in cfg) == ("smoke" in cfg):
        raise R2DecodeError("模型 Run 的 resolved_config 必須正好有 train（正式訓練）或 smoke（冒煙）其中一段")
    arch = cfg.get("train") or cfg.get("smoke") or {}
    if not all(isinstance(arch.get(k), int) for k in ("blocks", "channels")):
        raise R2DecodeError("模型 Run 的 resolved_config 沒有 blocks／channels")
    ck = torch.load(p, map_location="cpu", weights_only=True)
    if ck.get("model_id") != run_dir.name:
        raise R2DecodeError(f"Checkpoint 不是 {run_dir.name} 的（model_id={ck.get('model_id')!r}）")
    classify = (cfg.get("train") or {}).get("objective", "rank") == "classify"     # R2-02 對照：score() 是期望等級
    try:
        features = S.normalize_features((cfg.get("train") or {}).get("input_features"))   # step-19
    except S.R2SEError as exc:
        raise R2DecodeError(f"模型 Run 的 input_features 不合法：{exc}") from exc
    model = S.SENet(arch["channels"], arch["blocks"], n_out=len(LEVELS) if classify else 1,
                    in_channels=S.input_channels(features))
    model.load_state_dict(ck["model"])
    info = {"run": str(run_dir), "checkpoint": spec["checkpoint"] if snap is None else f"snapshot:{snap}", "sha256": sha,
            "step": ck.get("step"), "epoch": ck.get("epoch"), "blocks": arch["blocks"], "channels": arch["channels"],
            "precision": cfg["precision"], "train_seed": cfg.get("seed"),
            "objective": "classify" if classify else "rank", "input_features": list(features)}
    return model.to(device).eval(), info, cfg


def _snapshot(run_dir: Path, segment: int) -> tuple[Path, str | None]:
    """第 ``segment`` 段的快照路徑與 snapshots.jsonl 記錄的 SHA-256；只接受 Run 目錄 snapshots/ 底下的檔案。"""
    try:
        rows = [json.loads(line) for line in (run_dir / (S.SNAPSHOTS + ".jsonl")).read_text(encoding="utf-8").splitlines()
                if line.strip()]
    except (OSError, json.JSONDecodeError) as exc:
        raise R2DecodeError(f"讀不到快照紀錄 {run_dir / (S.SNAPSHOTS + '.jsonl')}：{exc}") from exc
    hits = [r for r in rows if r.get("segment") == segment]
    if not hits:
        raise R2DecodeError(f"{run_dir.name} 沒有第 {segment} 段的快照")
    rec = hits[-1]                                   # 接續訓練補寫時以最後一筆為準（同段同檔）
    p = (run_dir / str(rec.get("path", ""))).resolve()
    if p.parent != (run_dir / S.SNAPSHOTS).resolve():
        raise R2DecodeError(f"快照路徑不在 {run_dir.name}/{S.SNAPSHOTS}/ 底下：{rec.get('path')!r}")
    return p, rec.get("sha256")


def _answer_games(qdir: Path) -> tuple[dict[str, list[dict[str, Any]]], dict[str, str]]:
    games, clusters = {}, {}
    for line in (qdir / ANSWER_KEY).read_text(encoding="utf-8").splitlines():
        if line:
            a = json.loads(line)
            games[a["question_id"]], clusters[a["question_id"]] = a.get("games") or [], a.get("cluster_id")
    return games, clusters


def _rows(qids: Sequence[str], pred: np.ndarray) -> list[dict[str, Any]]:
    return [{"question_id": q, "pred_rank": LEVELS[int(p)]} for q, p in zip(qids, pred) if p >= 0]


def _monotone_pairs(v: Sequence[float | None]) -> int:
    return sum(1 for a, b in zip(v, v[1:]) if a is not None and b is not None and b > a)


def model_override(args: argparse.Namespace) -> dict[str, str]:
    """step-15：命令列 ``--model-run``／``--model-sha256`` 覆寫 gate.model（多種子判級不必每個種子一份設定）；兩個要一起給。
    Checkpoint 種類（last／best）仍依設定；SHA-256 一樣要與檔案及 Checkpoint Manifest 相符。"""
    run_, sha = getattr(args, "model_run", None), getattr(args, "model_sha256", None)
    snap = getattr(args, "model_snapshot", None)
    if (run_ is None) != (sha is None):
        raise R2DecodeError("--model-run 與 --model-sha256 要一起給")
    if snap is not None and run_ is None:
        raise R2DecodeError("--model-snapshot 要與 --model-run、--model-sha256 一起給")
    if run_ is None:
        return {}
    if not _SHA.fullmatch(sha):
        raise R2DecodeError("--model-sha256 必須是 64 位小寫十六進位")
    if snap is not None and snap < 1:
        raise R2DecodeError("--model-snapshot 必須是正整數（第幾段）")
    return {"run": run_, "sha256": sha, **({"snapshot": snap} if snap is not None else {})}


def run(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.perf_counter()
    gate, runcfg = load_config(Path(args.config))
    model_ovr = model_override(args)
    gate["model"] = {**gate["model"], **model_ovr}
    overrides: dict[str, Any] = {"model": model_ovr} if model_ovr else {}
    if getattr(args, "workers", None) is not None:          # 只影響速度（逐盤面分數與分批無關）
        if args.workers < 0:
            raise R2DecodeError("--workers 不可為負")
        runcfg["workers"] = overrides["workers"] = args.workers
    tta = getattr(args, "tta", None)
    if tta is not None:                                     # 會改變分數：寫進 cli_overrides 與 comparison.json
        if tta not in TTA_CHOICES:
            raise R2DecodeError(f"--tta 只能是 {TTA_CHOICES}：{tta!r}")
        overrides["tta"] = tta
    tta = tta or 1
    run_dir = Path(args.run_dir)
    if run_dir.exists() and any(run_dir.iterdir()):
        raise R2DecodeError(f"{run_dir} 已有內容；結果不覆寫，請換目錄")
    data, dec = gate["data"], gate["decision"]
    split_dir = Path(data["split_dir"])
    split_manifest = json.loads((split_dir / "split_manifest.json").read_text(encoding="utf-8"))
    device = B.resolve_device(args.device)
    model, model_info, model_cfg = load_model(gate["model"], split_manifest, device)
    seed_info = seed_everything(int(model_cfg.get("seed", 0)), deterministic=True)

    qdir, cqdir = Path(data["questions_dir"]), Path(data["calibration_questions_dir"])
    q_rows, truth, qm = load_questions(qdir, split_manifest)
    c_rows, c_truth, cqm = load_questions(cqdir, split_manifest)
    if qm.get("partition") != B.SELECTION_PARTITION:
        raise R2DecodeError(f"比較只能用 {B.SELECTION_PARTITION!r} 的題目：題目是 {qm.get('partition')!r}")
    if cqm.get("partition") != FIT_PARTITION:
        raise R2DecodeError(f"校準題目必須出自 {FIT_PARTITION!r}：題目是 {cqm.get('partition')!r}")
    _, clusters = _answer_games(qdir)
    c_games, _ = _answer_games(cqdir)

    ref_dir = Path(gate["reference"]["run"])
    ref_pred_path = ref_dir / f"pred_{gate['reference']['candidate'].replace('/', '__')}.parquet"
    try:
        ref_man = json.loads((ref_dir / "run_manifest.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise R2DecodeError(f"讀不到對照 Run 的紀錄 {ref_dir}：{exc}") from exc
    if ref_man.get("questions_hash") != qm.get("questions_hash") or not ref_pred_path.is_file():
        raise R2DecodeError("對照 Run 的 Pilot 題目不同（questions_hash 不符）或缺預測檔")

    # Calibration 切分全部棋局（錨點）；校準題目的棋局取自這裡
    files = resolve_inputs([runcfg["input"]])
    _, wanted, _ = load_partition(split_dir, task="r2", data_kind=runcfg["data_kind"], partition=FIT_PARTITION,
                                  files=files)
    records, sgf = read_partition_games(files, wanted, game_key=False)
    records = [r for r in records if r["rank"] in RANK_TO_ID]
    cal_texts = B.GameTexts([sgf[(r["source"], r["row"])] for r in records])
    del sgf
    cal_levels = np.array([RANK_TO_ID[r["rank"]] for r in records], dtype=np.int64)
    pos = {(r["source"], r["row"]): i for i, r in enumerate(records)}
    c_qids = [r["question_id"] for r in c_rows]
    c_idx = {}
    for r in c_rows:
        gs = c_games.get(r["question_id"]) or []
        if len(gs) != r["num_games"] or any((g["source"], int(g["row"])) not in pos for g in gs):
            raise R2DecodeError(f"校準題目 {r['question_id']} 的棋局不全在 {FIT_PARTITION} 切分內或局數不符")
        c_idx[r["question_id"]] = [pos[(g["source"], int(g["row"]))] for g in gs]

    # Pilot 題目：只讀 questions.csv（預測端看不到答案）
    p_games = [(r["question_id"], r[f"sgf_{k}"], r[f"color_{k}"]) for r in q_rows for k in range(1, r["num_games"] + 1)]
    kw = {"device": device, "precision": model_info["precision"], "workers": runcfg["workers"],
          "games_per_batch": runcfg["games_per_batch"], "batch_boards": runcfg["batch_boards"], "tta": tta,
          "features": tuple(model_info["input_features"])}
    t_inf = time.perf_counter()
    cal_bs = board_scores(model, cal_texts, [r["color"] for r in records], **kw)
    pilot_bs = board_scores(model, B.GameTexts([g for _, g, _ in p_games]), [c for _, _, c in p_games], **kw)
    inference_seconds = time.perf_counter() - t_inf

    owner: dict[str, list[int]] = {}
    for i, (q, _, _) in enumerate(p_games):
        owner.setdefault(q, []).append(i)
    p_qids = [r["question_id"] for r in q_rows]
    p_s = np.array([question_score(pilot_bs, owner[q]) for q in p_qids])
    p_n = np.array([r["num_games"] for r in q_rows])
    c_s = np.array([question_score(cal_bs, c_idx[q]) for q in c_qids])
    c_y = np.array([RANK_TO_ID[c_truth[q]] for q in c_qids], dtype=np.int64)
    c_n = np.array([r["num_games"] for r in c_rows])

    params = fit_all(cal_bs, cal_levels, c_s, c_y, c_n, balanced=data["class_balanced_fit"],
                     max_sweeps=gate["threshold_opt"]["max_sweeps"],
                     min_per_cell=gate["gauss"]["min_questions_per_cell"])
    n_of = {r["question_id"]: r["num_games"] for r in q_rows}
    c_n_of = {r["question_id"]: r["num_games"] for r in c_rows}
    cands: dict[str, Any] = {}
    preds: dict[str, tuple[np.ndarray, np.ndarray | None]] = {}
    for cand in CANDIDATES:
        pred, probs = predict(cand, params, p_s, p_n)
        preds[cand] = (pred, probs)
        cpred, _ = predict(cand, params, c_s, c_n)
        cands[cand] = {**C._score(_rows(p_qids, pred), truth, n_of),
                       "calibration_in_sample_score": C._score(_rows(c_qids, cpred), c_truth, c_n_of)["score"]}
    control = cands[CONTROL]["per_question"]
    diffs = {c: {q: cands[c]["per_question"].get(q, 0.0) - control.get(q, 0.0) for q in truth} for c in CANDIDATES[1:]}
    vs_control = C.judge(diffs, clusters, dec)

    ref_df = pd.read_parquet(ref_pred_path)
    ref = C._score([{"question_id": q, "pred_rank": p} for q, p in zip(ref_df["question_id"], ref_df["pred_rank"])],
                   truth, n_of)
    best = max(CANDIDATES, key=lambda c: (cands[c]["score"], -CANDIDATES.index(c)))
    vs_reference = {}
    for c in dict.fromkeys((CONTROL, best)):
        d = {q: cands[c]["per_question"].get(q, 0.0) - ref["per_question"].get(q, 0.0) for q in truth}
        vs_reference[c] = C.cluster_bootstrap(d, clusters, n_boot=dec["n_boot"], seed=dec["bootstrap_seed"],
                                              confidence=dec["confidence"], delta=dec["non_inferiority_delta"])

    gm = cal_bs.game_means()
    pids = sorted({r["player_id"] for r in records})
    pidx = {p: i for i, p in enumerate(pids)}
    pg = np.array([pidx[r["player_id"]] for r in records])
    okg = ~np.isnan(gm)
    p_mean = np.bincount(pg[okg], weights=gm[okg], minlength=len(pids)) / np.maximum(np.bincount(pg[okg], minlength=len(pids)), 1)
    p_lv = np.zeros(len(pids))
    p_lv[pg] = cal_levels
    medians = [float(np.nanmedian(gm[cal_levels == c])) if np.any(okg & (cal_levels == c)) else None
               for c in range(N_LEVELS)]
    diagnostics = {
        "calibration_partition": {"games": len(records), "boards": int(len(cal_bs.values)), "games_failed": int((~okg).sum()),
                                  "spearman_game_mean_vs_level": S.spearman(gm, cal_levels.astype(float)),
                                  "spearman_player_mean_vs_level": S.spearman(p_mean, p_lv),
                                  "anchors": dict(zip(LEVELS, params["anchors"])),
                                  "anchors_increasing_pairs": _monotone_pairs(params["anchors"]),
                                  "median_game_mean_by_level": dict(zip(LEVELS, medians)),
                                  "median_increasing_pairs": _monotone_pairs(medians)},
        "pilot_questions": {"spearman_question_score_vs_level": S.spearman(
            p_s, np.array([RANK_TO_ID[truth[q]] for q in p_qids], dtype=float)),
            "questions_without_boards": int(np.isnan(p_s).sum())},
        "note": "診斷用；正式分數只看 Pilot 的 R2 分數"}

    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "scores").mkdir()
    cal_bs.save(run_dir / "scores" / "calibration_partition.npz")
    pilot_bs.save(run_dir / "scores" / "pilot_questions.npz")
    pd.DataFrame([{"source": r["source"], "row": r["row"], "game_id": r["game_id"], "player_id": r["player_id"],
                   "rank": r["rank"], "color": r["color"]} for r in records]).to_parquet(
        run_dir / "scores" / "calibration_partition_games.parquet", index=False)
    pd.DataFrame([{"question_id": q, "game_no": k} for q, ids in owner.items() for k in range(1, len(ids) + 1)]).to_parquet(
        run_dir / "scores" / "pilot_questions_games.parquet", index=False)
    for cand, (pred, probs) in preds.items():
        rows = []
        for i, q in enumerate(p_qids):
            if pred[i] < 0:
                continue
            row = {"question_id": q, "pred_rank": LEVELS[int(pred[i])], "num_games": int(p_n[i]), "score": float(p_s[i])}
            if probs is not None:
                row.update({f"p_{lv}": float(probs[i, j]) for j, lv in enumerate(LEVELS)})
            rows.append(row)
        pd.DataFrame(rows).to_parquet(run_dir / f"pred_{cand.replace('/', '__')}.parquet", index=False)
    for c in cands.values():
        del c["per_question"]
    evidence = "L2" if runcfg["data_kind"] == "real" else "L1"
    summary = {
        "run_id": run_dir.name, "experiment_id": "R2-04", "step": "step-02", "research_questions": ["R2-12", "R2-08"],
        "r2_04_decode_version": R2_04_DECODE_VERSION, "model": model_info, "tta": tta, "control": CONTROL,
        "scores": {c: cands[c]["score"] for c in CANDIDATES},
        "calibration_in_sample_scores": {c: cands[c]["calibration_in_sample_score"] for c in CANDIDATES},
        "best_on_pilot": best,
        "decision_vs_control": {c: {k: s[k] for k in ("mean_diff", "ci_uncorrected", "p_better", "p_better_holm", "better",
                                                     "p_noninferior", "p_noninferior_holm", "non_inferior")}
                                for c, s in vs_control.items()},
        "reference": {"run": str(ref_dir), "candidate": gate["reference"]["candidate"], "score": ref["score"],
                      "vs_reference": {c: {k: s[k] for k in ("mean_diff", "ci_uncorrected", "n_clusters")}
                                       for c, s in vs_reference.items()},
                      "note": "只作描述：best_on_pilot 是在同一份 Pilot 上選出的（有選擇偏差），且模型只是冒煙訓練"},
        "diagnostics": diagnostics, "exploratory": True, "metric_version": score_local.METRIC_VERSION,
        "evidence_level": evidence, "registry": "not_written"}
    man = {"run_id": run_dir.name, "task": "R2", "experiment_id": "R2-04", "step": "step-02",
           "r2_04_decode_version": R2_04_DECODE_VERSION,
           "purpose": "E04 第二步：SE 式逐盤面分數的判級方式比較（擬合只用 Calibration、選擇只用 Pilot；探索性）",
           "evidence_level": evidence, "model": model_info, "config_file": args.config,
           "config_sha256": file_sha256(Path(args.config)), "git_commit": B._git("rev-parse", "HEAD"),
           "git_dirty": bool(B._git("status", "--porcelain")), "metric_version": score_local.METRIC_VERSION,
           "data_hash": split_manifest.get("data_hash"), "split_hash": split_manifest.get("split_hash"),
           "questions_hash": qm.get("questions_hash"), "calibration_questions_hash": cqm.get("questions_hash"),
           "fit_partition": FIT_PARTITION, "selection_partition": B.SELECTION_PARTITION, "seed": seed_info,
           "created_at": utc_now(), "registry": "not_written", **({"cli_overrides": overrides} if overrides else {})}
    B._write_json(run_dir / "run_manifest.json", man)
    B._write_json(run_dir / "environment.json", {**environment(), "device": str(device), "workers": runcfg["workers"]})
    B._write_json(run_dir / "calibration_params.json", params)
    B._write_json(run_dir / "results.json", {"candidates": cands, "vs_control": vs_control, "vs_reference": vs_reference,
                                             "reference": {k: v for k, v in ref.items() if k != "per_question"}})
    boards = int(len(cal_bs.values) + len(pilot_bs.values))
    B._write_json(run_dir / "resource_usage.json", {
        "device": str(device), "wall_seconds_total": round(time.perf_counter() - t0, 2),
        "inference_seconds": round(inference_seconds, 2), "boards_scored": boards,
        "boards_per_second": round(boards / inference_seconds, 1) if inference_seconds > 0 else None,
        "calibration_games": len(records), "pilot_games": len(p_games), "workers": runcfg["workers"],
        "peak_gpu_memory_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
        "paid_gpu_cost": 0})
    B._write_json(run_dir / "comparison.json", summary)
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="R2-04/step-02：SE 式逐盤面分數的判級方式比較")
    ap.add_argument("--config", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--model-run", help="覆寫 gate.model.run（須同時給 --model-sha256；寫進 run_manifest 的 cli_overrides）")
    ap.add_argument("--model-sha256", help="覆寫 gate.model.sha256")
    ap.add_argument("--model-snapshot", type=int, help="step-16：改用第 N 段的訓練中途快照（snapshots/segNNN.ckpt；須同時給 --model-run／--model-sha256）")
    ap.add_argument("--workers", type=int, help="覆寫 run.workers（只影響速度）")
    ap.add_argument("--tta", type=int, help="step-17：每個盤面取 8 種 D4 對稱的平均分數（1＝不做；改變分數，寫進 cli_overrides）")
    args = ap.parse_args(argv)
    try:
        result = run(args)
    except (R2DecodeError, C.R2CalibrationError, S.R2SEError, B.R2BaselineError, BaselineError, AuditInputError) as exc:
        print(json.dumps({"error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
