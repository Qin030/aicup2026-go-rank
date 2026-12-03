"""R2-04/step-01：Strength Estimator 式逐盤面棋力分數（E04 第一步）。PROJECT_PLAN.md §3.6「Strength Estimator 式排序」、E04。
參考 rlglab/strength-estimator（GPL-3.0；只參考方法、自行實作，``docs/official_spec_audit.md`` §11）。
* **盤面特徵（18 通道）**：最近 8 個盤面裡「輪到的一方」與「對方」的棋子（最新在前，不足補空盤），共 16 層；
  再加「輪到黑」「輪到白」各一層（輪到的那層全 1）。
* **兩種盤面**（企劃 2026-10-19 更正）：棋力分數用目標玩家**剛落子後**的盤面（最新一手＝目標玩家這一手、輪到對手）；
  Policy 輔助 head 用這一手**落子前**的盤面（輪到目標玩家），標籤是目標玩家這一手。只取目標玩家的落子（Pass 不取）。
* **Policy 樣本每盤只取 1 手，且同一步不重複抽同一盤**：同一盤較晚的落子前盤面含有較早那手的落點，若一起過 BatchNorm，
  答案會經由批次統計量進入較早樣本的 Policy 輸出。每盤 1 個 Policy 樣本、同步不重複棋局
  批次內任何 Policy 樣本的答案都不在其他樣本的輸入裡。``policy_positions`` 只接受 1。
  「同一盤」以**手順身分**判斷（SGF 原文的落子序列，不含玩家、執色與 metadata），所以同盤雙視角或重複列也不會同步出現；
  官方訓練集全量稽核為同盤雙視角 0、重複 0（``docs/dataset_audit.md`` §4），這是資料改版時的防線。
* **批次**：每組取全部 10 級，每級一盤、該盤目標玩家的 P 手（預設 7，SE 預設）；每步 G 組。抽盤預設**先均勻抽玩家、
  再抽該玩家的一盤**
  ``sampling: game`` 是 SE 原本的按局均勻，保留作對照。抽盤與抽手的亂數只來自交給 Trainer 的 Generator，
  所以中斷後接續與不中斷相同。
* **損失**：L = L_policy + L_rank。各級 P 個分數取平均 s̄_1…s̄_m（由弱到強，官方 ``LEVELS`` 順序），
  L_rank = 1/(m−1) Σ_{i=2}^{m} −log(e^{s̄_i} / Σ_{k≤i} e^{s̄_k})（多等級排序；成對 BT 的推廣）。本資料沒有勝負，不用 value head。
* **模型**：共用 ResNet 主幹；Policy head（1×1 卷積 2 通道 → 全連接 362）、分數 head（1×1 卷積 1 通道 → 全連接 256 → 1）。
  兩種盤面**分開**過主幹：BatchNorm 在訓練時用批次統計量，若串在一起，落子後盤面（含 Policy 要猜的那一手）
  會經由統計量影響 Policy 的輸出。
子指令：
  ``bench``：實測各（區塊, 通道, 每步組數）的峰值顯存與每秒盤面數（與訓練同一個 Trainer 一步）；只量測，不選規模
  。選用（step-11，H200 實測）：``bench.modes`` 另外分開量
  ``loader_only``（只跑 DataLoader，可用 ``bench.workers`` 掃描 worker 數）與 ``gpu_only``（GPU 上的合成輸入，量計算上限），
  兩者與 ``end_to_end`` 對照即知瓶頸在 CPU 取樣還是 GPU；``bench.match_train`` 讓取樣與損失照 ``run.train``
  （``games_per_level``、``augment``、``objective``）。未設定時只量 end_to_end、每級 1 盤、不增強、排序損失（同 step-10 之前）；
  計時改為從取第一個量測批次之前到取完最後一批（不含 DataLoader 收尾），並逐步記等資料的時間（``steady_rate``）。
  ``smoke``：固定步數的短時間真實訓練，寫 Run 紀錄；再對 Pilot 每級抽固定人數的玩家、每人固定局數，算每局目標玩家
  全部落子的平均分數，回報玩家層級與局層級對等級的 Spearman、各級中位數（只是診斷，不是正式分數、不做選擇）。
  ``train``（step-03）：正式長時間訓練。總步數＝``segments`` × ``steps_per_segment``，每段是 Trainer 的一個 Epoch：
  段末存 Last（可 ``--resume`` 接續，結果與不中斷相同）並複製一份快照到 ``snapshots/``，再對同一份 Pilot 診斷樣本
  算單調性（只記錄，不選 Checkpoint）。停止規則是固定步數、用最後一段；判級與正式分數由 ``r2_04_decode`` 另算。
  選用（step-05，SE 論文附錄 A 的配方）：``augment``（每局隨機一種 D4 對稱）、``lr_halve_after_segment``（第 k 段後學習率減半）。
  選用（step-07，比賽式取樣）：``games_per_level`` K——每級的 P 個分數盤面取自同一玩家的 K 盤（比賽一題是同一玩家的 N 盤）。
  step-07 的池不分執色、其餘 K−1 盤放回抽；``k_sampling: distinct_same_color``（step-13）改為同一玩家、同一執色的 K 盤
  不放回（只收該執色至少 K 盤的池，各級保留比例寫進 ``resolved_config.json`` 的 ``k_sampling_pools``）。
  ``--seed``／``--workers``（step-12）在命令列覆寫種子與 worker 數，寫進 ``cli_overrides``。
  選用（R2-02 對照）：``objective: classify``——分數 head 改為十級分類、以交叉熵取代排序損失；其餘（配方、取樣、Policy）不變。
  選用（step-19）：``input_features``——在 18 層之後加輸入特徵層（``liberties``：雙方棋塊氣數 1／2／≥3；``move_number``：
  已下手數的溫度計）；分數、Policy、Pilot 診斷與 ``r2_04_decode``（讀模型 Run 的 resolved_config）用同一套輸入。
  step-93：另可選 ``capture_size``（輪到的一方在此落子可提的對方子數）
  ``self_atari``（落子後所屬棋塊只剩一氣時的子數＝會被提的我方子數）、``liberties_after``（落子後所屬棋塊的氣數），
  各 8 層 one-hot（1～7、≥8；0 不設），只算合法點（自殺點三者皆 0；不判劫）；以位元遮罩精確計算（含提子後空出的氣）。
  step-101（同一張表的其餘兩項，第三輪消融）：``sensibleness``（1 層：輪到的一方在此落子合法〔非自殺、不判劫〕且不填自己的眼）、
  ``liberties8``（8 層：每顆棋子所屬棋塊的氣數 one-hot 1～7、≥8，雙方合在一起，同 AlphaGo 表；``liberties`` 則是雙方分開、3 級）。
  選用：``move_window``——``{kind: absolute, first: 51, last: 150}``（全局手數）或
  ``{kind: relative, first: 0.25, last: 0.75}``（該局目標手的比例）；訓練只從這些手抽盤面，判級仍用全部手。
  選用：``min_moves``——訓練排除總手數少於這個數的棋局（判級仍用全部棋局），各級剔除數寫進
  ``resolved_config`` 的 ``min_moves_dropped``。
  選用（R2-08/step-10，R2→R1 OOF 模型）：``exclude_players``——``{split_dir, partitions, split_hash}``，訓練與 BN 重估排除另一份切分
  這些分區的玩家（R1 validation、holdout 全部在 R2 Train，不排除就不是 OOF）；``resolved_config`` 記 ``excluded_players``（人數、局數、清單雜湊）。
  選用（step-33，玩家數敏感度）：``player_fraction``——``{keep: 0.33, seed: 20261031}``，每級依種子雜湊只留這個比例的玩家
  （兩個執色一起留），訓練與 BN 重估都一樣。可選 ``part``（step-35，OOF SE）：``first``（預設，留前 ``keep``）或 ``rest``（留其餘），
  同一個 ``{keep, seed}`` 的兩個 ``part`` 恰好把每級玩家分成互補的兩半。``train --init-run <Run> --init-sha256 <SHA>``（step-33，接續訓練）：只載該 Run
  ``last.ckpt`` 的權重當起點，優化器、排程與取樣都重新開始，架構與切分須相同；``resolved_config`` 記 ``init_from``。
  選用（step-34，最終訓練）：``merge_partitions``——目前只能是 ``[pilot]``，訓練與 BN 重估的資料加入這些分區。這種模型看過 Pilot，
  Pilot 分數與診斷都不算數；Calibration、Validation、Holdout 不可併入。
  ``average``（step-27）：同一個 train Run 的幾段快照權重等權平均，再以訓練資料流程（同取樣、增強與輸入，不更新權重）
  重估 BatchNorm 統計量（score 與 Policy 盤面分開過主幹，同訓練），存成可直接 ``r2_04_decode`` 的模型 Run。
  選用（step-23）：``levels``——只用這些等級（官方順序、至少 2 級）取樣與排序，例如中段專家 [A, 1D, 2D, 3D, 4D]；
  分數 head 仍是單一純量，判級時對所有題目都算分數（軟性雙層由判級端合併）；Pilot 診斷照舊看全部十級。
用法：
    python -m src.t2_strength.r2_04_se bench --config configs/experiments/R2-04.yaml --run-dir exp/t2/runs/<id>
    python -m src.t2_strength.r2_04_se smoke --config configs/experiments/R2-04.yaml --run-dir exp/t2/runs/<id>
    python -m src.t2_strength.r2_04_se train --config configs/experiments/R2-04.yaml --run-dir exp/t2/runs/<id> [--resume]
"""

from __future__ import annotations

import argparse
import csv
import functools
import gc
import hashlib
import json
import math
import os
import re
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from scipy import ndimage

from src.common.board import replay
from src.common.checkpoint import CheckpointManager
from src.common.encoder import ResNetTrunk
from src.common.event_store import utc_now
from src.common.schema import LEVELS, RANK_TO_ID
from src.common.sgf_parser import BOARD_SIZE, parse_sgf
from src.common.trainer import EvalResult, Trainer, TrainingAnomaly, read_metrics, seed_everything
from src.t2_strength import r2_00_baseline as B
from src.t2_strength.minimal_baseline import BaselineError, environment
from src.t2_strength.r2_01_lgbm import partition_games
from tools.dataset_audit import AuditInputError, file_sha256

R2_04_VERSION = "r2_04_se.v1"
HISTORY = 8
IN_CHANNELS = 2 * HISTORY + 2
CELLS = BOARD_SIZE * BOARD_SIZE
PASS_INDEX = CELLS                                  # Policy 的第 362 類；本資料沒有 Pass，只保留位置
GIB = 1024 ** 3
OPPONENT = {"b": "w", "w": "b"}
STEP_RETRIES = 20                                   # 一步最多重建幾次（GroupSampler）
DRAW_RETRIES = 200                                  # 每個位置最多重抽幾次
# step-19：選用的輸入特徵（train.input_features），依 FEATURES 的順序接在 18 層之後；不設＝不加（與 step-18 之前逐位元相同）
FEATURES = ("liberties", "move_number", "history4", "history1", "no_turn", "capture_size", "self_atari", "liberties_after",
            "sensibleness", "liberties8")
LIBERTY_LEVELS = 3                                  # 棋塊氣數 1／2／≥3，我方、對方各 3 層
MOVE_THRESHOLDS = (20, 50, 100, 150, 200, 250)      # 已下手數 ≥ 門檻的溫度計編碼
TACTIC_LEVELS = 8                                   # step-93：AlphaGo 表的 1～7、≥8 one-hot
TACTICS = ("capture_size", "self_atari", "liberties_after")
SENSIBLE = "sensibleness"                           # step-101：1 層，與 TACTICS 同一次逐點計算
# step-32 消融：history4／history1／no_turn 不增加通道，只把部分輸入層歸零（只留最近 4 步／只留當前盤面／拿掉輪到誰）
FEATURE_PLANES = {"liberties": 2 * LIBERTY_LEVELS, "move_number": len(MOVE_THRESHOLDS), "history4": 0, "history1": 0, "no_turn": 0,
                  **{f: TACTIC_LEVELS for f in TACTICS}, SENSIBLE: 1, "liberties8": TACTIC_LEVELS}


class R2SEError(RuntimeError):
    """設定或輸入不允許執行。"""


# --- 特徵 -------------------------------------------------------------------

def normalize_features(features: Sequence[str] | None) -> tuple[str, ...]:
    """輸入特徵清單 → 依 ``FEATURES`` 排序的 tuple；不認得或重複就拒絕。"""
    items = list(features or [])
    if not all(isinstance(f, str) for f in items) or len(set(items)) != len(items) or not set(items) <= set(FEATURES):
        raise R2SEError(f"input_features 只能是 {list(FEATURES)} 的不重複子集：{items!r}")
    return tuple(f for f in FEATURES if f in items)


def input_channels(features: Sequence[str] = ()) -> int:
    return IN_CHANNELS + sum(FEATURE_PLANES[f] for f in features)


def liberty_planes(board: np.ndarray, me: int) -> np.ndarray:
    """``board``：19×19，1＝黑、−1＝白、0＝空。回傳 ``(6, 19, 19)`` uint8：我方棋子所屬棋塊的氣數為 1／2／≥3，對方同。"""
    out = np.zeros((2 * LIBERTY_LEVELS, BOARD_SIZE, BOARD_SIZE), dtype=np.uint8)
    empty = board == 0
    empty_idx = np.flatnonzero(empty)
    for side, color in enumerate((me, -me)):
        labels, n = ndimage.label(board == color)           # 預設 4 連通
        if n == 0:
            continue
        padded = np.pad(labels, 1)
        codes = []
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nb = padded[1 + dy:1 + dy + BOARD_SIZE, 1 + dx:1 + dx + BOARD_SIZE].ravel()[empty_idx]   # 每個空點的鄰居棋塊
            codes.append(nb[nb > 0].astype(np.int64) * (BOARD_SIZE * BOARD_SIZE) + empty_idx[nb > 0])
        libs = np.bincount(np.unique(np.concatenate(codes)) // (BOARD_SIZE * BOARD_SIZE), minlength=n + 1)
        stone_libs = np.where(labels > 0, libs[labels], 0)
        for k in range(LIBERTY_LEVELS):
            hit = stone_libs >= LIBERTY_LEVELS if k == LIBERTY_LEVELS - 1 else stone_libs == k + 1
            out[side * LIBERTY_LEVELS + k] = (labels > 0) & hit
    return out


def liberty8_planes(board: np.ndarray) -> np.ndarray:
    """step-101（AlphaGo 表的 Liberties）：回傳 ``(8, 19, 19)`` uint8，每顆棋子（黑白都算）所屬棋塊的氣數 one-hot：1～7、≥8；空點全 0。"""
    stone_libs = np.zeros((BOARD_SIZE, BOARD_SIZE), dtype=np.int64)
    empty_idx = np.flatnonzero(board == 0)
    for color in (1, -1):
        labels, n = ndimage.label(board == color)
        if n == 0:
            continue
        padded = np.pad(labels, 1)
        codes = []
        for dy, dx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nb = padded[1 + dy:1 + dy + BOARD_SIZE, 1 + dx:1 + dx + BOARD_SIZE].ravel()[empty_idx]
            codes.append(nb[nb > 0].astype(np.int64) * (BOARD_SIZE * BOARD_SIZE) + empty_idx[nb > 0])
        libs = np.bincount(np.unique(np.concatenate(codes)) // (BOARD_SIZE * BOARD_SIZE), minlength=n + 1)
        stone_libs = np.where(labels > 0, libs[labels], stone_libs)
    out = np.zeros((TACTIC_LEVELS, BOARD_SIZE * BOARD_SIZE), dtype=np.uint8)
    flat = stone_libs.ravel(); hit = np.flatnonzero(flat > 0)
    out[np.minimum(flat[hit], TACTIC_LEVELS) - 1, hit] = 1
    return out.reshape(TACTIC_LEVELS, BOARD_SIZE, BOARD_SIZE)


_N = BOARD_SIZE * BOARD_SIZE
_FULL = (1 << _N) - 1
_LEFT = sum(1 << (y * BOARD_SIZE) for y in range(BOARD_SIZE))                      # x＝0 那一欄
_RIGHT = _LEFT << (BOARD_SIZE - 1)                                                  # x＝18 那一欄
_NBRS = [[(y + dy) * BOARD_SIZE + x + dx for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1))
          if 0 <= y + dy < BOARD_SIZE and 0 <= x + dx < BOARD_SIZE]
         for y in range(BOARD_SIZE) for x in range(BOARD_SIZE)]
_DIAGS = [[(y + dy) * BOARD_SIZE + x + dx for dy, dx in ((-1, -1), (-1, 1), (1, -1), (1, 1))
           if 0 <= y + dy < BOARD_SIZE and 0 <= x + dx < BOARD_SIZE]
          for y in range(BOARD_SIZE) for x in range(BOARD_SIZE)]


def _own_eye(flat: list[int], p: int, me: int) -> bool:
    """step-101：空點 p 是否為 ``me`` 的眼——上下左右（盤內）皆 ``me``，且斜角的對方子數：中央 ≤ 1、邊角（有斜角在盤外）0。"""
    if any(flat[q] != me for q in _NBRS[p]):
        return False
    diags = _DIAGS[p]
    bad = sum(flat[q] == -me for q in diags)
    return bad == 0 if len(diags) < 4 else bad <= 1


def _dilate(m: int) -> int:
    """位元遮罩（第 y×19＋x 位＝盤面 [y, x]）加上四鄰。"""
    return (m | (m << BOARD_SIZE) | (m >> BOARD_SIZE) | ((m & ~_RIGHT) << 1) | ((m & ~_LEFT) >> 1)) & _FULL


def _blocks(flat: list[int], color: int) -> tuple[list[int], dict[int, int]]:
    """同色 4 連通棋塊：回傳 (每點的棋塊編號，0＝不是此色；編號 → 棋子位元遮罩)。"""
    labels, n = ndimage.label(np.asarray(flat, dtype=np.int8).reshape(BOARD_SIZE, BOARD_SIZE) == color)
    lab = labels.ravel().tolist()
    stones: dict[int, int] = {}
    for i, b in enumerate(lab):
        if b:
            stones[b] = stones.get(b, 0) | (1 << i)
    return lab, stones


def tactic_planes(board: np.ndarray, me: int, which: Sequence[str] = TACTICS) -> dict[str, np.ndarray]:
    """step-93：輪到 ``me``（1＝黑、−1＝白）時，每個空點「假如 ``me`` 在此落子」的 AlphaGo 式特徵，各 ``(8, 19, 19)`` uint8：

    * ``capture_size``：被提的對方子數（相鄰、只剩這一氣的對方棋塊，同一塊只算一次）。
    * ``liberties_after``：落子後所屬棋塊（此點＋相鄰的我方棋塊）的氣數，含提子後空出、與新棋塊相鄰的點。
    * ``self_atari``：落子後只剩一氣時該棋塊的子數（會被提的我方子數）；否則 0。

    值 v ≥ 1 設第 min(v, 8) − 1 層；0 不設。自殺點（落子後無氣且未提子）三者皆 0；不判劫。

    ``which`` 另可含 ``sensibleness``（step-101）：``(1, 19, 19)``，合法（同上：非自殺、不判劫）且不是自己的眼（``_own_eye``）的空點為 1。"""
    flat = board.ravel().tolist()
    empty = 0
    for i, v in enumerate(flat):
        if v == 0:
            empty |= 1 << i
    own_lab, own_st = _blocks(flat, me)
    opp_lab, opp_st = _blocks(flat, -me)
    opp_size = {b: m.bit_count() for b, m in opp_st.items()}
    opp_libs = {b: (_dilate(m) & empty).bit_count() for b, m in opp_st.items()}
    vals = {f: np.zeros(_N, dtype=np.int64) for f in which}
    for p, v in enumerate(flat):
        if v != 0:
            continue
        nb = _NBRS[p]
        if all(flat[q] == 0 for q in nb):                    # 四周全空：氣數＝盤上鄰點數，無提子、不可能只剩一氣
            if "liberties_after" in vals:
                vals["liberties_after"][p] = len(nb)
            if SENSIBLE in vals:
                vals[SENSIBLE][p] = 1
            continue
        own = {own_lab[q] for q in nb if own_lab[q]}
        cap = [b for b in {opp_lab[q] for q in nb if opp_lab[q]} if opp_libs[b] == 1]
        group = 1 << p
        for b in own:
            group |= own_st[b]
        captured = 0
        for b in cap:
            captured |= opp_st[b]
        libs = (_dilate(group) & (empty | captured) & ~(1 << p)).bit_count()
        if libs == 0:                                         # 自殺（未提子）：不合法，全部 0
            continue
        if "capture_size" in vals:
            vals["capture_size"][p] = sum(opp_size[b] for b in cap)
        if "liberties_after" in vals:
            vals["liberties_after"][p] = libs
        if "self_atari" in vals and libs == 1:
            vals["self_atari"][p] = group.bit_count()
        if SENSIBLE in vals and not _own_eye(flat, p, me):
            vals[SENSIBLE][p] = 1
    out = {}
    for f, x in vals.items():
        if f == SENSIBLE:
            out[f] = (x > 0).astype(np.uint8).reshape(1, BOARD_SIZE, BOARD_SIZE)
            continue
        planes = np.zeros((TACTIC_LEVELS, _N), dtype=np.uint8)
        hit = np.flatnonzero(x > 0)
        planes[np.minimum(x[hit], TACTIC_LEVELS) - 1, hit] = 1
        out[f] = planes.reshape(TACTIC_LEVELS, BOARD_SIZE, BOARD_SIZE)
    return out


def se_planes(states: np.ndarray, t: int, to_move: str, features: Sequence[str] = ()) -> np.ndarray:
    """``states[t]`` 為第 t 手之後的盤面（``states[0]`` 開局）；輪到 ``to_move``。回傳 ``(18＋特徵層, 19, 19)`` uint8。
    ``features``（已依 ``normalize_features`` 排序）：``liberties``＝``states[t]`` 的雙方氣數層、``move_number``＝已下手數 t 的溫度計層。"""
    out = np.zeros((input_channels(features), BOARD_SIZE, BOARD_SIZE), dtype=np.uint8)
    me = 1 if to_move == "b" else -1
    for h in range(1 if "history1" in features else 4 if "history4" in features else HISTORY):
        k = t - h
        if k < 0:
            break
        out[2 * h] = states[k] == me
        out[2 * h + 1] = states[k] == -me
    if "no_turn" not in features:
        out[2 * HISTORY + (0 if to_move == "b" else 1)] = 1
    c = IN_CHANNELS
    tactics = [f for f in features if f in TACTICS or f == SENSIBLE]
    tac = tactic_planes(states[t], me, tactics) if tactics else {}
    for f in features:
        if f == "liberties":
            out[c:c + FEATURE_PLANES[f]] = liberty_planes(states[t], me)
        elif f == "move_number":
            out[c:c + FEATURE_PLANES[f]] = (t >= np.array(MOVE_THRESHOLDS)).astype(np.uint8)[:, None, None]
        elif f == "liberties8":
            out[c:c + FEATURE_PLANES[f]] = liberty8_planes(states[t])
        elif f in tac:
            out[c:c + FEATURE_PLANES[f]] = tac[f]
        c += FEATURE_PLANES[f]
    return out


def target_moves(moves: Sequence[Any], color: str) -> list[int]:
    """目標玩家落子（非 Pass）的手數，1 起算（第 i 手之後的盤面是 ``states[i]``）。"""
    return [i for i, mv in enumerate(moves, start=1) if mv.color == color and mv.point is not None]


def move_index(point: tuple[int, int] | None) -> int:
    if point is None:
        return PASS_INDEX
    x, y = point
    return y * BOARD_SIZE + x


def score_state(states: np.ndarray, i: int, color: str, features: Sequence[str] = ()) -> np.ndarray:
    """目標玩家第 i 手**剛落子後**：最新一手是目標玩家這一手，輪到對手。"""
    return se_planes(states, i, OPPONENT[color], features)


def policy_state(states: np.ndarray, i: int, color: str, features: Sequence[str] = ()) -> np.ndarray:
    """目標玩家第 i 手**落子前**：輪到目標玩家，標籤是這一手。"""
    return se_planes(states, i - 1, color, features)


N_SYMMETRIES = 8                                    # D4：4 種旋轉 × 是否左右翻轉


def symmetry(x: np.ndarray, k: int) -> np.ndarray:
    """對最後兩維（19×19）套用第 k 種 D4 對稱（旋轉 k mod 4 次 90°，k ≥ 4 再左右翻轉）。"""
    x = np.rot90(x, k % 4, axes=(-2, -1))
    if k >= 4:
        x = x[..., ::-1]
    return np.ascontiguousarray(x)


def symmetry_label(label: int, k: int) -> int:
    """Policy 標籤（盤面攤平後的位置，Pass＝362 類的最後一類）跟著盤面做同一個對稱。"""
    if label == PASS_INDEX:
        return label
    g = np.zeros(CELLS, dtype=np.uint8)
    g[label] = 1
    return int(np.argmax(symmetry(g.reshape(BOARD_SIZE, BOARD_SIZE), k)))


_MOVE_RE = re.compile(r";\s*([BW])\[([a-s]{0,2})\]")


def move_identity(sgf_text: str) -> str:
    """手順身分：SGF 原文的落子序列（顏色＋座標）雜湊；不含玩家、執色與 metadata，同盤雙視角得到同一個值。"""
    return hashlib.sha256(";".join(f"{c}{p}" for c, p in _MOVE_RE.findall(sgf_text)).encode()).hexdigest()


_MOVE = re.compile(r";\s*[BW]\[")                    # step-31：一手棋（含 Pass）；只數手數，不必解析整局


def excluded_players(spec: dict[str, Any] | None) -> set[str]:
    """R2-08/step-10：另一份切分（核對 split_hash）指定分區的玩家。未設定時回傳空集合。"""
    if not spec:
        return set()
    split_dir = Path(spec["split_dir"])
    try:
        manifest = json.loads((split_dir / "split_manifest.json").read_text(encoding="utf-8"))
        with (split_dir / "assignments.csv").open(encoding="utf-8", newline="") as fh:
            rows = [(r["player_id"], r["partition"]) for r in csv.DictReader(fh)]
    except (OSError, json.JSONDecodeError, csv.Error, KeyError) as exc:
        raise R2SEError(f"讀不到 exclude_players 的切分 {split_dir}：{exc}") from exc
    if manifest.get("split_hash") != spec["split_hash"]:
        raise R2SEError(f"exclude_players 的切分與設定不符（split_hash {manifest.get('split_hash')}）")
    found = {p for _, p in rows}
    if not set(spec["partitions"]) <= found:
        raise R2SEError(f"切分沒有這些分區：{sorted(set(spec['partitions']) - found)}")
    return {pid for pid, part in rows if part in spec["partitions"]}


def move_window(moves: list[int], window: dict[str, Any] | None) -> list[int]:
    """step-30：``moves`` 是目標玩家的手數（1 起算的全局手數）；回傳訓練可以抽的手。``absolute`` 取手數在 first～last 的手；
    ``relative`` 取目標手中間的比例 first～last（至少一手）。未設定時原樣回傳。"""
    if not window:
        return moves
    if window["kind"] == "absolute":
        return [m for m in moves if window["first"] <= m <= window["last"]]
    n = len(moves)
    return moves[int(n * window["first"]):int(np.ceil(n * window["last"]))]


def _game(text: str, color: str) -> tuple[np.ndarray, Any, list[int]] | None:
    res = parse_sgf(text)
    if res.game is None:
        return None
    moves = target_moves(res.game.moves, color)
    if not moves:
        return None
    return np.asarray(replay(res.game).states, dtype=np.int8), res.game, moves


class GroupDataset(torch.utils.data.Dataset):
    """鍵 ``(局索引, 亂數種子)`` → ``(等級, 分數盤面 (P,18,19,19), Policy 盤面 (Q,18,19,19), Policy 標籤 (Q,))``，
    Q＝``policy_positions``（取抽出的前 Q 手）；無法解析或目標玩家沒有落子時為 None。抽手只用鍵裡的種子（不足 P 手時可重複抽）。"""

    def __init__(self, texts: B.GameTexts, colors: Sequence[str], levels: np.ndarray, positions: int,
                 policy_positions: int = 1, augment: bool = False, features: Sequence[str] = ()):
        if not (len(texts) == len(colors) == len(levels)):
            raise R2SEError("棋譜、執色、等級筆數不同")
        if policy_positions != 1:
            # 同盤多手一起過 BatchNorm 會洩漏較早那手的答案；要支援 >1 得先讓同盤的 Policy 盤面分開正規化
            raise R2SEError("policy_positions 只能是 1（同盤多個 Policy 盤面會經由 BatchNorm 洩漏答案）")
        if positions < 1:
            raise R2SEError("positions 必須是正整數")
        self.texts, self.colors, self.levels, self.positions = texts, list(colors), levels, positions
        self.policy_positions = policy_positions
        self.augment = augment                              # 每局隨機一種 D4 對稱（SE 論文附錄 A 的資料增強）
        self.features = normalize_features(features)       # step-19：選用的輸入特徵層
        self.window: dict[str, Any] | None = None           # step-30：訓練只從這些手抽盤面（None＝全部手）

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, key: tuple[int | tuple[int, ...], int]):
        gi, seed = key
        if isinstance(gi, tuple):
            return self._multi(gi, seed)
        g = _game(self.texts[gi], self.colors[gi])
        if g is None:
            return None
        states, game, moves = g
        moves = move_window(moves, self.window)
        if not moves:
            return None
        rng = np.random.default_rng(seed)
        pick = rng.choice(len(moves), size=self.positions, replace=len(moves) < self.positions)
        color = self.colors[gi]
        sx = np.stack([score_state(states, moves[j], color, self.features) for j in pick])
        qp = pick[: self.policy_positions]
        px = np.stack([policy_state(states, moves[j], color, self.features) for j in qp])
        labels = np.array([move_index(game.moves[moves[j] - 1].point) for j in qp], dtype=np.int64)
        if self.augment:
            # 同一局的分數盤面、Policy 盤面與標籤用同一個對稱；在抽手之後才抽，不改變抽到哪幾手
            k = int(rng.integers(N_SYMMETRIES))
            sx, px = symmetry(sx, k), symmetry(px, k)
            labels = np.array([symmetry_label(int(v), k) for v in labels], dtype=np.int64)
        return int(self.levels[gi]), torch.from_numpy(sx), torch.from_numpy(px), torch.from_numpy(labels)

    def _multi(self, gis: tuple[int, ...], seed: int):
        """比賽式取樣（step-07）：同一玩家的 K 盤，P 個分數盤面依序輪流分配（第 j 盤得 ``len(range(j, P, K))`` 手）；
        Policy 只取第一盤抽到的第一手。任一盤無法解析就整個樣本為 None（由 collate 剔除該組）。"""
        lv = {int(self.levels[g]) for g in gis}
        if len(lv) != 1:
            raise R2SEError("比賽式取樣的 K 盤必須同一等級（同一玩家）")
        rng = np.random.default_rng(seed)
        parts, first = [], None
        for j, gi in enumerate(gis):
            n = len(range(j, self.positions, len(gis)))
            if n == 0:
                continue
            g = _game(self.texts[gi], self.colors[gi])
            if g is None:
                return None
            states, game, moves = g
            moves = move_window(moves, self.window)
            if not moves:
                return None
            pick = rng.choice(len(moves), size=n, replace=len(moves) < n)
            parts.append(np.stack([score_state(states, moves[m], self.colors[gi], self.features) for m in pick]))
            if first is None:
                first = (states, game, moves[pick[0]], self.colors[gi])
        states, game, i, color = first
        sx, px = np.concatenate(parts), policy_state(states, i, color, self.features)[None]
        labels = np.array([move_index(game.moves[i - 1].point)], dtype=np.int64)
        if self.augment:
            k = int(rng.integers(N_SYMMETRIES))
            sx, px = symmetry(sx, k), symmetry(px, k)
            labels = np.array([symmetry_label(int(v), k) for v in labels], dtype=np.int64)
        return lv.pop(), torch.from_numpy(sx), torch.from_numpy(px), torch.from_numpy(labels)


class GroupSampler(torch.utils.data.Sampler):
    """每步 G 組、每組依官方十級順序各抽一局；局與種子都從 ``generator`` 抽（交給 Trainer 保存，Resume 才等價）。

    ``pools[lv]`` 是該級各玩家的局索引陣列。``by_player=True``：先均勻抽玩家、再抽該玩家的一局（玩家等權）；
    ``False``：該級所有局均勻抽（局等權，SE 原法）。``identity[局索引]`` 是手順身分編號：同一步內同一身分只出現一次
    （省略時每局各自一個身分）。
    """

    def __init__(self, pools: Sequence[Sequence[np.ndarray]], *, groups: int, steps: int, generator: torch.Generator,
                 by_player: bool = True, identity: np.ndarray | None = None, games_per_level: int = 1,
                 distinct: bool = False):
        if len(pools) < 2 or any(len(p) == 0 or any(len(a) == 0 for a in p) for p in pools):
            raise R2SEError("至少兩個等級，每個等級都要有玩家，每位玩家都要有棋局")
        self.m = len(pools)                                 # 等級數（step-23：可只用部分等級；預設官方十級）
        self.players = [list(p) for p in pools]
        self.flat = [np.concatenate(p) for p in pools]
        n = int(max(f.max() for f in self.flat)) + 1
        self.identity = np.arange(n) if identity is None else np.asarray(identity)
        if len(self.identity) < n:
            raise R2SEError("identity 長度不足以涵蓋所有局索引")
        if len(np.unique(self.identity[np.concatenate(self.flat)])) < groups * self.m:
            raise R2SEError(f"不同手順的棋局不足 {groups * self.m} 盤（同一步不重複抽同一盤）")
        if any(len(np.unique(self.identity[f])) < groups for f in self.flat):
            raise R2SEError(f"每個等級至少要有 {groups} 盤不同手順的棋局（同一步不重複抽同一盤）")
        self.groups, self.steps, self.generator, self.by_player = groups, steps, generator, by_player
        if games_per_level < 1 or (games_per_level > 1 and not by_player):
            raise R2SEError("games_per_level 須為正整數；大於 1 時需要 by_player（同一玩家的多盤）")
        # step-07 比賽式取樣：K＞1 時鍵為 ((第一盤, 其餘 K−1 盤), 種子)；K＝1 的抽取順序與鍵格式與 step-03 完全相同
        self.games_per_level = games_per_level
        # step-13 修正版：其餘 K−1 盤從同一個池（同一玩家、同一執色，見 load_pools）不放回抽，K 盤互不相同
        if distinct and (games_per_level < 2 or any(len(a) < games_per_level for p in pools for a in p)):
            raise R2SEError("distinct 需要 games_per_level ≥ 2，且每個池至少有 K 盤")
        self.distinct = distinct

    def __len__(self) -> int:
        return self.steps

    def __iter__(self) -> Iterator[list[tuple[int, int]]]:
        for _ in range(self.steps):
            yield self._step()

    def _step(self) -> list[tuple[int, int]]:
        """一步的鍵。同一身分不得重複；跨級有重複手順時，先前的抽取可能用掉後面等級僅有的身分，所以失敗就整步重抽，
        有上限、不可行時報錯而不是卡住。所有亂數都來自 generator，結果可重現。"""
        for _attempt in range(STEP_RETRIES):
            keys, used, ok = [], set(), True
            for _g in range(self.groups):
                for lv in range(self.m):
                    for _try in range(DRAW_RETRIES):
                        games, gi = self._draw(lv)
                        if int(self.identity[gi]) not in used:
                            break
                    else:
                        ok = False
                        break
                    used.add(int(self.identity[gi]))          # 只有第一盤提供 Policy 樣本：它的手順身分在同一步不重複
                    item: int | tuple[int, ...] = gi
                    if self.games_per_level > 1 and self.distinct:
                        others = games[games != gi]
                        pick = torch.randperm(len(others), generator=self.generator)[: self.games_per_level - 1]
                        item = (gi, *(int(others[int(j)]) for j in pick))
                    elif self.games_per_level > 1:
                        item = (gi, *(int(games[int(torch.randint(len(games), (1,), generator=self.generator))])
                                      for _ in range(self.games_per_level - 1)))
                    keys.append((item, int(torch.randint(2 ** 62, (1,), generator=self.generator))))
                if not ok:
                    break
            if ok:
                return keys
        raise R2SEError(f"重試 {STEP_RETRIES} 次仍無法在同一步不重複手順下抽滿 {self.groups} 組：各級棋局的手順身分重疊太多")

    def _draw(self, lv: int) -> tuple[np.ndarray, int]:
        """回傳（抽到的玩家的局陣列，或該級全部局；其中抽出的一局）。"""
        if self.by_player:
            games = self.players[lv][int(torch.randint(len(self.players[lv]), (1,), generator=self.generator))]
        else:
            games = self.flat[lv]
        return games, int(games[int(torch.randint(len(games), (1,), generator=self.generator))])


def collate(items: list, *, positions: int, m: int = len(LEVELS)):
    """依組重排成 ``(分數盤面 (G,10,P,C,19,19), Policy 盤面 (G·10·P,…), 標籤, 剔除的組數)``；C＝18＋特徵層。
    某組有任何一級無法取樣就整組剔除（排序損失需要完整的十級）；全部剔除時前三項為 None。"""
    n_groups = len(items) // m
    keep = [g for g in range(n_groups) if all(items[g * m + lv] is not None for lv in range(m))]
    if not keep:
        return None, None, None, n_groups
    for g in keep:
        for lv in range(m):
            if items[g * m + lv][0] != lv:
                raise R2SEError("取樣順序錯誤：組內等級必須依官方十級順序")
    sx = torch.stack([items[g * m + lv][1] for g in keep for lv in range(m)])
    sx = sx.view(len(keep), m, positions, *sx.shape[-3:])
    px = torch.cat([items[g * m + lv][2] for g in keep for lv in range(m)])
    labels = torch.cat([items[g * m + lv][3] for g in keep for lv in range(m)])
    return sx, px, labels, n_groups - len(keep)


def make_loader(ds: GroupDataset, sampler: GroupSampler, *, workers: int, device: torch.device):
    """不保留 worker：每個 Epoch 建新 iterator，Resume 前後抽亂數的次數一致（同 R2-00 的處理）。"""
    extra: dict[str, Any] = {"persistent_workers": False, "prefetch_factor": PREFETCH_FACTOR} if workers > 0 else {}
    return torch.utils.data.DataLoader(ds, batch_sampler=sampler, num_workers=workers,
                                       collate_fn=functools.partial(collate, positions=ds.positions, m=sampler.m),
                                       pin_memory=device.type == "cuda", **extra)


# --- 模型與損失 -------------------------------------------------------------

class SENet(nn.Module):
    """``n_out=1``：SE 的純量分數 head（排序損失）。``n_out=10``：R2-02 對照的十級分類 head（交叉熵）；``score()`` 回傳期望等級
    （Σ_c c·softmax(z)_c，越大越強），所以單調性診斷與 ``r2_04_decode`` 的錨點判級可以照用。"""

    def __init__(self, channels: int, blocks: int, n_out: int = 1, in_channels: int = IN_CHANNELS):
        super().__init__()
        if n_out not in (1, len(LEVELS)):
            raise R2SEError(f"分數 head 只能輸出 1（排序）或 {len(LEVELS)}（十級分類）")
        self.n_out = n_out
        self.trunk = ResNetTrunk(in_channels, channels, blocks)
        self.p_conv, self.p_bn = nn.Conv2d(channels, 2, 1), nn.BatchNorm2d(2)
        self.p_fc = nn.Linear(2 * CELLS, CELLS + 1)
        self.s_conv, self.s_bn = nn.Conv2d(channels, 1, 1), nn.BatchNorm2d(1)
        self.s_fc1, self.s_fc2 = nn.Linear(CELLS, 256), nn.Linear(256, n_out)

    def policy_head(self, h: torch.Tensor) -> torch.Tensor:
        return self.p_fc(F.relu(self.p_bn(self.p_conv(h))).flatten(1))

    def score_head(self, h: torch.Tensor) -> torch.Tensor:
        """排序：``(N,)`` 分數；十級分類：``(N, 10)`` logits。"""
        out = self.s_fc2(F.relu(self.s_fc1(F.relu(self.s_bn(self.s_conv(h))).flatten(1))))
        return out.squeeze(1) if self.n_out == 1 else out

    def score(self, x: torch.Tensor) -> torch.Tensor:
        out = self.score_head(self.trunk(x))
        if self.n_out == 1:
            return out
        levels = torch.arange(self.n_out, device=out.device, dtype=torch.float32)
        return torch.softmax(out.float(), dim=1) @ levels

    def forward(self, score_x: torch.Tensor, policy_x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """兩種盤面**分開**過主幹（BatchNorm 統計量各自獨立，落子後盤面不會經由統計量影響 Policy）；
        回傳 ``(分數 (N_s,), Policy logits (N_p, 362))``。"""
        return self.score_head(self.trunk(score_x)), self.policy_head(self.trunk(policy_x))


def rank_loss(s_bar: torch.Tensor) -> torch.Tensor:
    """``s_bar``：``(G, m)``，各級平均分數，第 1 維由弱到強。多等級排序損失（各前綴中最強者的 softmax 負對數，取平均）。"""
    if s_bar.dim() != 2 or s_bar.shape[1] < 2:
        raise R2SEError("排序損失需要 (組數, ≥2 個等級)")
    terms = [torch.logsumexp(s_bar[:, : i + 1], dim=1) - s_bar[:, i] for i in range(1, s_bar.shape[1])]
    return torch.stack(terms, dim=1).mean()


OBJECTIVES = ("rank", "classify")


def make_loss_fn(device: torch.device, precision: str, record: dict[str, float] | None = None, objective: str = "rank"):
    """``rank``：L_rank＋L_policy（SE）。``classify``（R2-02 對照）：每個分數盤面對自己的等級做十類交叉熵＋L_policy；
    組內第 m 個等級就是官方 ``LEVELS`` 的第 m 級（取樣依官方順序，collate 已檢查）。"""
    if objective not in OBJECTIVES:
        raise R2SEError(f"objective 只能是 {OBJECTIVES}")

    def loss_fn(model: nn.Module, batch: Any) -> torch.Tensor:
        sx, px, labels = batch
        g, m, p = sx.shape[:3]
        with B.autocast(device, precision):
            s, logits = model(sx.to(device, non_blocking=True).flatten(0, 2).float(),
                              px.to(device, non_blocking=True).float())
        l_pol = F.cross_entropy(logits.float(), labels.to(device, non_blocking=True))
        if objective == "rank":
            l_main = rank_loss(s.float().view(g, m, p).mean(dim=2))
        else:
            target = torch.arange(m, device=s.device).view(1, m, 1).expand(g, m, p).reshape(-1)
            l_main = F.cross_entropy(s.float(), target)
        if record is not None:
            record["rank" if objective == "rank" else "cls"], record["policy"] = float(l_main.detach()), float(l_pol.detach())
        return l_main + l_pol
    return loss_fn


class _Steps:
    """Trainer 逐步迭代的包裝：剔除整批取樣失敗的步、累計剔除組數，每 ``log_every`` 步寫一行（含兩項損失與每秒盤面數）。"""

    def __init__(self, loader, path: Path | None, *, log_every: int, record: dict[str, float], device: torch.device,
                 warmup: int = 0, limit: int | None = None, segment: int = 0, track: bool = False):
        self.loader, self.path, self.log_every, self.record, self.device = loader, path, log_every, record, device
        self.warmup, self.limit = warmup, limit
        # bench 專用（step-11）：計時從取第一個量測批次之前開始，並逐步記（恢復時間, 取得批次時間, 盤面數）；
        # 兩者之差是等資料的時間。訓練不開，路徑與 step-10 之前相同
        self.track = track
        self.marks: list[tuple[float, float, int]] = []
        self.t_end = 0.0
        self.segment = segment                              # 每次迭代（Trainer 的一個 Epoch）加 1；Resume 時從已完成的段數起算
        self.last_yielded = 0                               # 最近一次迭代實際交給 Trainer 的步數（整批剔除的步不算）
        self.dropped_groups, self.states, self.seconds, self.steps = 0, 0, 0.0, 0
        self.history: list[dict[str, float]] = []

    def __len__(self) -> int:
        return len(self.loader) if self.limit is None else self.limit

    def _sync(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def __iter__(self):
        t_start, n = 0.0, 0
        states0 = self.states                               # 本段的速度只算本段的盤面
        self.segment += 1
        if self.track and self.warmup == 0:
            self._sync()
            t_start = time.perf_counter()
        t_resume = t_start
        for sx, px, labels, dropped in self.loader:
            t_got = time.perf_counter()
            self.dropped_groups += dropped
            if sx is None:
                continue
            if not self.track and n == self.warmup:
                self._sync()
                t_start = time.perf_counter()
            n_states = sx.shape[0] * sx.shape[1] * sx.shape[2] + px.shape[0]
            yield sx, px, labels
            if n >= self.warmup:
                self.states += n_states
                self.steps += 1
                if self.track:
                    self.marks.append((t_resume, t_got, n_states))
            n += 1
            if self.track and n == self.warmup:
                self._sync()
                t_start = time.perf_counter()
            if self.record:
                self.history.append({"step": n, **self.record})
            if self.path is not None and n % self.log_every == 0:
                self._sync()
                el = time.perf_counter() - t_start
                with self.path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps({"at": utc_now(), "segment": self.segment, "step": n, "of": len(self),
                                         "loss_rank": self.record.get("rank"), "loss_cls": self.record.get("cls"),
                                         "loss_policy": self.record.get("policy"),
                                         "states_per_second": round((self.states - states0) / el, 1) if el > 0 else None,
                                         "dropped_groups": self.dropped_groups,
                                         "gpu_peak_allocated_gib": round(torch.cuda.max_memory_allocated(self.device) / GIB, 3)
                                         if self.device.type == "cuda" else None}, ensure_ascii=False) + "\n")
            if self.limit is not None and n >= self.limit:
                break                                       # 不再取下一批：DataLoader 的收尾不計入時間
            t_resume = time.perf_counter()
        self._sync()
        self.t_end = time.perf_counter()
        self.seconds += self.t_end - t_start if n > self.warmup else 0.0
        self.last_yielded = n


WAIT_EPS = 0.002                                    # 取批次超過 2 ms 視為在等資料（批次已備妥時只要數十微秒）


def steady_rate(marks: Sequence[tuple[float, float, int]], t_end: float, *, min_steps: int = 5) -> dict[str, Any]:
    """由 ``_Steps(track=True)`` 的逐步紀錄算等資料的比例與穩定速度。
    預取緩衝（worker 數 × ``PREFETCH_FACTOR`` 批）在暖身時可能裝滿，量測窗前段吃的是現成批次，整窗平均會高估。
    第一次明顯等資料（取批次 > ``WAIT_EPS``）表示緩衝已排空，從那一步起算的才是穩定速度。從未等資料
    （``steady_from_step`` 為 None）時有兩種可能：GPU 才是瓶頸，或緩衝在量測窗內沒排空；要對照同 worker 數的
    ``loader_only``（取用端不等待，沒有這個偏差）判讀。"""
    if not marks:
        return {"data_wait_seconds": None, "data_wait_fraction": None, "steady_from_step": None,
                "steady_states_per_second": None}
    waits = [got - resume for resume, got, _ in marks]
    span = t_end - marks[0][0]
    first = next((i for i, w in enumerate(waits) if w > WAIT_EPS), None)
    steady = None
    if first is not None and len(marks) - first >= min_steps and t_end > marks[first][0]:
        steady = round(sum(m[2] for m in marks[first:]) / (t_end - marks[first][0]), 1)
    return {"data_wait_seconds": round(sum(waits), 3), "data_wait_fraction": round(sum(waits) / span, 4) if span > 0 else None,
            "steady_from_step": first, "steady_states_per_second": steady}


# --- 設定 -------------------------------------------------------------------

RUN_KEYS = {"input": str, "split_dir": str, "data_kind": str, "train_partition": str, "diagnostic_partition": str,
            "sampling": str, "seed": int, "positions": int, "policy_positions": int, "workers": int, "precision": str, "lr": float, "momentum": float, "weight_decay": float}
SMOKE_KEYS = {"blocks": int, "channels": int, "groups": int, "max_steps": int, "log_every": int,
              "diagnostic_players_per_level": int, "diagnostic_games_per_player": int}
TRAIN_KEYS = {"blocks": int, "channels": int, "groups": int, "segments": int, "steps_per_segment": int, "log_every": int,
              "diagnostic_players_per_level": int, "diagnostic_games_per_player": int}
# step-05（SE 論文配方）：未設定時行為與 step-03 相同
TRAIN_OPTIONAL = ("augment", "lr_halve_after_segment", "games_per_level", "objective", "k_sampling", "input_features", "levels", "move_window",
                  "min_moves", "exclude_players", "player_fraction", "merge_partitions")
# step-13：K＞1 時其餘 K−1 盤怎麼抽。replacement＝step-07（玩家池不分執色、放回抽）；
# distinct_same_color＝池按（等級、玩家、執色）、只收至少 K 盤的池、K 盤不放回（比賽一題是同一玩家同一執色的不同盤）
K_SAMPLINGS = ("replacement", "distinct_same_color")
# step-11（H200 實測）：未設定時 bench 只量 end_to_end、用 run.workers、每級 1 盤（與 step-10 之前相同）
BENCH_MODES = ("end_to_end", "loader_only", "gpu_only")
PREFETCH_FACTOR = 2                                 # DataLoader 每個 worker 預先備好的批數


def load_config(path: Path) -> dict[str, Any]:
    try:
        cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError) as exc:
        raise R2SEError(f"無法讀取設定 {path}：{exc}") from exc
    run = cfg.get("run") if isinstance(cfg, dict) else None
    if not isinstance(run, dict):
        raise R2SEError(f"{path} 需要 run 區段")

    def check(section: dict[str, Any], keys: dict[str, type], where: str) -> None:
        unknown = sorted(set(section) - set(keys))
        if unknown:
            raise R2SEError(f"{where} 有不認得的鍵：{unknown}")
        for k, typ in keys.items():
            v = section.get(k)
            ok = isinstance(v, (int, float)) and not isinstance(v, bool) if typ is float else isinstance(v, typ) and not isinstance(v, bool)
            if not ok:
                raise R2SEError(f"{where}.{k} 型別應為 {typ.__name__}：{v!r}")

    check({k: v for k, v in run.items() if k not in ("bench", "smoke", "train")}, RUN_KEYS, "run")
    if run["train_partition"] != B.TRAIN_PARTITION or run["diagnostic_partition"] != B.SELECTION_PARTITION:
        raise R2SEError(f"擬合只能用 {B.TRAIN_PARTITION!r}、診斷只能用 {B.SELECTION_PARTITION!r}")
    if run["precision"] not in B.PRECISIONS:
        raise R2SEError(f"precision 只能是 {B.PRECISIONS}")
    if run["sampling"] not in ("player", "game"):
        raise R2SEError("sampling 只能是 player（先抽玩家）或 game（按局均勻）")
    if run["positions"] < 1 or run["policy_positions"] != 1:
        raise R2SEError("run.positions 須為正整數；run.policy_positions 只能是 1（同盤多個 Policy 盤面會經由 BatchNorm 洩漏答案）")
    if run["workers"] < 0 or run["seed"] < 0 or not run["lr"] > 0:
        raise R2SEError("workers／seed 不可為負、lr 須為正")
    smoke = run.get("smoke")
    if not isinstance(smoke, dict):
        raise R2SEError("run.smoke 必須是 mapping")
    check(smoke, SMOKE_KEYS, "run.smoke")
    if min(smoke.values()) < 1:
        raise R2SEError("run.smoke 的值都必須是正整數")
    train = run.get("train")
    if not isinstance(train, dict):
        raise R2SEError("run.train 必須是 mapping")
    check({k: v for k, v in train.items() if k not in TRAIN_OPTIONAL}, TRAIN_KEYS, "run.train")
    if min(train[k] for k in TRAIN_KEYS) < 1:
        raise R2SEError("run.train 的值都必須是正整數")
    if not isinstance(train.get("augment", False), bool):
        raise R2SEError("run.train.augment 必須是 true／false")
    halve = train.get("lr_halve_after_segment")
    if halve is not None and (not isinstance(halve, int) or isinstance(halve, bool) or not 1 <= halve < train["segments"]):
        raise R2SEError("run.train.lr_halve_after_segment 必須是 1 到 segments−1 的整數（第幾段之後學習率減半）")
    k = train.get("games_per_level", 1)
    if not isinstance(k, int) or isinstance(k, bool) or not 1 <= k <= run["positions"] \
            or (k > 1 and run["sampling"] != "player"):
        raise R2SEError("run.train.games_per_level 必須是 1 到 positions 的整數；大於 1 時 sampling 必須是 player")
    ks = train.get("k_sampling", "replacement")
    if ks not in K_SAMPLINGS or (ks == "distinct_same_color" and k < 2):
        raise R2SEError(f"run.train.k_sampling 只能是 {K_SAMPLINGS}；distinct_same_color 需要 games_per_level ≥ 2")
    if ks == "distinct_same_color" and (run.get("bench") or {}).get("match_train"):
        raise R2SEError("bench.match_train 尚未支援 k_sampling: distinct_same_color")
    if "min_moves" in train and (not isinstance(train["min_moves"], int) or isinstance(train["min_moves"], bool) or train["min_moves"] < 1):
        raise R2SEError("run.train.min_moves 必須是正整數")
    ex = train.get("exclude_players")
    if ex is not None and not (isinstance(ex, dict) and set(ex) == {"split_dir", "partitions", "split_hash"} and isinstance(ex["split_dir"], str) and isinstance(ex["split_hash"], str)
                               and isinstance(ex["partitions"], list) and ex["partitions"] and all(isinstance(v, str) for v in ex["partitions"])):
        raise R2SEError("run.train.exclude_players 必須是 {split_dir, partitions（非空清單）, split_hash}")
    mp = train.get("merge_partitions")
    if mp is not None and mp != [B.SELECTION_PARTITION]:
        raise R2SEError(f"run.train.merge_partitions 只能是 [{B.SELECTION_PARTITION!r}]：Calibration、Validation、Holdout 不可併入訓練")
    pf = train.get("player_fraction")
    if pf is not None and not (isinstance(pf, dict) and set(pf) - {"part"} == {"keep", "seed"} and isinstance(pf["keep"], float) and 0 < pf["keep"] < 1
                               and isinstance(pf["seed"], int) and not isinstance(pf["seed"], bool) and pf["seed"] >= 0
                               and pf.get("part", "first") in ("first", "rest")):
        raise R2SEError("run.train.player_fraction 必須是 {keep（0 到 1 之間的小數）, seed（非負整數）}，可選 part（first／rest）")
    win = train.get("move_window")
    if win is not None:
        ok = isinstance(win, dict) and set(win) == {"kind", "first", "last"}
        if ok and win["kind"] == "absolute":
            ok = all(isinstance(win[k], int) and not isinstance(win[k], bool) for k in ("first", "last")) and 1 <= win["first"] <= win["last"]
        elif ok:
            ok = win["kind"] == "relative" and all(isinstance(win[k], float) for k in ("first", "last")) and 0 <= win["first"] < win["last"] <= 1
        if not ok:
            raise R2SEError("run.train.move_window 必須是 {kind: absolute, first, last}（手數整數）或 {kind: relative, first, last}（0～1 的比例）")
    if train.get("objective", "rank") not in OBJECTIVES:
        raise R2SEError(f"run.train.objective 只能是 {OBJECTIVES}（rank＝SE 排序損失；classify＝R2-02 十級分類對照）")
    if "levels" in train:
        lv = train["levels"]
        if not isinstance(lv, list) or len(lv) < 2 or len(set(lv)) != len(lv) or not set(lv) <= set(LEVELS) \
                or lv != [x for x in LEVELS if x in lv]:
            raise R2SEError(f"run.train.levels 必須是官方順序 {list(LEVELS)} 的不重複子集、至少 2 級")
        if train.get("objective", "rank") != "rank" or (run.get("bench") or {}).get("match_train"):
            raise R2SEError("run.train.levels 只支援排序損失（objective: rank），且不能與 bench.match_train 同時使用")
    if "input_features" in train:
        if not isinstance(train["input_features"], list) or not train["input_features"]:
            raise R2SEError(f"run.train.input_features 必須是非空清單（{list(FEATURES)} 的子集）")
        normalize_features(train["input_features"])
        if (run.get("bench") or {}).get("match_train"):
            raise R2SEError("bench.match_train 尚未支援 input_features")
    bench = run.get("bench")
    if not isinstance(bench, dict) or not isinstance(bench.get("candidates"), list) or not bench["candidates"]:
        raise R2SEError("run.bench.candidates 必須是非空清單（區塊:通道:每步組數）")
    for k in ("warmup", "steps"):
        if not isinstance(bench.get(k), int) or isinstance(bench.get(k), bool) or bench[k] < (0 if k == "warmup" else 1):
            raise R2SEError(f"run.bench.{k} 不合法")
    parse_candidates(bench["candidates"])
    modes = bench.get("modes", ["end_to_end"])
    if not isinstance(modes, list) or not modes or len(set(modes)) != len(modes) or not set(modes) <= set(BENCH_MODES):
        raise R2SEError(f"run.bench.modes 必須是不重複、非空的 {BENCH_MODES} 子集")
    workers = bench.get("workers", [run["workers"]])
    if not isinstance(workers, list) or not workers or len(set(workers)) != len(workers) \
            or not all(isinstance(w, int) and not isinstance(w, bool) and w >= 0 for w in workers):
        raise R2SEError("run.bench.workers 必須是不重複、非負整數的非空清單（只有 loader_only 會掃描）")
    if not isinstance(bench.get("match_train", False), bool):
        raise R2SEError("run.bench.match_train 必須是 true／false")
    unknown = sorted(set(bench) - {"candidates", "warmup", "steps", "modes", "workers", "match_train"})
    if unknown:
        raise R2SEError(f"run.bench 有不認得的鍵：{unknown}")
    return run


def parse_candidates(items: Sequence[str]) -> list[tuple[int, int, int]]:
    out = []
    for it in items:
        parts = str(it).split(":")
        if len(parts) != 3 or not all(p.isdigit() and int(p) > 0 for p in parts):
            raise R2SEError(f"候選格式為 區塊:通道:每步組數（正整數）：{it!r}")
        out.append(tuple(int(p) for p in parts))
    if len(set(out)) != len(out):
        raise R2SEError("候選重複")
    return out


# --- 資料讀取 ---------------------------------------------------------------

def load_pools(run: dict[str, Any], *, by_color_min_games: int | None = None,
               stats: dict[str, Any] | None = None, levels: Sequence[str] | None = None, min_moves: int | None = None,
               dropped: dict[str, int] | None = None, exclude: set[str] | None = None, excluded: dict[str, Any] | None = None,
               player_fraction: dict[str, Any] | None = None, merge_partitions: Sequence[str] | None = None
               ) -> tuple[dict[str, Any], GroupDataset, list[list[np.ndarray]], np.ndarray, list[dict[str, Any]]]:
    """Train 的全部棋局（依等級、再依玩家分池）、各局的手順身分編號，與 Pilot 的棋局（只供診斷）。

    ``levels``（step-23）：只用這些等級（官方順序）；池的第 k 個是 ``levels[k]``，資料集回傳的等級也是這個序號，
    其他等級的棋局留在資料集裡但抽不到。

    ``min_moves``（step-31）：總手數少於這個數的棋局不進池（留在資料集裡但抽不到）；``dropped`` 傳入時填各級剔除的局數。

    ``exclude``（R2-08/step-10）：這些玩家的棋局不進池；``excluded`` 傳入時填實際排除的人數、局數與玩家清單雜湊。

    ``player_fraction``（step-33）：每級依 ``{keep, seed}`` 的雜湊順序只留前 ``keep`` 比例的玩家（無條件進位，兩個執色一起留）；
    ``part: rest``（step-35）改留其餘的玩家。

    ``merge_partitions``（step-34）：這些分區的棋局也進訓練池。

    ``by_color_min_games``（step-13）：池改按（等級、玩家、執色），只留至少這麼多盤的池；``stats`` 傳入時填各級
    保留的池數與棋局數（被排除的棋局仍在資料集裡，只是抽不到）。"""
    split_manifest, games = partition_games(run["input"], Path(run["split_dir"]), run["data_kind"],
                                            (run["train_partition"], run["diagnostic_partition"]))
    tr = list(games[run["train_partition"]])
    for part in merge_partitions or ():
        tr += games[part]
    if not tr:
        raise R2SEError("Train 切分沒有棋局")
    names = list(levels) if levels else list(LEVELS)
    pos = {name: k for k, name in enumerate(names)}
    lv_of = np.array([pos.get(r["rank"], -1) for r in tr], dtype=np.int64)
    ds = GroupDataset(B.GameTexts([r["sgf_content"] for r in tr]), [r["color"].strip().lower() for r in tr], lv_of,
                      run["positions"], run["policy_positions"])
    by: dict[tuple, list[int]] = {}
    hit: dict[str, int] = {}
    for i, r in enumerate(tr):
        if lv_of[i] < 0:
            continue
        if exclude and r["player_id"] in exclude:
            hit[r["player_id"]] = hit.get(r["player_id"], 0) + 1
            continue
        if min_moves and len(_MOVE.findall(r["sgf_content"])) < min_moves:
            if dropped is not None:
                dropped[r["rank"]] = dropped.get(r["rank"], 0) + 1
            continue
        key = (int(lv_of[i]), r["player_id"])
        by.setdefault(key if by_color_min_games is None else (*key, r["color"].strip().lower()), []).append(i)
    if excluded is not None and exclude:
        excluded.update(players=len(hit), games=sum(hit.values()), players_sha256=hashlib.sha256("\n".join(sorted(hit)).encode()).hexdigest())
    if player_fraction:
        def order(player: str) -> str:
            return hashlib.sha256(f"{player_fraction['seed']}|{player}".encode()).hexdigest()
        chosen = set()
        for lv in range(len(names)):
            players = sorted({k[1] for k in by if k[0] == lv}, key=order)
            cut = math.ceil(len(players) * player_fraction["keep"])
            chosen |= {(lv, q) for q in (players[cut:] if player_fraction.get("part", "first") == "rest" else players[:cut])}
        by = {k: v for k, v in by.items() if k[:2] in chosen}
    keep = {k for k in by if by_color_min_games is None or len(by[k]) >= by_color_min_games}
    pools = [[np.array(by[k], dtype=np.int64) for k in sorted(k for k in keep if k[0] == lv)] for lv in range(len(names))]
    if stats is not None and by_color_min_games is not None:
        for lv, name in enumerate(names):
            all_k = [k for k in by if k[0] == lv]
            n_all = sum(len(by[k]) for k in all_k)
            n_kept = sum(len(by[k]) for k in all_k if k in keep)
            stats[name] = {"pools": len(all_k), "pools_kept": sum(k in keep for k in all_k), "games": n_all,
                           "games_kept": n_kept, "games_kept_fraction": round(n_kept / n_all, 4) if n_all else None}
    ids: dict[str, int] = {}
    identity = np.array([ids.setdefault(move_identity(r["sgf_content"]), len(ids)) for r in tr], dtype=np.int64)
    return split_manifest, ds, pools, identity, games[run["diagnostic_partition"]]


def diagnostic_sample(games: list[dict[str, Any]], players_per_level: int, games_per_player: int,
                      seed: int) -> list[dict[str, Any]]:
    """每級以種子雜湊排序取 ``players_per_level`` 位玩家、每人取 ``games_per_player`` 局（玩家等權；與輸入順序無關）。"""
    def h(*parts: Any) -> str:
        return hashlib.sha256("|".join([R2_04_VERSION, str(seed), *map(str, parts)]).encode()).hexdigest()
    out = []
    for lv in LEVELS:
        by: dict[str, list[dict[str, Any]]] = {}
        for g in games:
            if g["rank"] == lv:
                by.setdefault(g["player_id"], []).append(g)
        for pid in sorted(by, key=lambda p: h("player", p))[:players_per_level]:
            out += sorted(by[pid], key=lambda g: h("game", g["game_id"]))[:games_per_player]
    return out


@torch.no_grad()
def game_scores(model: SENet, games: list[dict[str, Any]], *, device: torch.device, precision: str,
                batch_size: int = 512, features: Sequence[str] = ()) -> np.ndarray:
    """每局目標玩家**全部**落子（剛落子後的盤面）的平均分數；無法解析的局為 NaN。``features``＝模型的輸入特徵。"""
    model.eval()
    out = np.full(len(games), np.nan)
    for gi, g in enumerate(games):
        color = g["color"].strip().lower()
        parsed = _game(g["sgf_content"], color)
        if parsed is None:
            continue
        states, _, moves = parsed
        x = torch.from_numpy(np.stack([score_state(states, i, color, features) for i in moves]))
        vals = []
        for k in range(0, len(x), batch_size):
            with B.autocast(device, precision):
                vals.append(model.score(x[k:k + batch_size].to(device).float()).float().cpu())
        out[gi] = float(torch.cat(vals).mean())
    return out


def spearman(a: np.ndarray, b: np.ndarray) -> float | None:
    from scipy.stats import spearmanr
    ok = ~(np.isnan(a) | np.isnan(b))
    if ok.sum() < 3:
        return None
    r = spearmanr(a[ok], b[ok]).statistic
    return None if np.isnan(r) else float(r)


def monotonicity(model: SENet, sample: list[dict[str, Any]], *, device: torch.device, precision: str,
                 features: Sequence[str] = ()) -> dict[str, Any]:
    """診斷樣本上每局平均分數對等級的單調性：玩家層級與局層級 Spearman、各級中位數與遞增的相鄰對數。"""
    scores = game_scores(model, sample, device=device, precision=precision, features=features)
    lv = np.array([RANK_TO_ID[g["rank"]] for g in sample], dtype=float)
    pids = sorted({g["player_id"] for g in sample})
    p_score = np.array([np.nanmean([s for g, s in zip(sample, scores) if g["player_id"] == p]) for p in pids])
    p_level = np.array([next(RANK_TO_ID[g["rank"]] for g in sample if g["player_id"] == p) for p in pids], dtype=float)
    medians = {L: (float(np.nanmedian(scores[lv == i])) if np.any(~np.isnan(scores[lv == i])) else None)
               for i, L in enumerate(LEVELS)}
    med_vals = [medians[L] for L in LEVELS]
    return {"games": len(sample), "players": len(pids), "games_failed": int(np.isnan(scores).sum()),
            "spearman_player_mean_score_vs_level": spearman(p_score, p_level),
            "spearman_game_mean_score_vs_level": spearman(scores, lv),
            "median_score_by_level": medians,
            "median_increasing_pairs": sum(1 for a, b in zip(med_vals, med_vals[1:])
                                           if a is not None and b is not None and b > a)}


# --- 子指令 -----------------------------------------------------------------

def _optimizer(model: nn.Module, run: dict[str, Any]) -> torch.optim.Optimizer:
    return torch.optim.SGD(model.parameters(), lr=float(run["lr"]), momentum=float(run["momentum"]),
                           weight_decay=float(run["weight_decay"]))


def bench(args: argparse.Namespace) -> dict[str, Any]:
    run = load_config(Path(args.config))
    out_dir = Path(args.run_dir)
    if out_dir.exists() and any(out_dir.iterdir()):
        raise R2SEError(f"{out_dir} 已有內容；實測結果不覆寫，請換目錄")
    device = B.resolve_device(args.device)
    if device.type != "cuda":
        raise R2SEError("顯存實測需要 CUDA")
    b = run["bench"]
    cands = parse_candidates(b["candidates"])
    modes = b.get("modes", ["end_to_end"])
    pipeline = bench_pipeline(run)
    split_manifest, ds, pools, identity, _ = load_pools(run)
    ds.augment = pipeline["augment"]
    results, gpu_only, loader_only = [], [], []
    for blocks, channels, groups in cands:
        for mode, out in (("end_to_end", results), ("gpu_only", gpu_only)):
            if mode not in modes:
                continue
            seed_info = seed_everything(run["seed"], deterministic=True)
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            rec: dict[str, Any] = {"blocks": blocks, "channels": channels, "groups": groups, "oom": False, "seed": seed_info,
                                   "states_per_step": groups * len(LEVELS) * (run["positions"] + run["policy_positions"])}
            try:
                if mode == "end_to_end":
                    rec.update(_bench_one(run, ds, pools, identity, device, blocks, channels, groups, pipeline))
                else:
                    rec.update(_bench_gpu_only(run, device, blocks, channels, groups, pipeline))
            except torch.cuda.OutOfMemoryError as exc:
                rec.update(oom=True, error=str(exc).splitlines()[0])
            except TrainingAnomaly as exc:
                rec.update(anomaly=True, error=str(exc))
            gc.collect()
            torch.cuda.empty_cache()
            rec["peak_reserved_gib"] = round(rec["peak_reserved_bytes"] / GIB, 3) if "peak_reserved_bytes" in rec else None
            rec["fits_7gib"] = rec["peak_reserved_gib"] is not None and rec["peak_reserved_gib"] < 7.0
            out.append(rec)
    if "loader_only" in modes:
        for groups in sorted({c[2] for c in cands}):
            for w in b.get("workers", [run["workers"]]):
                loader_only.append(loader_throughput(run, ds, pools, identity, groups=groups, workers=w,
                                                     games_per_level=pipeline["games_per_level"], device=device))
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {"run_id": out_dir.name, "experiment_id": "R2-04", "kind": "vram_throughput_bench", "r2_04_version": R2_04_VERSION,
              "candidates": results, "precision": run["precision"], "positions": run["positions"],
              "warmup_steps": b["warmup"], "measured_steps": b["steps"], "workers": run["workers"],
              "selection": "未做：只量測；模型規模另行決定",
              "data_hash": split_manifest.get("data_hash"), "split_hash": split_manifest.get("split_hash"),
              "environment": {**environment(), "device": str(device)}, "git_commit": B._git("rev-parse", "HEAD"),
              "git_dirty": bool(B._git("status", "--porcelain")), "created_at": utc_now(), "paid_gpu_cost": 0}
    if modes != ["end_to_end"] or b.get("match_train", False) or "workers" in b:
        # step-11 的欄位只在用到新選項時出現：舊設定的 bench.json 與 step-10 之前相同
        report.update(modes=modes, pipeline=pipeline, gpu_only=gpu_only, loader_only=loader_only,
                      cpu_count=os.cpu_count(), cpu_affinity=len(os.sched_getaffinity(0)))
    B._write_json(out_dir / "bench.json", report)
    return report


def bench_pipeline(run: dict[str, Any]) -> dict[str, Any]:
    """bench 的取樣與損失：``match_train`` 時照 ``run.train``（每級 K 盤、資料增強、損失），否則為 step-10 之前的預設。"""
    tr = run["train"] if run["bench"].get("match_train", False) else {}
    return {"match_train": bool(tr), "games_per_level": int(tr.get("games_per_level", 1)),
            "augment": bool(tr.get("augment", False)), "objective": tr.get("objective", "rank")}


def _timed_fit(run, device, model, loader, objective: str) -> dict[str, Any]:
    """與訓練同一個 Trainer 跑 warmup＋steps 步，量 warmup 之後的每秒盤面數與峰值顯存。"""
    record: dict[str, float] = {}
    b = run["bench"]
    timed = _Steps(loader, None, log_every=10 ** 9, record=record, device=device, warmup=b["warmup"],
                   limit=b["warmup"] + b["steps"], track=True)
    with tempfile.TemporaryDirectory(prefix="r2_04_bench_") as tmp:
        Trainer(model=model, optimizer=_optimizer(model, run), loss_fn=make_loss_fn(device, run["precision"], record, objective),
                run_dir=tmp).fit(timed, epochs=1, resume=False)
    return {**steady_rate(timed.marks, timed.t_end),
            "states_per_second": round(timed.states / timed.seconds, 1) if timed.seconds else None,
            "steps_per_second": round(timed.steps / timed.seconds, 3) if timed.seconds else None,
            "measured_steps": timed.steps, "measured_seconds": round(timed.seconds, 2),
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(device),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(device),
            "params": int(sum(p.numel() for p in model.parameters())),
            "last_loss": dict(record)}


def _bench_one(run, ds, pools, identity, device, blocks, channels, groups, pipeline) -> dict[str, Any]:
    model = SENet(channels, blocks, n_out=1 if pipeline["objective"] == "rank" else len(LEVELS)).to(device)
    gen = torch.Generator().manual_seed(run["seed"])
    steps = run["bench"]["warmup"] + run["bench"]["steps"]
    loader = make_loader(ds, GroupSampler(pools, groups=groups, steps=steps, generator=gen,
                                          by_player=run["sampling"] == "player", identity=identity,
                                          games_per_level=pipeline["games_per_level"]),
                         workers=run["workers"], device=device)
    return {**_timed_fit(run, device, model, loader, pipeline["objective"]),
            "workers": run["workers"], "prefetch_batches": run["workers"] * PREFETCH_FACTOR}


class _Repeat:
    """同一批合成張量重複 ``steps`` 次，介面同 DataLoader（``_Steps`` 逐批取 ``(sx, px, labels, 剔除組數)``）。"""

    def __init__(self, batch: tuple, steps: int):
        self.batch, self.steps = batch, steps

    def __len__(self) -> int:
        return self.steps

    def __iter__(self):
        for _ in range(self.steps):
            yield self.batch


def _bench_gpu_only(run, device, blocks, channels, groups, pipeline) -> dict[str, Any]:
    """GPU 上預先放好與真實批次同形狀、同型別（uint8 盤面、int64 標籤）的合成輸入，不經 DataLoader：
    量到的是這個規模的計算上限，與 end_to_end 的差距就是取樣跟不上的部分。"""
    model = SENet(channels, blocks, n_out=1 if pipeline["objective"] == "rank" else len(LEVELS)).to(device)
    gen = torch.Generator().manual_seed(run["seed"])
    n = groups * len(LEVELS)
    sx = torch.randint(0, 2, (groups, len(LEVELS), run["positions"], IN_CHANNELS, BOARD_SIZE, BOARD_SIZE),
                       generator=gen, dtype=torch.uint8).to(device)
    px = torch.randint(0, 2, (n * run["policy_positions"], IN_CHANNELS, BOARD_SIZE, BOARD_SIZE),
                       generator=gen, dtype=torch.uint8).to(device)
    labels = torch.randint(0, CELLS, (n * run["policy_positions"],), generator=gen, dtype=torch.int64).to(device)
    loader = _Repeat((sx, px, labels, 0), run["bench"]["warmup"] + run["bench"]["steps"])
    return {**_timed_fit(run, device, model, loader, pipeline["objective"]), "input": "synthetic_on_device"}


def loader_throughput(run, ds, pools, identity, *, groups: int, workers: int, games_per_level: int,
                      device: torch.device) -> dict[str, Any]:
    """只跑 DataLoader（取樣、解析、重播、組批、pin memory），不碰模型：這個 worker 數下 CPU 每秒能供應多少盤面。"""
    gen = torch.Generator().manual_seed(run["seed"])
    warmup, steps = run["bench"]["warmup"], run["bench"]["steps"]
    loader = make_loader(ds, GroupSampler(pools, groups=groups, steps=warmup + steps, generator=gen,
                                          by_player=run["sampling"] == "player", identity=identity,
                                          games_per_level=games_per_level),
                         workers=workers, device=device)
    # 計時從取第一個量測批次之前開始、取到最後一批就停；worker 的收尾在計時之外
    it = iter(loader)
    states, dropped, t_start = 0, 0, time.perf_counter()
    for i in range(warmup + steps):
        sx, px, _labels, d = next(it)
        dropped += d
        if i >= warmup and sx is not None:
            states += sx.shape[0] * sx.shape[1] * sx.shape[2] + px.shape[0]
        if i == warmup - 1:
            t_start = time.perf_counter()
    seconds = time.perf_counter() - t_start
    del it
    return {"groups": groups, "workers": workers, "games_per_level": games_per_level,
            "measured_steps": steps, "measured_seconds": round(seconds, 2),
            "states_per_second": round(states / seconds, 1) if seconds else None,
            "steps_per_second": round(steps / seconds, 3) if seconds else None, "dropped_groups": dropped}


def smoke(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.perf_counter()
    run = load_config(Path(args.config))
    sm = run["smoke"]
    run_dir = Path(args.run_dir)
    if run_dir.exists() and any(run_dir.iterdir()):
        raise R2SEError(f"{run_dir} 已有內容；新 Run 請換目錄")
    device = B.resolve_device(args.device)
    split_manifest, ds, pools, identity, diag_games = load_pools(run)
    seed_info = seed_everything(run["seed"], deterministic=True)
    run_dir.mkdir(parents=True, exist_ok=True)              # 已存在的空目錄可用（上面已擋下非空目錄）
    # max_steps 放在最外層：tools/run.py clean 依此認出冒煙 Run（L2 且有 max_* 子集設定）
    config = {**{k: v for k, v in run.items() if k not in ("bench", "train")}, "max_steps": sm["max_steps"],
              "r2_04_version": R2_04_VERSION, "split_hash": split_manifest.get("split_hash")}
    B._write_json(run_dir / "resolved_config.json", config)
    B._write_json(run_dir / "environment.json", {**environment(), "device": str(device), "seed": seed_info})
    B._write_json(run_dir / "run_manifest.json", {
        "run_id": run_dir.name, "task": "R2", "experiment_id": "R2-04", "step": "step-01", "r2_04_version": R2_04_VERSION,
        "purpose": "E04 第一步：SE 式管線的短時間訓練（冒煙）與單調性診斷；不是正式分數",
        "evidence_level": "L2" if run["data_kind"] == "real" else "L1",
        "registry": "not_written（冒煙，無正式評估）", "config_file": args.config, "config_sha256": file_sha256(Path(args.config)),
        "git_commit": B._git("rev-parse", "HEAD"), "git_dirty": bool(B._git("status", "--porcelain")),
        "data_hash": split_manifest.get("data_hash"), "split_hash": split_manifest.get("split_hash"), "seed": run["seed"],
        "created_at": utc_now(), "stop_rule": f"固定 {sm['max_steps']} 步（1 個 Epoch）"})
    model = SENet(sm["channels"], sm["blocks"]).to(device)
    opt = _optimizer(model, run)
    gen = torch.Generator().manual_seed(run["seed"])
    record: dict[str, float] = {}
    steps = _Steps(make_loader(ds, GroupSampler(pools, groups=sm["groups"], steps=sm["max_steps"], generator=gen,
                                                by_player=run["sampling"] == "player", identity=identity),
                               workers=run["workers"], device=device), run_dir / "progress.jsonl",
                   log_every=sm["log_every"], record=record, device=device)
    ckpt = CheckpointManager(run_dir / "models" / run_dir.name, model_id=run_dir.name, metric_name="se_smoke_none",
                             metric_version="none")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t_train = time.perf_counter()
    fit = Trainer(model=model, optimizer=opt, loss_fn=make_loss_fn(device, run["precision"], record), run_dir=run_dir,
                  checkpoint=ckpt, generators=[gen]).fit(steps, epochs=1, resume=False)
    train_seconds = time.perf_counter() - t_train
    t_diag = time.perf_counter()
    sample = diagnostic_sample(diag_games, sm["diagnostic_players_per_level"], sm["diagnostic_games_per_player"],
                               run["seed"])
    mono = monotonicity(model, sample, device=device, precision=run["precision"])
    k = max(1, min(50, len(steps.history) // 2))
    first, last = steps.history[:k], steps.history[-k:]

    def avg(rows: list[dict[str, float]], key: str) -> float | None:
        vals = [r[key] for r in rows if key in r]
        return float(np.mean(vals)) if vals else None

    diag = {**mono, "sampling": run["sampling"],
            "loss_first_vs_last": {"window_steps": k, "rank": [avg(first, "rank"), avg(last, "rank")],
                                   "policy": [avg(first, "policy"), avg(last, "policy")]},
            "reference": {"rank_loss_if_scores_equal": float(np.mean([np.log(i + 1) for i in range(1, len(LEVELS))])),
                          "policy_loss_uniform": float(np.log(CELLS + 1))},
            "note": "診斷用：Pilot 每級固定人數玩家、每人固定局數（玩家等權）；不是正式分數、不做選擇"}
    B._write_json(run_dir / "diagnostics.json", diag)
    B._write_json(run_dir / "resource_usage.json", {
        "device": str(device), "wall_seconds_total": round(time.perf_counter() - t0, 2),
        "train_seconds": round(train_seconds, 2), "diagnostic_seconds": round(time.perf_counter() - t_diag, 2),
        "states_per_second": round(steps.states / steps.seconds, 1) if steps.seconds else None,
        "steps": steps.steps, "dropped_groups": steps.dropped_groups,
        "peak_gpu_memory_reserved_bytes": torch.cuda.max_memory_reserved(device) if device.type == "cuda" else None,
        "workers": run["workers"], "paid_gpu_cost": 0})
    result = {"run_id": run_dir.name, "fit": {"last_epoch": fit.last_epoch, "global_step": fit.global_step},
              "diagnostics": diag, "evidence_level": "L2" if run["data_kind"] == "real" else "L1", "registry": "not_written"}
    B._write_json(run_dir / "comparison.json", result)
    return result


SNAPSHOTS = "snapshots"


def _snapshot_log(run_dir: Path) -> list[dict[str, Any]]:
    """``snapshots.jsonl`` 的完整行；沒有換行結尾的殘行只可能是中斷的追加，先截掉（之後的追加才不會黏在殘行後面）。"""
    p = run_dir / "snapshots.jsonl"
    if not p.is_file():
        return []
    data = p.read_bytes()
    keep = data.rfind(b"\n") + 1
    if keep < len(data):
        with p.open("r+b") as fh:
            fh.truncate(keep)
    return [json.loads(line) for line in data[:keep].decode("utf-8").splitlines() if line]


def _snapshotter(run_dir: Path, mdir: Path):
    """段末 callback：把剛存好的 Last 複製成 ``snapshots/segNNN.ckpt``（核對 SHA-256），並記一行 ``snapshots.jsonl``。
    可重複呼叫：快照已存在且 SHA-256 相同就不再複製、紀錄已有就不再追加。``train --resume`` 開始前會對 Last 補做一次，
    因為存完 Last、寫完事件之後才在這裡中斷時，Trainer 接續不會再呼叫 callback。"""
    def snap(rec: dict[str, Any]) -> None:
        sha = rec.get("last_sha256")
        if not sha:
            return
        seg = int(rec["epoch"])
        dst = run_dir / SNAPSHOTS / f"seg{seg:03d}.ckpt"
        if not (dst.is_file() and file_sha256(dst) == sha):
            dst.parent.mkdir(exist_ok=True)
            tmp = dst.with_name(dst.name + ".tmp")
            shutil.copyfile(mdir / "last.ckpt", tmp)
            if file_sha256(tmp) != sha:
                tmp.unlink()
                raise R2SEError(f"快照 {dst.name} 與 Last 的 SHA-256 不同：Last 在複製時被改動")
            tmp.replace(dst)
        if any(r.get("segment") == seg and r.get("sha256") == sha for r in _snapshot_log(run_dir)):
            return
        with (run_dir / "snapshots.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps({"segment": seg, "global_step": rec.get("global_step"), "sha256": sha,
                                 "path": f"{SNAPSHOTS}/{dst.name}", "at": utc_now()}, ensure_ascii=False) + "\n")
    return snap


def cli_overrides(args: argparse.Namespace) -> dict[str, int]:
    """step-12：命令列覆寫 run.seed／run.workers（H200 多種子不必每個種子一份設定）。只回傳有給的鍵。"""
    out = {k: v for k, v in (("seed", getattr(args, "seed", None)), ("workers", getattr(args, "workers", None)))
           if v is not None}
    if any(v < 0 for v in out.values()):
        raise R2SEError("--seed／--workers 不可為負")
    return out


def init_source(run_path: str, sha256: str, tr: dict[str, Any], split_manifest: dict[str, Any]) -> dict[str, str]:
    """step-33：``--init-run`` 的 ``last.ckpt`` 當起點。SHA-256、切分與架構（區塊、通道、head、輸入）都要相同。"""
    src = Path(run_path)
    path = src / "models" / src.name / "last.ckpt"
    try:
        cfg = json.loads((src / "resolved_config.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise R2SEError(f"--init-run 讀不到 {src / 'resolved_config.json'}：{exc}") from exc
    if not path.is_file() or file_sha256(path) != sha256:
        raise R2SEError(f"--init-run 的模型不存在或 SHA-256 不符：{path}")
    if cfg.get("split_hash") != split_manifest.get("split_hash"):
        raise R2SEError("--init-run 的切分與本次不同（split_hash 不符）")
    src_tr = cfg.get("train") or {}
    if (src_tr.get("blocks"), src_tr.get("channels"), src_tr.get("objective", "rank"), normalize_features(src_tr.get("input_features"))) != \
            (tr["blocks"], tr["channels"], tr.get("objective", "rank"), normalize_features(tr.get("input_features"))):
        raise R2SEError("--init-run 的架構與本次不同（blocks／channels／objective／input_features）")
    return {"run": str(src), "sha256": sha256, "path": str(path)}


def train(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.perf_counter()
    cfg_path = Path(args.config)
    run = load_config(cfg_path)
    overrides = cli_overrides(args)
    run.update(overrides)
    tr = run["train"]
    run_dir = Path(args.run_dir)
    mdir = run_dir / "models" / run_dir.name
    if args.resume:
        try:
            old = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise R2SEError(f"--resume 需要既有的 train Run：讀不到 {run_dir / 'run_manifest.json'}（{exc}）") from exc
        if old.get("subcommand") != "train" or old.get("config_sha256") != file_sha256(cfg_path):
            raise R2SEError("--resume 只能接續同一份設定檔的 train Run（subcommand 或 config_sha256 不符）")
        if old.get("seed") != run["seed"]:   # 種子決定取樣與初始化；worker 數只影響速度，接續時可不同
            raise R2SEError(f"--resume 的種子 {run['seed']} 與原 Run 的 {old.get('seed')} 不同")
    elif run_dir.exists() and any(run_dir.iterdir()):
        raise R2SEError(f"{run_dir} 已有內容；新 Run 請換目錄，接續中斷的 Run 請加 --resume")
    device = B.resolve_device(args.device)
    distinct = tr.get("k_sampling") == "distinct_same_color"
    pool_stats: dict[str, Any] = {}
    min_dropped: dict[str, int] = {}
    excluded: dict[str, Any] = {}
    split_manifest, ds, pools, identity, diag_games = load_pools(
        run, by_color_min_games=tr["games_per_level"] if distinct else None, stats=pool_stats, levels=tr.get("levels"),
        min_moves=tr.get("min_moves"), dropped=min_dropped, exclude=excluded_players(tr.get("exclude_players")), excluded=excluded,
        player_fraction=tr.get("player_fraction"), merge_partitions=tr.get("merge_partitions"))
    if args.resume and old.get("split_hash") != split_manifest.get("split_hash"):
        raise R2SEError("--resume 的切分與原 Run 不同（split_hash 不符）")
    if args.resume:                                         # 第一段存檔前中斷時，接續也要從同一個起點開始
        init_from = json.loads((run_dir / "resolved_config.json").read_text(encoding="utf-8")).get("init_from")
    else:
        init_from = init_source(args.init_run, args.init_sha256, tr, split_manifest) if args.init_run else None
    seed_info = seed_everything(run["seed"], deterministic=True)
    run_dir.mkdir(parents=True, exist_ok=True)
    total = tr["segments"] * tr["steps_per_segment"]
    if not args.resume:
        config = {**{k: v for k, v in run.items() if k not in ("bench", "smoke")}, "subcommand": "train",
                  "total_steps": total, "r2_04_version": R2_04_VERSION, "split_hash": split_manifest.get("split_hash")}
        if overrides:
            config["cli_overrides"] = overrides
        if distinct:
            config["k_sampling_pools"] = pool_stats
        if tr.get("min_moves"):
            config["min_moves_dropped"] = min_dropped
        if tr.get("exclude_players"):
            config["excluded_players"] = excluded
        if init_from:
            config["init_from"] = init_from
        B._write_json(run_dir / "resolved_config.json", config)
        B._write_json(run_dir / "environment.json", {**environment(), "device": str(device), "seed": seed_info})
        B._write_json(run_dir / "run_manifest.json", {
            "run_id": run_dir.name, "task": "R2", "experiment_id": "R2-04", "step": "step-03", "subcommand": "train",
            "r2_04_version": R2_04_VERSION,
            "purpose": "E04 第三步：SE 式模型的正式訓練（固定步數）；判級與正式分數由 r2_04_decode 另算",
            "evidence_level": "L2" if run["data_kind"] == "real" else "L1",
            "registry": "not_written（訓練 Run；正式分數在判級 Run）", "config_file": args.config,
            "config_sha256": file_sha256(cfg_path), "git_commit": B._git("rev-parse", "HEAD"),
            "git_dirty": bool(B._git("status", "--porcelain")), "data_hash": split_manifest.get("data_hash"),
            "split_hash": split_manifest.get("split_hash"), "seed": run["seed"], "created_at": utc_now(),
            **({"cli_overrides": overrides} if overrides else {}), **({"init_from": init_from} if init_from else {}),
            "stop_rule": f"固定 {tr['segments']} 段 × {tr['steps_per_segment']} 步＝{total} 步；用最後一段，"
                         "各段的 Pilot 診斷只記錄、不用來選 Checkpoint"})
    ds.augment = bool(tr.get("augment", False))
    ds.features = features = normalize_features(tr.get("input_features"))
    ds.window = tr.get("move_window")
    objective = tr.get("objective", "rank")
    model = SENet(tr["channels"], tr["blocks"], n_out=1 if objective == "rank" else len(LEVELS),
                  in_channels=input_channels(features)).to(device)
    opt = _optimizer(model, run)
    # SE 論文：訓練後段學習率減半（0.01→0.005）。Trainer 每段結束呼叫一次 step()，狀態隨 Last 保存，Resume 等價
    sched = (torch.optim.lr_scheduler.MultiStepLR(opt, milestones=[tr["lr_halve_after_segment"]], gamma=0.5)
             if tr.get("lr_halve_after_segment") else None)
    gen = torch.Generator().manual_seed(run["seed"])
    ckpt = CheckpointManager(mdir, model_id=run_dir.name, metric_name="se_train_none", metric_version="none")
    last = ((ckpt.manifest() or {}).get("files") or {}).get("last") or {}
    done = int(last.get("epoch", 0))
    if init_from and not done:                              # 只載權重；已有 Last 時由 Trainer 接續，用不到來源
        if args.resume:                                     # 第一段存檔前中斷：重新開始前再核對來源
            init_source(init_from["run"], init_from["sha256"], tr, split_manifest)
        model.load_state_dict(torch.load(init_from["path"], map_location="cpu", weights_only=True)["model"])
    snap = _snapshotter(run_dir, mdir)
    if args.resume and done:
        snap({"epoch": done, "global_step": last.get("step"), "last_sha256": last.get("sha256")})   # 補上中斷時漏掉的快照
    record: dict[str, float] = {}
    steps = _Steps(make_loader(ds, GroupSampler(pools, groups=tr["groups"], steps=tr["steps_per_segment"], generator=gen,
                                                by_player=run["sampling"] == "player", identity=identity,
                                                games_per_level=tr.get("games_per_level", 1), distinct=distinct),
                               workers=run["workers"], device=device), run_dir / "progress.jsonl",
                   log_every=tr["log_every"], record=record, device=device, segment=done)
    sample = diagnostic_sample(diag_games, tr["diagnostic_players_per_level"], tr["diagnostic_games_per_player"],
                               run["seed"])

    def evaluate(m: nn.Module, epoch: int) -> EvalResult:
        # 停止規則是固定的更新步數：整批取樣失敗被略過的步會讓這段少於設定，在存 Last 之前停下
        if steps.last_yielded != tr["steps_per_segment"]:
            raise R2SEError(f"第 {epoch} 段只有 {steps.last_yielded}／{tr['steps_per_segment']} 步完成更新"
                            f"（整批取樣失敗被略過；累計剔除 {steps.dropped_groups} 組）：不存這一段")
        d = monotonicity(m, sample, device=device, precision=run["precision"], features=features)
        m.train()
        return EvalResult(kind="diagnostic", score=None, metrics=d)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    t_train = time.perf_counter()
    fit = Trainer(model=model, optimizer=opt, loss_fn=make_loss_fn(device, run["precision"], record, objective),
                  run_dir=run_dir, scheduler=sched, checkpoint=ckpt, evaluate=evaluate, on_epoch_end=snap,
                  generators=[gen]).fit(steps, epochs=tr["segments"], resume=bool(args.resume))
    train_seconds = time.perf_counter() - t_train
    segs = [{"segment": r["epoch"], "global_step": r.get("global_step"), "train_loss": r.get("train_loss"), "lr": r.get("lr"),
             **{k: (r.get("eval") or {}).get("metrics", {}).get(k) for k in
                ("spearman_player_mean_score_vs_level", "spearman_game_mean_score_vs_level", "median_increasing_pairs")}}
            for r in read_metrics(run_dir / "metrics_epoch.jsonl")]
    usage_path = run_dir / "resource_usage.json"
    usage = json.loads(usage_path.read_text(encoding="utf-8")) if usage_path.is_file() else {"attempts": []}
    usage["attempts"].append({
        "fit_attempt_id": fit.attempt_id, "start_segment": fit.start_epoch, "last_segment": fit.last_epoch,
        "device": str(device), "wall_seconds_total": round(time.perf_counter() - t0, 2),
        "train_seconds": round(train_seconds, 2),
        "states_per_second": round(steps.states / steps.seconds, 1) if steps.seconds else None,
        "steps": steps.steps, "dropped_groups": steps.dropped_groups,
        "peak_gpu_memory_reserved_bytes": torch.cuda.max_memory_reserved(device) if device.type == "cuda" else None,
        "workers": run["workers"], "paid_gpu_cost": 0})
    B._write_json(usage_path, usage)
    result = {"run_id": run_dir.name, "fit": {"last_segment": fit.last_epoch, "global_step": fit.global_step,
                                              "segments_planned": tr["segments"], "total_steps_planned": total,
                                              "resumed_from_sha256": fit.resumed_from_sha256},
              "segments": segs, "selection": "固定用最後一段（last.ckpt）；各段診斷不用來選擇",
              "evidence_level": "L2" if run["data_kind"] == "real" else "L1", "registry": "not_written"}
    B._write_json(run_dir / "comparison.json", result)
    return result


# --- step-27：晚期快照權重平均 ---------------------------------------------

def average(args: argparse.Namespace) -> dict[str, Any]:
    """來源 train Run 的指定段快照：核對 SHA-256 與設定 → 權重等權平均 → BatchNorm 重估 → 存成新的模型 Run。"""
    t0 = time.perf_counter()
    cfg_path = Path(args.config)
    run = load_config(cfg_path)
    tr = run["train"]
    src = Path(args.source_run)
    try:
        src_man = json.loads((src / "run_manifest.json").read_text(encoding="utf-8"))
        src_cfg = json.loads((src / "resolved_config.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise R2SEError(f"讀不到來源 train Run 的紀錄 {src}：{exc}") from exc
    if src_man.get("subcommand") != "train" or src_man.get("config_sha256") != file_sha256(cfg_path):
        raise R2SEError("來源必須是用同一份設定檔訓練的 train Run（subcommand 或 config_sha256 不符）")
    segs = sorted(set(args.segments))
    if not segs or len(segs) != len(args.segments) or args.bn_steps < 0:
        raise R2SEError("--segments 必須是不重複的段號清單、--bn-steps 不可為負")
    p = src / "snapshots.jsonl"
    lines = p.read_text(encoding="utf-8").splitlines(keepends=True) if p.is_file() else []
    log = {r["segment"]: r for r in map(json.loads, (x for x in lines if x.endswith("\n")))}   # 唯讀：殘行略過、不截
    states = []
    for s in segs:
        r = log.get(s)
        path = src / SNAPSHOTS / f"seg{s:03d}.ckpt"
        if r is None or r.get("path") != f"{SNAPSHOTS}/{path.name}" or not path.is_file() or file_sha256(path) != r["sha256"]:
            raise R2SEError(f"第 {s} 段的快照不存在或 SHA-256 與 snapshots.jsonl 不符")
        states.append(torch.load(path, map_location="cpu", weights_only=True))
    run_dir = Path(args.run_dir)
    if run_dir.exists() and any(run_dir.iterdir()):
        raise R2SEError(f"{run_dir} 已有內容；結果不覆寫，請換目錄")
    avg_state = {}
    for k, v in states[0]["model"].items():
        if torch.is_floating_point(v):
            avg_state[k] = torch.stack([s["model"][k].float() for s in states]).mean(0).to(v.dtype)
        else:
            avg_state[k] = states[-1]["model"][k].clone()          # num_batches_tracked 等整數緩衝區取最後一段
    device = B.resolve_device(args.device)
    features = normalize_features(tr.get("input_features"))
    objective = tr.get("objective", "rank")
    model = SENet(tr["channels"], tr["blocks"], n_out=1 if objective == "rank" else len(LEVELS),
                  in_channels=input_channels(features)).to(device)
    model.load_state_dict(avg_state)
    bns = [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]
    seed_info = seed_everything(args.seed, deterministic=True)
    steps_done = 0
    if args.bn_steps:
        distinct = tr.get("k_sampling") == "distinct_same_color"
        split_manifest, ds, pools, identity, _ = load_pools(run, by_color_min_games=tr["games_per_level"] if distinct else None,
                                                            levels=tr.get("levels"), min_moves=tr.get("min_moves"),
                                                            exclude=excluded_players(tr.get("exclude_players")),
                                                            player_fraction=tr.get("player_fraction"),
                                                            merge_partitions=tr.get("merge_partitions"))
        if split_manifest.get("split_hash") != src_cfg.get("split_hash"):     # 同 --resume：只用來源 Run 的訓練切分
            raise R2SEError("BatchNorm 重估的切分與來源 Run 不同（split_hash 不符）")
        ds.augment, ds.features, ds.window = bool(tr.get("augment", False)), features, tr.get("move_window")
        sampler = GroupSampler(pools, groups=tr["groups"], steps=args.bn_steps, generator=torch.Generator().manual_seed(args.seed),
                               by_player=run["sampling"] == "player", identity=identity,
                               games_per_level=tr.get("games_per_level", 1), distinct=distinct)
        momenta = [m.momentum for m in bns]
        for m in bns:
            m.reset_running_stats()
            m.momentum = None                                   # 累積平均：每批等權
        model.train()
        with torch.no_grad():
            for sx, px, _, _ in make_loader(ds, sampler, device=device,
                                            workers=run["workers"] if args.workers is None else args.workers):
                if sx is None:
                    continue
                with B.autocast(device, run["precision"]):
                    model(sx.to(device, non_blocking=True).flatten(0, 2).float(), px.to(device, non_blocking=True).float())
                steps_done += 1
        if steps_done != args.bn_steps:     # 同 train：整批取樣失敗被略過就停下，不存統計量不足（甚至歸零）的模型
            raise R2SEError(f"BatchNorm 重估只有 {steps_done}／{args.bn_steps} 步成功（整批取樣失敗被略過）：不存模型")
        for m, mo in zip(bns, momenta):
            m.momentum = mo
    model.eval()
    run_dir.mkdir(parents=True, exist_ok=True)
    mdir = run_dir / "models" / run_dir.name
    ckpt = CheckpointManager(mdir, model_id=run_dir.name, metric_name="se_train_none", metric_version="none")
    last = states[-1]
    averaged = {"source_run": str(src), "segments": segs, "snapshot_sha256": [log[s]["sha256"] for s in segs],
                "bn_steps": args.bn_steps, "bn_steps_done": steps_done, "seed": args.seed}
    rec = ckpt.save_last(model=model, epoch=int(last.get("epoch") or 0), step=int(last.get("step") or 0), extra={"averaged": averaged})
    B._write_json(run_dir / "resolved_config.json", {**src_cfg, "averaged_from": averaged})
    B._write_json(run_dir / "run_manifest.json", {
        "run_id": run_dir.name, "task": "R2", "experiment_id": "R2-04", "step": "step-27", "subcommand": "average",
        "r2_04_version": R2_04_VERSION, "purpose": "晚期快照權重平均＋BatchNorm 重估；判級與正式分數由 r2_04_decode 另算",
        "evidence_level": "L2" if run["data_kind"] == "real" else "L1", "registry": "not_written", "averaged_from": averaged,
        "last_sha256": rec.get("sha256"), "config_file": args.config, "config_sha256": file_sha256(cfg_path),
        "git_commit": B._git("rev-parse", "HEAD"), "git_dirty": bool(B._git("status", "--porcelain")),
        "split_hash": src_cfg.get("split_hash"), "seed": seed_info, "created_at": utc_now()})
    B._write_json(run_dir / "environment.json", {**environment(), "device": str(device)})
    B._write_json(run_dir / "resource_usage.json", {"device": str(device), "wall_seconds_total": round(time.perf_counter() - t0, 2),
                                                    "paid_gpu_cost": 0})
    out = {"run_id": run_dir.name, "averaged_from": averaged, "last_sha256": rec.get("sha256"), "registry": "not_written"}
    B._write_json(run_dir / "comparison.json", out)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="R2-04：SE 式逐盤面棋力分數（實測、冒煙、正式訓練）")
    ap.add_argument("cmd", choices=("bench", "smoke", "train", "average"))
    ap.add_argument("--config", required=True)
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--resume", action="store_true", help="train：接續中斷的同一個 Run")
    ap.add_argument("--seed", type=int, help="train：覆寫 run.seed（寫進 resolved_config／run_manifest 的 cli_overrides）")
    ap.add_argument("--workers", type=int, help="train：覆寫 run.workers（只影響速度）")
    ap.add_argument("--init-run", help="train：只載這個 Run 的 last.ckpt 權重當起點（step-33）")
    ap.add_argument("--init-sha256", help="train：--init-run 的 last.ckpt 應有的 SHA-256")
    ap.add_argument("--source-run", help="average：來源 train Run")
    ap.add_argument("--segments", type=int, nargs="+", help="average：要平均的段號")
    ap.add_argument("--bn-steps", type=int, default=200, help="average：重估 BatchNorm 的取樣步數（0＝不重估）")
    args = ap.parse_args(argv)
    if args.resume and args.cmd != "train":
        ap.error("--resume 只用於 train")
    if bool(args.init_run) != bool(args.init_sha256) or (args.init_run and (args.cmd != "train" or args.resume)):
        ap.error("--init-run 與 --init-sha256 要一起給，只用於新的 train Run（--resume 沿用原 Run 的紀錄）")
    if args.cmd == "average":
        if not args.source_run or not args.segments:
            ap.error("average 需要 --source-run 與 --segments")
        args.seed = 0 if args.seed is None else args.seed
    elif args.cmd != "train" and (args.seed is not None or args.workers is not None):
        ap.error("--seed／--workers 只用於 train")
    try:
        result = {"bench": bench, "smoke": smoke, "train": train, "average": average}[args.cmd](args)
    except (R2SEError, B.R2BaselineError, BaselineError, AuditInputError) as exc:
        print(json.dumps({"error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
