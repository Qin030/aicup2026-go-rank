"""共用基礎特徵 API 與 Feature Card（PROJECT_PLAN.md §3.4）。R1、R2、Joint 共用唯一一份。

只放「兩題都可能用到」的單局統計量，以及多局聚合。任務專屬特徵放 ``src/t1_player_id/``、
``src/t2_strength/``；**本模組不對任何特徵的有效性下結論**（那是 R1／R2 作者的研究）。

紀律：

* **未定義就是 NaN，不是 0**：目標玩家一手都沒下時，「角落比例」沒有意義；填 0 會被模型當成真實觀測。
* **不讀 Metadata**：只用讓子擺子與手順。``PB/PW/BR/WR`` 等會洩漏身份或棋力（§3.2）。
* **每個特徵有 Feature Card**：``feature_id``、版本、成本、洩漏風險。計算方式一改就必須升版本，
  ``feature_set_hash()`` 隨之改變，舊快取與舊結果不得沿用（§2.4）。

座標沿用 ``sgf_parser``：``(x, y)``，0..18，``board[y][x]``。
"""

from __future__ import annotations

import hashlib
import json
import math
import statistics
from dataclasses import asdict, dataclass
from typing import Any, Iterable, Literal

import numpy as np

from .board import BLACK, EMPTY, replay
from .sgf_parser import BOARD_SIZE, Game, Point, parse_sgf

FEATURE_API_VERSION = "features.v1"

# 第幾線以內算「邊」。0 起算：0 = 一線 … 3 = 四線。四線以內的兩個方向都成立即為「角」。
EDGE_MAX_LINE = 3
OPENING_MOVES = 20   # 「開局」取目標玩家的前 N 手（不含 Pass）

Cost = Literal["parse", "replay"]
Risk = Literal["low", "medium", "high"]


@dataclass(frozen=True)
class FeatureCard:
    feature_id: str
    version: str
    description: str
    cost: Cost              # parse：只需手順；replay：需逐手重建盤面
    leakage_risk: Risk
    leakage_note: str
    undefined_when: str     # 何時為 NaN

    def card_hash(self) -> str:
        payload = json.dumps({"api": FEATURE_API_VERSION, **asdict(self)},
                             ensure_ascii=False, sort_keys=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


_CARDS: tuple[FeatureCard, ...] = (
    FeatureCard("game_length", "1", "整局手數（含雙方 Pass）", "parse", "low",
                "局長與棋力、對局平台可能相關；屬棋譜本身資訊", "從不（0 手為 0）"),
    FeatureCard("target_moves", "1", "目標玩家的落子數（不含 Pass）", "parse", "low",
                "同上", "從不"),
    FeatureCard("target_pass_rate", "1", "目標玩家 Pass 次數 / 目標玩家輪次", "parse", "low",
                "同上", "目標玩家沒有任何輪次"),
    FeatureCard("corner_ratio", "1", f"目標落子在角（兩向皆 ≤{EDGE_MAX_LINE + 1} 線）的比例",
                "parse", "low", "棋風特徵", "目標玩家沒有落子"),
    FeatureCard("edge_ratio", "1", f"目標落子在邊（≤{EDGE_MAX_LINE + 1} 線但非角）的比例",
                "parse", "low", "棋風特徵", "目標玩家沒有落子"),
    FeatureCard("center_ratio", "1", f"目標落子在中腹（> {EDGE_MAX_LINE + 1} 線）的比例",
                "parse", "low", "棋風特徵", "目標玩家沒有落子"),
    FeatureCard("opening_mean_line", "1", f"目標玩家前 {OPENING_MOVES} 手的平均線位（1 起算）",
                "parse", "low", "棋風特徵", "目標玩家沒有落子"),
    FeatureCard("response_distance_mean", "1",
                "目標落子與對手前一手的平均曼哈頓距離（任一方 Pass 則略過）",
                "parse", "low", "棋風特徵", "沒有可配對的（對手手、目標手）"),
    FeatureCard("handicap_stones", "1", "開局擺放的黑子數（讓子）", "parse", "medium",
                "讓子數反映雙方棋力**差**，對 R2 可能與標籤強相關；使用前須確認不違反競賽規則",
                "從不"),
    FeatureCard("capture_rate", "1", "目標玩家每手平均提子數（落在已有子的非法手不計）", "replay", "low",
                "棋風／戰鬥性", "目標玩家沒有落子"),
    FeatureCard("liberties_after_move_mean", "1",
                "目標落子後，該子所屬棋塊的平均氣數（落在已有子、自殺的非法手不計）",
                "replay", "low", "棋風／形勢", "目標玩家沒有落子"),
)

CARDS: dict[str, FeatureCard] = {c.feature_id: c for c in _CARDS}
FEATURE_IDS: tuple[str, ...] = tuple(CARDS)


def feature_cards(feature_ids: Iterable[str] | None = None) -> list[dict[str, Any]]:
    return [{**asdict(CARDS[f]), "card_hash": CARDS[f].card_hash()} for f in _resolve(feature_ids)]


def feature_set_hash(feature_ids: Iterable[str] | None = None) -> str:
    """特徵集合的版本指紋：任何一張 Card 改動、或集合增減，都會改變。順序無關。"""
    h = hashlib.sha256(FEATURE_API_VERSION.encode())
    for f in sorted(_resolve(feature_ids)):
        h.update(f"{f}:{CARDS[f].card_hash()};".encode())
    return h.hexdigest()


def _resolve(feature_ids: Iterable[str] | None) -> list[str]:
    if feature_ids is None:
        return list(FEATURE_IDS)
    ids = list(feature_ids)
    unknown = [f for f in ids if f not in CARDS]
    if unknown:
        raise KeyError(f"未知的 feature_id：{unknown}；可用：{list(FEATURE_IDS)}")
    if len(set(ids)) != len(ids):
        raise ValueError(f"feature_id 重複：{ids}")
    return ids


def normalize_color(color: str) -> Literal["b", "w"]:
    c = (color or "").strip().lower()
    if c not in ("b", "w"):
        raise ValueError(f"目標棋色必須是 B 或 W：{color!r}")
    return c  # type: ignore[return-value]


def _line(p: Point, size: int = BOARD_SIZE) -> tuple[int, int]:
    x, y = p
    return min(x, size - 1 - x), min(y, size - 1 - y)


def _liberties(grid: np.ndarray, x: int, y: int) -> int:
    """``grid[y, x]`` 所屬棋塊的氣數（相異空點數）。該點為空時回 0。"""
    color = grid[y, x]
    if color == EMPTY:
        return 0
    size = grid.shape[0]
    stack, seen, libs = [(x, y)], {(x, y)}, set()
    while stack:
        cx, cy = stack.pop()
        for nx, ny in ((cx - 1, cy), (cx + 1, cy), (cx, cy - 1), (cx, cy + 1)):
            if not (0 <= nx < size and 0 <= ny < size):
                continue
            v = grid[ny, nx]
            if v == EMPTY:
                libs.add((nx, ny))
            elif v == color and (nx, ny) not in seen:
                seen.add((nx, ny))
                stack.append((nx, ny))
    return len(libs)


def _mean(xs: list[float]) -> float:
    return statistics.fmean(xs) if xs else math.nan


def game_features(game: Game, target_color: str,
                  feature_ids: Iterable[str] | None = None) -> dict[str, float]:
    """單局特徵。``target_color`` 用官方 CSV 的 ``"B"``／``"W"``（大小寫皆可）。"""
    ids = _resolve(feature_ids)
    me = normalize_color(target_color)
    moves = game.moves

    my_turns = [m for m in moves if m.color == me]
    my_points = [m.point for m in my_turns if m.point is not None]

    out: dict[str, float] = {}
    want = set(ids)

    if "game_length" in want:
        out["game_length"] = float(len(moves))
    if "target_moves" in want:
        out["target_moves"] = float(len(my_points))
    if "target_pass_rate" in want:
        out["target_pass_rate"] = (
            sum(1 for m in my_turns if m.point is None) / len(my_turns) if my_turns else math.nan)

    if want & {"corner_ratio", "edge_ratio", "center_ratio"}:
        corner = edge = center = 0
        for p in my_points:
            lx, ly = _line(p, game.size)
            if lx <= EDGE_MAX_LINE and ly <= EDGE_MAX_LINE:
                corner += 1
            elif min(lx, ly) <= EDGE_MAX_LINE:
                edge += 1
            else:
                center += 1
        n = len(my_points)
        for fid, v in (("corner_ratio", corner), ("edge_ratio", edge), ("center_ratio", center)):
            if fid in want:
                out[fid] = v / n if n else math.nan

    if "opening_mean_line" in want:
        out["opening_mean_line"] = _mean(
            [float(min(_line(p, game.size)) + 1) for p in my_points[:OPENING_MOVES]])

    if "response_distance_mean" in want:
        dists = []
        for prev, cur in zip(moves, moves[1:]):
            if (cur.color == me and prev.color != me
                    and cur.point is not None and prev.point is not None):
                dists.append(float(abs(cur.point[0] - prev.point[0]) + abs(cur.point[1] - prev.point[1])))
        out["response_distance_mean"] = _mean(dists)

    if "handicap_stones" in want:
        out["handicap_stones"] = float(len(game.setup_black))

    if want & {"capture_rate", "liberties_after_move_mean"}:
        rep = replay(game)
        # 落在已有子的點：盤面完全不變，不是一手真實的棋 → 提子與氣數都不計。
        # （若該點本來就是自己的子，下面的「該點是否為己方子」檢查會誤判為成立，所以必須先排除。）
        occupied = {i for i, why in rep.anomalies if why == "occupied"}
        stone = BLACK if me == "b" else -BLACK
        caps: list[float] = []
        libs: list[float] = []
        for i, m in enumerate(moves, start=1):
            if m.color != me or m.point is None or i in occupied:
                continue
            caps.append(float(rep.captures[i - 1]))
            x, y = m.point
            # 自殺手落子後該點已被提空：氣數無意義 → 略過，不當成 0 氣。
            if rep.states[i][y, x] == stone:
                libs.append(float(_liberties(rep.states[i], x, y)))
        if "capture_rate" in want:
            out["capture_rate"] = _mean(caps)
        if "liberties_after_move_mean" in want:
            out["liberties_after_move_mean"] = _mean(libs)

    return {f: out[f] for f in ids}


def features_from_sgf(sgf_text: str, target_color: str,
                      feature_ids: Iterable[str] | None = None) -> tuple[dict[str, float] | None, str | None]:
    """解析並計算。解析失敗回 ``(None, 錯誤種類)``，不拋例外（錯誤隔離）。棋色不合法仍拋 ValueError。"""
    normalize_color(target_color)
    res = parse_sgf(sgf_text)
    if res.game is None:
        return None, res.error_kind
    return game_features(res.game, target_color, feature_ids), None


AGG_STATS = ("mean", "std", "min", "max")


def aggregate(per_game: list[dict[str, float]],
              stats: Iterable[str] = AGG_STATS) -> dict[str, float]:
    """多局聚合（例如一題的 5～20 局）。忽略 NaN；某特徵全為 NaN 時各統計量皆為 NaN。

    另輸出 ``n_games`` 與 ``<feature>__n_valid``，讓下游看得出聚合用了幾局，而不是把缺值藏起來。
    ``std`` 用母體標準差（單局時為 0.0）。
    """
    stats = list(stats)
    bad = [s for s in stats if s not in AGG_STATS]
    if bad:
        raise ValueError(f"未知的聚合統計量：{bad}；可用：{list(AGG_STATS)}")
    keys: list[str] = []
    for g in per_game:
        for k in g:
            if k not in keys:
                keys.append(k)
    out: dict[str, float] = {"n_games": float(len(per_game))}
    for k in keys:
        vals = [float(g[k]) for g in per_game if k in g and not math.isnan(float(g[k]))]
        out[f"{k}__n_valid"] = float(len(vals))
        for s in stats:
            if not vals:
                out[f"{k}__{s}"] = math.nan
            elif s == "mean":
                out[f"{k}__{s}"] = statistics.fmean(vals)
            elif s == "std":
                out[f"{k}__{s}"] = statistics.pstdev(vals)
            elif s == "min":
                out[f"{k}__{s}"] = min(vals)
            else:
                out[f"{k}__{s}"] = max(vals)
    return out
