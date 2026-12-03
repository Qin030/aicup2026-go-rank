"""盤面重建與合法性（PROJECT_PLAN.md §3.2）。R1、R2、Joint 共用唯一一份。

陣列方向：``board[y][x]``，SGF 原生（y 由上至下），黑 = 1、白 = -1、空 = 0。

合法性與官方教學碼的關係（重要）：官方直接呼叫 ``sgfmill.boards.Board.play``——
不檢查劫、自殺時把自己那塊棋提掉、落在已有子的點則拋例外（整局中斷）。
為了讓我方特徵與官方 Baseline **可逐格比對**，``replay()`` 的盤面演進刻意與 sgfmill 一致，
但把不合法情形記成 ``anomalies``，而不是靜默吞掉或讓整局崩潰：

* ``occupied``：落在已有子的點 → 該手**不改變盤面**（sgfmill 會拋例外，此處改為隔離）。
* ``suicide``：自殺 → 依 sgfmill 行為提掉己方那塊棋。
* ``ko``：違反單劫 → 依 sgfmill 行為照樣落子。
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .sgf_parser import BOARD_SIZE, Color, Game, Point

BLACK, WHITE, EMPTY = 1, -1, 0
_STONE = {"b": BLACK, "w": WHITE}
# 內部用 bytearray（每格一個 byte）：白 = 255，以 int8 讀出就是 -1。逐格 numpy 純量索引在 Python 迴圈裡很慢，
# 改寫後重建約快數倍，盤面演進與改寫前逐手一致（tests/smoke/board_reference.py）。
_CELL = {"b": 1, "w": 255}
_OTHER = {"b": "w", "w": "b"}
_NEIGHBORS: dict[int, tuple[tuple[int, ...], ...]] = {}


def _neighbor_table(size: int) -> tuple[tuple[int, ...], ...]:
    if size not in _NEIGHBORS:
        def nb(i: int) -> tuple[int, ...]:
            x, y = i % size, i // size
            return tuple(y * size + x + d for d, ok in ((-1, x > 0), (1, x < size - 1)) if ok) + \
                tuple((y + d) * size + x for d, ok in ((-1, y > 0), (1, y < size - 1)) if ok)
        _NEIGHBORS[size] = tuple(nb(i) for i in range(size * size))
    return _NEIGHBORS[size]


@dataclass
class PlayOutcome:
    captured: int = 0
    illegal: str | None = None  # None / "occupied" / "suicide" / "ko"


class Board:
    def __init__(self, size: int = BOARD_SIZE):
        self.size = size
        self._cells = bytearray(size * size)  # 索引 y * size + x
        self._nb = _neighbor_table(size)
        self._ko: tuple[Point, Color] | None = None  # (禁著點, 被禁止的一方)

    @property
    def grid(self) -> np.ndarray:
        """目前盤面 ``board[y][x]``（int8 副本；改它不會改到棋盤）。"""
        return self.copy_grid()

    def copy_grid(self) -> np.ndarray:
        return np.frombuffer(self._cells, dtype=np.int8).reshape(self.size, self.size).copy()

    def _dead_group(self, start: int) -> list[int] | None:
        """``start`` 所在棋塊沒有氣就回傳整塊；有氣回傳 None（找到第一口氣即停）。"""
        cells, nb = self._cells, self._nb
        color = cells[start]
        stack, seen = [start], {start}
        while stack:
            for q in nb[stack.pop()]:
                v = cells[q]
                if not v:
                    return None
                if v == color and q not in seen:
                    seen.add(q)
                    stack.append(q)
        return list(seen)

    def setup(self, black: tuple[Point, ...], white: tuple[Point, ...]) -> None:
        for x, y in black:
            self._cells[y * self.size + x] = _CELL["b"]
        for x, y in white:
            self._cells[y * self.size + x] = _CELL["w"]
        self._ko = None

    def play(self, color: Color, point: Point | None) -> PlayOutcome:
        if point is None:  # Pass：盤面不變，劫的限制解除
            self._ko = None
            return PlayOutcome()
        x, y = point
        cells, nb, i = self._cells, self._nb, y * self.size + x
        if cells[i]:
            return PlayOutcome(illegal="occupied")

        illegal = "ko" if self._ko == ((x, y), color) else None
        me, opp = _CELL[color], _CELL[_OTHER[color]]
        cells[i] = me

        captured: list[int] = []
        for q in nb[i]:
            if cells[q] == opp:  # 同一塊已被提掉時此處已是空點，不會重算
                dead = self._dead_group(q)
                if dead is not None:
                    captured.extend(dead)
                    for g in dead:
                        cells[g] = 0

        dead = self._dead_group(i)
        if dead is not None:  # 自殺：與 sgfmill 一致，提掉己方整塊
            for g in dead:
                cells[g] = 0
            self._ko = None
            return PlayOutcome(captured=0, illegal=illegal or "suicide")

        # 單提一子、且落下的子成為只有一氣的單子 → 對方下一手不得立刻提回。
        self._ko = None
        if len(captured) == 1 and all(cells[q] != me for q in nb[i]):
            if sum(1 for q in nb[i] if not cells[q]) == 1:
                c = captured[0]
                self._ko = ((c % self.size, c // self.size), _OTHER[color])
        return PlayOutcome(captured=len(captured), illegal=illegal)


@dataclass
class ReplayResult:
    states: list[np.ndarray]  # states[0] = 開局（含讓子）；states[i] = 第 i 手之後
    anomalies: list[tuple[int, str]] = field(default_factory=list)  # (第幾手, 原因)
    captures: list[int] = field(default_factory=list)  # 每手提子數


def replay(game: Game, apply_setup: bool = True) -> ReplayResult:
    """逐手重建盤面。``states[i]`` 是第 i 手**之後**；第 i 手**之前**的盤面是 ``states[i-1]``。

    ``apply_setup=False`` 重現官方教學碼行為（它不擺讓子），只在與官方逐格比對時使用。
    各 ``states[i]`` 是同一塊連續記憶體的不同切片，彼此獨立（改一個不影響其他）。
    """
    board = Board(game.size)
    if apply_setup:
        board.setup(game.setup_black, game.setup_white)
    snaps = [bytes(board._cells)]
    anomalies: list[tuple[int, str]] = []
    captures: list[int] = []
    for i, mv in enumerate(game.moves, start=1):
        res = board.play(mv.color, mv.point)
        if res.illegal:
            anomalies.append((i, res.illegal))
        captures.append(res.captured)
        snaps.append(bytes(board._cells))
    arr = np.frombuffer(bytearray(b"".join(snaps)), dtype=np.int8).reshape(len(snaps), game.size, game.size)
    return ReplayResult(states=list(arr), anomalies=anomalies, captures=captures)


def to_official_r2_plane(grid: np.ndarray) -> np.ndarray:
    """官方 R2（``SGFParseRankPrediction._prepare_board``）的方向：``[col, row_from_bottom]``。

    官方以 ``board_np[y, x] = board.get(x, y)`` 填值，等同對 sgfmill 方向做一次轉置。
    只在需要與官方 Baseline 逐格一致時使用；**不可據此「修正」官方方向**。
    """
    return np.ascontiguousarray(np.flipud(grid).T)


def to_official_r1_plane(grid: np.ndarray) -> np.ndarray:
    """官方 R1（``SGFParsePlayerIdentification.extract_features``）的方向：``[row_from_bottom, col]``。

    與 R2 **不同**：R1 直接用 sgfmill 的 (row, col)，沒有轉置。
    """
    return np.ascontiguousarray(np.flipud(grid))
