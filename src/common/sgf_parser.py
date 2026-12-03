"""SGF 解析（PROJECT_PLAN.md §3.2「SGF 必測」）。R1、R2、Joint 共用唯一一份。

座標約定（全專案唯一）：``Point = (x, y)``，SGF 原生方向——
``x`` 為欄、由左至右；``y`` 為列、**由上至下**；兩者皆 0..18。
所以 ``"aa" -> (0, 0)``、``"pd" -> (15, 3)``、``"ss" -> (18, 18)``。
盤面陣列一律 ``board[y][x]``。官方教學碼的兩種方向（R1、R2 不同）由
``board.to_official_r1_plane()``／``to_official_r2_plane()`` 轉換，**不在這裡混用**。

設計：

* 解析交給 ``sgfmill``（官方教學碼同一套件），本模組只做正規化與錯誤分類。
* ``parse_sgf()`` **永不拋例外**：批次處理時單局壞檔不能拖垮整批（錯誤隔離），
  失敗以 ``ParseResult.error_kind`` 回報，供 dataset_audit 統計解析失敗率。
* Metadata 預設只放行白名單（``SAFE_METADATA_KEYS``）。``PB/PW/BR/WR`` 等會洩漏身份或
  棋力（§3.2）；白名單是 fail-closed——未審過的新欄位不會自動變成特徵。
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Literal

from sgfmill import sgf

BOARD_SIZE = 19

Color = Literal["b", "w"]
Point = tuple[int, int]

# 可作為模型輸入的 Root 屬性。其餘一律視為未審查，不得預設進特徵。
# HD（讓子數）：官方訓練集 v1.1 起每盤都有（CR-20261103-01，`APR-20261103-02`）；不含身份資訊。
SAFE_METADATA_KEYS = frozenset({"SZ", "HA", "HD", "KM", "RU"})
# 已知會洩漏身份或棋力的屬性（§3.2 明列 PB/PW/BR/WR；BT/WT 為隊伍）。只用於標示與稽核。
LEAKY_METADATA_KEYS = frozenset({"PB", "PW", "BR", "WR", "BT", "WT"})

ErrorKind = Literal["syntax", "unsupported_size", "bad_move", "bad_setup"]


@dataclass(frozen=True)
class Move:
    color: Color
    point: Point | None  # None = Pass（B[] 或 FF3 的 B[tt]）

    @property
    def is_pass(self) -> bool:
        return self.point is None


@dataclass
class Game:
    size: int
    setup_black: tuple[Point, ...]
    setup_white: tuple[Point, ...]
    moves: tuple[Move, ...]
    metadata: dict[str, str]
    has_variations: bool = False
    warnings: list[str] = field(default_factory=list)

    def safe_metadata(self) -> dict[str, str]:
        """可作為特徵的 Metadata（白名單）。"""
        return {k: v for k, v in self.metadata.items() if k in SAFE_METADATA_KEYS}

    def leaky_metadata_keys(self) -> list[str]:
        return sorted(k for k in self.metadata if k in LEAKY_METADATA_KEYS)

    def move_sequence_hash(self) -> str:
        """只依讓子與手順計算的雜湊，供去重。

        刻意**不含 Metadata**：同一局換了玩家名稱或日期仍是同一局棋，必須判為重複。
        """
        h = hashlib.sha256()
        h.update(f"SZ{self.size};".encode())
        h.update(("AB" + "".join(f"{x},{y};" for x, y in sorted(self.setup_black))).encode())
        h.update(("AW" + "".join(f"{x},{y};" for x, y in sorted(self.setup_white))).encode())
        for m in self.moves:
            h.update(f"{m.color}{'-' if m.point is None else f'{m.point[0]},{m.point[1]}'};".encode())
        return h.hexdigest()


@dataclass
class ParseResult:
    game: Game | None
    error_kind: ErrorKind | None = None
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.game is not None


def sgf_to_point(coord: str, size: int = BOARD_SIZE) -> Point | None:
    """``"pd" -> (15, 3)``；空字串或 FF3 的 ``"tt"``（19 路）為 Pass 回 None。越界拋 ValueError。"""
    if coord == "" or (size <= 19 and coord == "tt"):
        return None
    if len(coord) != 2:
        raise ValueError(f"SGF 座標長度必須為 2：{coord!r}")
    x, y = ord(coord[0]) - ord("a"), ord(coord[1]) - ord("a")
    if not (0 <= x < size and 0 <= y < size):
        raise ValueError(f"SGF 座標越界：{coord!r} -> ({x}, {y})，盤面 {size} 路")
    return (x, y)


def point_to_sgf(point: Point | None) -> str:
    if point is None:
        return ""
    x, y = point
    return chr(ord("a") + x) + chr(ord("a") + y)


def _from_sgfmill(rc: tuple[int, int], size: int) -> Point:
    """sgfmill 的 (row, col) 以**左下**為原點，轉成 SGF 原生 (x, y)。"""
    row, col = rc
    return (col, size - 1 - row)


def parse_sgf(content: str | bytes) -> ParseResult:
    """解析單局 SGF。永不拋例外；只支援 19 路。只取主線，有變化圖時標記 ``has_variations``。"""
    data = content.encode("utf-8") if isinstance(content, str) else content
    try:
        game = sgf.Sgf_game.from_bytes(data)
    except Exception as exc:  # noqa: BLE001 - 錯誤隔離：任何解析錯誤都轉成結果
        return ParseResult(None, "syntax", f"{type(exc).__name__}: {exc}")

    size = game.get_size()
    if size != BOARD_SIZE:
        return ParseResult(None, "unsupported_size", f"只支援 {BOARD_SIZE} 路，實得 {size}")

    root = game.get_root()
    metadata: dict[str, str] = {}
    for key in root.properties():
        try:
            raw = root.get_raw_list(key)
            metadata[key] = "".join(v.decode("utf-8", "replace") for v in raw)
        except Exception:  # noqa: BLE001
            metadata[key] = ""

    # 只讀 Root 的擺子。不用 sgf_moves.get_setup_and_moves()：它會順便解析整條手順，
    # 讓「手順座標越界」被誤判成擺子錯誤。
    try:
        ab, aw, _ = root.get_setup_stones()
    except ValueError as exc:
        return ParseResult(None, "bad_setup", f"讓子／擺子座標不合法：{exc}")
    if ab & aw:
        return ParseResult(None, "bad_setup", f"同一點同時擺黑白子：{sorted(ab & aw)}")
    setup_b = [_from_sgfmill(rc, size) for rc in ab]
    setup_w = [_from_sgfmill(rc, size) for rc in aw]

    moves: list[Move] = []
    warnings: list[str] = []
    # 從 Root 開始：SGF 允許 Root 本身帶落子（如 ``(;SZ[19]B[aa];W[bb])``），切掉 Root 會靜默丟手。
    # （官方 R2 會走 Root、官方 R1 會跳過 Root——兩份官方碼在此本就不一致。）
    for idx, node in enumerate(game.get_main_sequence()):
        # 擺子只允許在 Root。非 Root 節點即使同時帶落子也必須擋下，否則擺子會被靜默丟棄。
        if idx > 0 and node.has_setup_stones():
            return ParseResult(None, "bad_setup", f"第 {idx} 個節點在主線中途擺子（AB/AW/AE）")
        # sgfmill 的 get_move() 遇到 B[aa]W[bb] 或 B[aa][bb] 只回第一手、不報錯，會靜默丟手。
        props = [k for k in ("B", "W") if node.has_property(k)]
        if len(props) > 1 or any(len(node.get_raw_list(k)) != 1 for k in props):
            return ParseResult(None, "bad_move", f"第 {idx} 個節點的落子屬性不唯一：{props}")
        try:
            color, rc = node.get_move()
        except ValueError as exc:
            return ParseResult(None, "bad_move", f"第 {idx} 個節點座標不合法：{exc}")
        if color is None:
            continue  # 非落子節點（註解等）
        moves.append(Move(color, None if rc is None else _from_sgfmill(rc, size)))

    has_var = _has_variations(game.get_root())
    if has_var:
        warnings.append("含變化圖：只取主線")
    return ParseResult(Game(size, tuple(sorted(setup_b)), tuple(sorted(setup_w)),
                            tuple(moves), metadata, has_var, warnings))


def _has_variations(node: sgf.Tree_node) -> bool:
    while True:
        children = list(node)
        if len(children) > 1:
            return True
        if not children:
            return False
        node = children[0]
