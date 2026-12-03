"""訓練集稽核：Schema、去重、同盤雙視角、Metadata 洩漏（PROJECT_PLAN.md §3.2）。

R1、R2 共用同一份訓練集，所以稽核只做一次、兩題共用結論：

* **Schema**：欄位齊全、缺值、非法棋色、非法等級、檔名與 ``rank`` 欄不一致、
  檔內 ``game_id`` 重複（官方 ``game_id`` 只在單一等級檔內唯一，跨檔重複不算錯）。
* **解析**：每局走 ``parse_sgf()``（永不拋例外），壞檔只計數，不中斷整批。
* **去重**：原文 SHA-256 完全相同；以及只看讓子與手順的 ``move_sequence_hash``。
  同一手順分成「同盤雙視角」（一黑一白各一筆）與「同視角重複」（同棋色出現多次）。
  兩者都意味著切分時必須**整組放同一側**，否則 Train／Validation 會共用同一盤棋。
* **洩漏**：Root 裡的 ``PB/PW/BR/WR`` 等、未審查的 Root 屬性、SGF 內文出現 ``player_id``。

輸出只含計數、雜湊與 ``(source, row, game_id)`` 定位，**不含棋譜內容**（§5.5 不得保存受限棋譜）。
這裡只產生診斷，不決定切分；切分見 W1-D02-03。
"""

from __future__ import annotations

import hashlib
import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Iterable

from src.common.schema import COLORS, LEVELS, RANK_TO_ID, TRAIN_COLUMNS
from src.common.sgf_parser import LEAKY_METADATA_KEYS, SAFE_METADATA_KEYS, parse_sgf

AUDIT_VERSION = "data_audit.v1"

# 純格式屬性，不帶對局資訊。其餘未列入 SAFE／LEAKY 的 Root 屬性一律記為「未審查」。
FORMAT_METADATA_KEYS = frozenset({"GM", "FF", "CA", "AP", "ST"})

# 手數太少的棋局，不同對局也可能有相同手順（例如同一套開局後中盤認輸前就結束）。
# 這些不參與手順去重，只另外計數，避免把巧合誤判成重複。
DEFAULT_MIN_MOVES_FOR_DEDUP = 10

# 官方測試題每題局數（官網資料說明，`docs/official_spec_audit.md` §3）：5／10／15／20 盤各 100 題。
# 玩家局數不足 N 時抽不出該題型。原企劃 §3.2 的 N={5,7,20} 已依 APR-20261013-02 改用官方形狀。
GAMES_PER_PLAYER_THRESHOLDS = (5, 10, 15, 20)

# 官方 R1 候選庫每人 100 盤、只收執黑（同上 §3）。本機模擬池需要「候選 100 盤＋查詢 N 盤」皆不重複的執黑棋局。
R1_CANDIDATE_GAMES_PER_PLAYER = 100

# player_id 太短時做子字串比對會大量誤報（例如 "a1" 出現在座標裡）。
MIN_PLAYER_ID_LEN_FOR_LEAK_SCAN = 6


@dataclass(frozen=True, slots=True)
class RowKey:
    """一筆訓練資料的定位。``row`` 為資料列序號（從 1 起算，不含表頭）。"""

    source: str
    row: int
    game_id: str

    def as_dict(self) -> dict[str, Any]:
        return {"source": self.source, "row": self.row, "game_id": self.game_id}


@dataclass(slots=True)
class _Row:
    key: RowKey
    player_id: str
    rank: str
    color: str
    sgf_sha256: str | None   # 空白棋譜為 None，不參與原文去重
    move_hash: str | None
    n_moves: int | None


class TrainAuditor:
    """逐檔餵入訓練資料列，最後 ``report()``。記憶體只保存每列的雜湊與標籤，不保存棋譜。"""

    def __init__(self, *, max_examples: int = 20,
                 min_moves_for_dedup: int = DEFAULT_MIN_MOVES_FOR_DEDUP) -> None:
        self.max_examples = max_examples
        self.min_moves_for_dedup = min_moves_for_dedup
        self._rows: list[_Row] = []
        self._files: list[dict[str, Any]] = []
        self._issues: Counter[str] = Counter()
        self._missing_by_column: Counter[str] = Counter()
        self._examples: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self._parse_fail: Counter[str] = Counter()
        self._variations = 0
        self._leaky_keys: Counter[str] = Counter()
        self._unreviewed_keys: Counter[str] = Counter()

    # -- 輸入 -----------------------------------------------------------------
    def add_file(self, source: str, fieldnames: list[str] | None,
                 rows: Iterable[dict[str, str | None]],
                 expected_rank: str | None = None) -> None:
        """``expected_rank`` 由檔名推得（``train_3D.csv -> "3D"``）；不知道就給 None。"""
        cols = list(fieldnames or [])
        info: dict[str, Any] = {
            "source": source,
            "columns": cols,
            "missing_columns": [c for c in TRAIN_COLUMNS if c not in cols],
            "extra_columns": [c for c in cols if c not in TRAIN_COLUMNS],
            # csv.DictReader 遇到重複表頭時，後面的值會**靜默覆寫**前面的，
            # 一列裡兩個互相矛盾的 rank 只會剩一個。必須當成 Schema 錯誤。
            "duplicate_columns": sorted(c for c, n in Counter(cols).items() if n > 1),
            "expected_rank_from_filename": expected_rank,
            "rows": 0,
        }
        seen_game_ids: set[str] = set()
        for i, raw in enumerate(rows, start=1):
            info["rows"] += 1
            self._add_row(source, i, raw, expected_rank, seen_game_ids)
        self._files.append(info)

    def _note(self, kind: str, key: RowKey, **extra: Any) -> None:
        self._issues[kind] += 1
        ex = self._examples[kind]
        if len(ex) < self.max_examples:
            ex.append({**key.as_dict(), **extra})

    def _add_row(self, source: str, i: int, raw: dict[str, str | None],
                 expected_rank: str | None, seen_game_ids: set[str]) -> None:
        def val(col: str) -> str:
            v = raw.get(col)
            # csv.DictReader 遇到欄位數不足時給 None；一律視為缺值。
            if v is None:
                return ""
            return v if col == "sgf_content" else v.strip()

        player_id, game_id, rank, color, sgf_text = (val(c) for c in TRAIN_COLUMNS)
        key = RowKey(source, i, game_id)

        # csv.DictReader 把比表頭多出來的欄位放在 restkey（預設 None）底下；
        # 只讀五個欄位的話這些值會被靜默丟棄，通常代表 SGF 內含未跳脫的逗號或欄位錯位。
        surplus = raw.get(None)  # type: ignore[call-overload]
        if surplus:
            self._note("surplus_fields", key, n_surplus=len(surplus))

        for col, v in zip(TRAIN_COLUMNS, (player_id, game_id, rank, color, sgf_text)):
            if v == "" or (col == "sgf_content" and not v.strip()):
                self._missing_by_column[col] += 1
                self._note("missing_value", key, column=col)

        if color and color not in COLORS:
            self._note("illegal_color", key, value=color)
        if rank and rank not in RANK_TO_ID:
            self._note("illegal_rank", key, value=rank)
        if expected_rank and rank in RANK_TO_ID and rank != expected_rank:
            self._note("rank_filename_mismatch", key, value=rank, expected=expected_rank)
        if game_id:
            if game_id in seen_game_ids:
                self._note("duplicate_game_id_in_file", key)
            seen_game_ids.add(game_id)

        sgf_sha = hashlib.sha256(sgf_text.encode("utf-8")).hexdigest() if sgf_text.strip() else None
        move_hash: str | None = None
        n_moves: int | None = None
        if sgf_text.strip():
            res = parse_sgf(sgf_text)
            if res.game is None:
                self._parse_fail[res.error_kind or "unknown"] += 1
                self._note("parse_failure", key, error_kind=res.error_kind)
            else:
                g = res.game
                move_hash = g.move_sequence_hash()
                n_moves = len(g.moves)
                if g.has_variations:
                    self._variations += 1
                for k in g.metadata:
                    if k in LEAKY_METADATA_KEYS:
                        self._leaky_keys[k] += 1
                    elif k not in SAFE_METADATA_KEYS and k not in FORMAT_METADATA_KEYS:
                        self._unreviewed_keys[k] += 1
                if g.leaky_metadata_keys():
                    self._note("leaky_metadata", key, keys=g.leaky_metadata_keys())
            if len(player_id) >= MIN_PLAYER_ID_LEN_FOR_LEAK_SCAN and player_id in sgf_text:
                self._note("player_id_in_sgf", key)

        self._rows.append(_Row(key, player_id, rank, color, sgf_sha, move_hash, n_moves))

    def records(self) -> list[dict[str, Any]]:
        """每列的定位、標籤與手順雜湊（不含棋譜），供切分使用。``move_hash`` 為 None 表示無法解析。"""
        return [
            {**r.key.as_dict(), "player_id": r.player_id, "rank": r.rank, "color": r.color,
             "move_hash": r.move_hash, "n_moves": r.n_moves}
            for r in self._rows
        ]

    # -- 去重 -----------------------------------------------------------------
    def move_groups(self) -> list[list[RowKey]]:
        """手順相同（且手數達門檻）的列，每組至少兩筆。切分時每組必須整組放同一側。"""
        return [[r.key for r in grp] for grp in self._move_groups_rows()]

    def _move_groups_rows(self) -> list[list[_Row]]:
        by_hash: dict[str, list[_Row]] = defaultdict(list)
        for r in self._rows:
            if r.move_hash is not None and (r.n_moves or 0) >= self.min_moves_for_dedup:
                by_hash[r.move_hash].append(r)
        return [g for g in by_hash.values() if len(g) > 1]

    def _dedup_report(self) -> dict[str, Any]:
        by_sha: dict[str, list[_Row]] = defaultdict(list)
        for r in self._rows:
            if r.sgf_sha256 is not None:   # 含解析失敗的列：壞檔重複也是重複
                by_sha[r.sgf_sha256].append(r)
        exact = [g for g in by_sha.values() if len(g) > 1]

        cats: Counter[str] = Counter()
        examples: dict[str, list[list[dict[str, Any]]]] = defaultdict(list)

        def mark(cat: str, grp: list[_Row]) -> None:
            cats[cat] += 1
            if len(examples[cat]) < self.max_examples:
                examples[cat].append([
                    {**r.key.as_dict(), "player_id": r.player_id, "rank": r.rank, "color": r.color}
                    for r in grp
                ])

        groups = self._move_groups_rows()
        for grp in groups:
            by_color: dict[str, list[_Row]] = defaultdict(list)
            for r in grp:
                by_color[r.color].append(r)
            if {"B", "W"} <= by_color.keys():
                mark("dual_view", grp)
                b_players = {r.player_id for r in by_color["B"]}
                w_players = {r.player_id for r in by_color["W"]}
                if b_players & w_players:
                    mark("dual_view_same_player", grp)
            if any(len(rs) > 1 for rs in by_color.values()):
                mark("same_view_duplicate", grp)
                for rs in by_color.values():
                    if len({r.player_id for r in rs}) > 1:
                        mark("same_view_conflicting_player", grp)
                        break
                for rs in by_color.values():
                    if len({r.rank for r in rs}) > 1:
                        mark("same_view_conflicting_rank", grp)
                        break
            if len({r.key.source for r in grp}) > 1:
                mark("cross_file", grp)

        short = sum(
            1 for r in self._rows
            if r.move_hash is not None and (r.n_moves or 0) < self.min_moves_for_dedup
        )
        return {
            "min_moves_for_dedup": self.min_moves_for_dedup,
            "rows_below_min_moves": short,
            "exact_sgf_duplicate_groups": len(exact),
            "exact_sgf_duplicate_extra_rows": sum(len(g) - 1 for g in exact),
            "move_sequence_groups": len(groups),
            "move_sequence_rows_in_groups": sum(len(g) for g in groups),
            "categories": {c: cats.get(c, 0) for c in (
                "dual_view", "dual_view_same_player", "same_view_duplicate",
                "same_view_conflicting_player", "same_view_conflicting_rank", "cross_file")},
            "examples": dict(examples),
            "split_requirement": "同一 move_sequence 群組的所有列必須切到同一側（W1-D02-03）",
        }

    # -- 統計 -----------------------------------------------------------------
    def _player_report(self) -> dict[str, Any]:
        rows_per_player: Counter[str] = Counter()
        parsed_per_player: Counter[str] = Counter()
        # 題型門檻只能用**不同且可解析**的棋局計算：§3.2 明文禁止重用同盤充數。
        distinct: dict[str, set[str]] = defaultdict(set)
        # 分執色：R2 一題的棋局全同一執色、R1 只用執黑（官方題目形狀），所以門檻要按執色各算一次。
        distinct_by_color: dict[str, dict[str, set[str]]] = {c: defaultdict(set) for c in COLORS}
        ranks: dict[str, set[str]] = defaultdict(set)
        for r in self._rows:
            if r.player_id:
                rows_per_player[r.player_id] += 1
                if r.move_hash is not None:
                    parsed_per_player[r.player_id] += 1
                    distinct[r.player_id].add(r.move_hash)
                    if r.color in distinct_by_color:
                        distinct_by_color[r.color][r.player_id].add(r.move_hash)
                if r.rank in RANK_TO_ID:
                    ranks[r.player_id].add(r.rank)
        row_counts = sorted(rows_per_player.values())
        game_counts = sorted(len(distinct.get(p, ())) for p in rows_per_player)
        multi = sorted(p for p, rs in ranks.items() if len(rs) > 1)
        return {
            "n_players": len(rows_per_player),
            "rows_per_player": _describe(row_counts),
            "distinct_games_per_player": _describe(game_counts),
            # 只比「可解析列」與其中的不同手順；壞檔或缺值不算重複。
            "players_with_repeated_games": sum(
                1 for p, n in parsed_per_player.items() if len(distinct[p]) < n),
            "players_below_n_games": {
                str(n): sum(1 for c in game_counts if c < n) for n in GAMES_PER_PLAYER_THRESHOLDS
            },
            "players_below_n_games_basis": "distinct_parsed_move_sequences",
            # 只計該執色至少有一局可解析棋局的玩家；完全沒有該執色棋局者不在分母內。
            "players_below_n_games_by_color": {
                c: {str(n): sum(1 for g in by_p.values() if len(g) < n) for n in GAMES_PER_PLAYER_THRESHOLDS}
                for c, by_p in distinct_by_color.items()
            },
            "players_with_color": {c: len(by_p) for c, by_p in distinct_by_color.items()},
            # R1 本機模擬池：執黑不同棋局 ≥ 100（候選）＋ N（查詢）的玩家數。
            "r1_pool_eligible_players": {
                str(n): sum(1 for g in distinct_by_color["B"].values()
                            if len(g) >= R1_CANDIDATE_GAMES_PER_PLAYER + n)
                for n in GAMES_PER_PLAYER_THRESHOLDS
            },
            "players_with_multiple_ranks": len(multi),
            "players_with_multiple_ranks_examples": [
                {"player_id": p, "ranks": sorted(ranks[p], key=RANK_TO_ID.__getitem__)}
                for p in multi[: self.max_examples]
            ],
        }

    def report(self) -> dict[str, Any]:
        n = len(self._rows)
        parsed = sum(1 for r in self._rows if r.move_hash is not None)
        failed = sum(self._parse_fail.values())
        rank_counts = Counter(r.rank for r in self._rows)
        n_moves = sorted(r.n_moves for r in self._rows if r.n_moves is not None)
        return {
            "audit_version": AUDIT_VERSION,
            "rows_total": n,
            "files": self._files,
            "schema": {
                "issue_counts": dict(sorted(self._issues.items())),
                "missing_by_column": {c: self._missing_by_column.get(c, 0) for c in TRAIN_COLUMNS},
                "examples": dict(self._examples),
            },
            "parse": {
                "attempted": parsed + failed,
                "ok": parsed,
                "failed_by_kind": dict(sorted(self._parse_fail.items())),
                "failure_rate": (failed / (parsed + failed)) if (parsed + failed) else None,
                "with_variations": self._variations,
                "n_moves": _describe(n_moves),
            },
            # 依官方十級順序列出，非法值另列；**不可**用字串排序。
            "rank_counts": {lv: rank_counts.get(lv, 0) for lv in LEVELS},
            "rank_counts_invalid": {
                k: v for k, v in sorted(rank_counts.items()) if k not in RANK_TO_ID
            },
            "color_counts": dict(sorted(Counter(r.color for r in self._rows).items())),
            "players": self._player_report(),
            "dedup": self._dedup_report(),
            "leakage": {
                "leaky_metadata_key_counts": dict(sorted(self._leaky_keys.items())),
                "unreviewed_metadata_key_counts": dict(sorted(self._unreviewed_keys.items())),
                "player_id_in_sgf_rows": self._issues.get("player_id_in_sgf", 0),
                "note": "Root 屬性以白名單放行（sgf_parser.SAFE_METADATA_KEYS）；"
                        "未審查屬性不得直接當特徵",
            },
        }


def _describe(values: list[int]) -> dict[str, Any]:
    """已排序整數的摘要。空清單回 null 欄位，不以 0 假裝有資料。"""
    if not values:
        return {"n": 0, "min": None, "median": None, "mean": None, "max": None}
    return {
        "n": len(values),
        "min": values[0],
        "median": statistics.median(values),
        "mean": round(statistics.fmean(values), 4),
        "max": values[-1],
    }
