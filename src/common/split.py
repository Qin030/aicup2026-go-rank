"""共用切分：Train／Pilot／Calibration／Validation／Holdout（PROJECT_PLAN.md §3.1–3.2）。
R1、R2 **各自**產生自己的切分（§3.4：兩題的 Split 分開保留），但用同一套機制：
* **以玩家為單位**：兩題的測試題都是「沒見過的玩家」的多局棋，所以同一玩家的所有棋局
  必須落在同一切分，否則 Validation 會高估。
* **可依十級分層**（R2 預設）：每位玩家以其最常見等級為層，平手取官方順序較低者。
* **固定種子且與輸入順序無關**：層內以 ``sha256(版本|seed|player_id)`` 排序後依比例切段。
  重排輸入列、增減別的玩家都不會改變既有玩家的排序鍵。
* **同手順跨切分**：同一盤棋（含同盤雙視角）若落在兩個切分，只保留在優先度最高的那一側
  （holdout > validation > calibration > pilot > train），其餘移除並計數。評估端完整、訓練端讓步。
**R1 合格玩家保留**（``reserve``，W1-D06-04）：R1 本機題要求候選玩家有足夠的執黑棋局（官方題型為每人 100 盤參考＋查詢局），
全資料只有約 1,281 位合格玩家；純按比例切，評估切分要佔約 31% 才湊得出一個 400 人的池。``reserve={"validation": 400}``
先在合格玩家（執黑**不同**棋局數 ≥ ``reserve_min_black_games``，與出題器的候選資格同一口徑）中依排序鍵保留指定人數給該切分，
其餘玩家（含未被保留的合格玩家）再照比例切。人數與門檻**沒有預設**，由 R1 作者決定；合格玩家不足即拒絕。
本模組不讀寫檔案；輸出入見 ``tools/dataset_audit.py make-split``。
R1 的 Reference／Query 題目抽樣屬於題目 Manifest，不在本模組。
"""

from __future__ import annotations

import hashlib
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Any, Iterable

from src.common.data_audit import DEFAULT_MIN_MOVES_FOR_DEDUP
from src.common.schema import LEVELS, RANK_TO_ID

SPLIT_VERSION = "split.v1"

# 由低到高的保留優先度。同一盤棋跨切分時保留在最右邊的那一側。
PARTITIONS: tuple[str, ...] = ("train", "pilot", "calibration", "validation", "holdout")
PRIORITY: dict[str, int] = {p: i for i, p in enumerate(PARTITIONS)}

_FRACTION_TOL = 1e-9

# 只用於統計：低於此手數的跨切分移除另計，讓「巧合相同的短局被移除」的規模可見。
SHORT_GAME_MOVES = DEFAULT_MIN_MOVES_FOR_DEDUP


class SplitError(ValueError):
    """切分設定或輸入不合法。"""


def parse_fractions(spec: str, min_partitions: int = 2) -> dict[str, float]:
    """``"train=0.8,validation=0.1,holdout=0.1"`` → dict。格式與數值於 ``validate_fractions`` 檢查。"""
    out: dict[str, float] = {}
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            raise SplitError(f"比例格式應為 name=value：{part!r}")
        name, _, val = part.partition("=")
        name = name.strip()
        if name in out:
            raise SplitError(f"切分名稱重複：{name}")
        try:
            out[name] = float(val)
        except ValueError as exc:
            raise SplitError(f"比例不是數字：{part!r}") from exc
    return validate_fractions(out, min_partitions)


def validate_fractions(fractions: dict[str, float], min_partitions: int = 2) -> dict[str, float]:
    unknown = sorted(set(fractions) - set(PARTITIONS))
    if unknown:
        raise SplitError(f"未知的切分名稱 {unknown}；只允許 {list(PARTITIONS)}")
    if len(fractions) < min_partitions:
        raise SplitError("至少需要兩個切分")
    for k, v in fractions.items():
        if not math.isfinite(v) or v <= 0:
            raise SplitError(f"切分 {k} 的比例必須是正數：{v}")
    total = sum(fractions.values())
    if abs(total - 1.0) > _FRACTION_TOL:
        raise SplitError(f"比例總和必須為 1，實得 {total}")
    # 固定以 PARTITIONS 順序排列，切段結果才不受參數書寫順序影響。
    return {p: fractions[p] for p in PARTITIONS if p in fractions}


def _order_key(seed: int, player_id: str) -> str:
    return hashlib.sha256(f"{SPLIT_VERSION}|{seed}|{player_id}".encode("utf-8")).hexdigest()


def player_stratum(rank_counts: Counter[str]) -> str:
    """玩家的分層等級：最常見者；平手取官方順序較低者（不用字串排序）。"""
    return min(rank_counts, key=lambda r: (-rank_counts[r], RANK_TO_ID[r]))


def assign_players(strata: dict[str, str], fractions: dict[str, float], seed: int,
                   min_partitions: int = 2) -> dict[str, str]:
    """玩家 → 切分。每層內依排序鍵排好，第 i 位玩家以分位點 ``(i+0.5)/n`` 對到累積比例。"""
    fractions = validate_fractions(dict(fractions), min_partitions)
    names = list(fractions)
    cum: list[float] = []
    acc = 0.0
    for n in names:
        acc += fractions[n]
        cum.append(acc)
    cum[-1] = 1.0 + _FRACTION_TOL   # 浮點誤差不能讓最後一位玩家落空

    by_stratum: dict[str, list[str]] = defaultdict(list)
    for pid, st in strata.items():
        by_stratum[st].append(pid)
    out: dict[str, str] = {}
    for players in by_stratum.values():
        players.sort(key=lambda p: _order_key(seed, p))
        n = len(players)
        for i, pid in enumerate(players):
            q = (i + 0.5) / n
            out[pid] = names[next(j for j, c in enumerate(cum) if q < c)]
    return out


@dataclass
class SplitResult:
    assignments: list[dict[str, Any]]   # 依 (source, row) 排序；每列含 partition
    manifest: dict[str, Any]


def parse_reserve(spec: str) -> dict[str, int]:
    """``"validation=400,holdout=400"`` → dict。"""
    out: dict[str, int] = {}
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        name, sep, val = part.partition("=")
        name = name.strip()
        if not sep or name in out:
            raise SplitError(f"保留格式應為 name=人數 且不重複：{part!r}")
        try:
            out[name] = int(val)
        except ValueError as exc:
            raise SplitError(f"保留人數不是整數：{part!r}") from exc
    if not out:
        raise SplitError("--reserve 不可為空")
    return out


def _black_games(rows: Iterable[dict[str, Any]]) -> dict[str, int]:
    """玩家 → 執黑**不同**棋局數（以手順雜湊去重；與出題器 R1 候選資格同一口徑）。"""
    seen: dict[str, set[str]] = defaultdict(set)
    for r in rows:
        if r.get("color") == "B":
            seen[r["player_id"]].add(r["move_hash"])
    return {p: len(s) for p, s in seen.items()}


def reserve_players(black_games: dict[str, int], reserve: dict[str, int], min_black_games: int,
                    seed: int) -> dict[str, str]:
    """合格玩家（執黑不同棋局 ≥ 門檻）依排序鍵保留給指定切分；依優先度由高到低（holdout 先）取。"""
    bad = sorted(k for k in reserve if k not in PARTITIONS[1:])
    if bad:
        raise SplitError(f"只能保留給評估切分（{list(PARTITIONS[1:])}），不合法：{bad}")
    if any(isinstance(n, bool) or not isinstance(n, int) or n < 1 for n in reserve.values()):
        raise SplitError(f"保留人數必須是正整數：{reserve}")
    if isinstance(min_black_games, bool) or not isinstance(min_black_games, int) or min_black_games < 1:
        raise SplitError(f"reserve_min_black_games 必須是正整數：{min_black_games!r}")
    eligible = sorted((p for p, n in black_games.items() if n >= min_black_games), key=lambda p: _order_key(seed, p))
    need = sum(reserve.values())
    if len(eligible) < need:
        raise SplitError(f"合格玩家（執黑不同棋局 ≥ {min_black_games}）只有 {len(eligible)} 位，不夠保留 {need} 位：{reserve}")
    out: dict[str, str] = {}
    it = iter(eligible)
    for part in sorted(reserve, key=PRIORITY.__getitem__, reverse=True):
        for _ in range(reserve[part]):
            out[next(it)] = part
    return out


def build_split(records: Iterable[dict[str, Any]], *, task: str, fractions: dict[str, float],
                seed: int, stratify_by_rank: bool, reserve: dict[str, int] | None = None,
                reserve_min_black_games: int | None = None) -> SplitResult:
    """``records`` 來自 ``TrainAuditor.records()``。``reserve`` 見模組說明（只限 R1，須同時給門檻）。"""
    if task not in ("r1", "r2"):
        raise SplitError(f"task 必須是 r1 或 r2：{task!r}")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise SplitError(f"seed 必須是整數：{seed!r}")
    if (reserve is None) != (reserve_min_black_games is None):
        raise SplitError("reserve 與 reserve_min_black_games 必須同時給（人數與門檻皆由 R1 作者決定，沒有預設）")
    if reserve is not None and task != "r1":
        raise SplitError("合格玩家保留只用於 R1（以執黑棋局數定義合格）")
    # 有保留時，其餘玩家可以只進一個切分（例如全部進 train）；切分總數仍須 ≥ 2。
    fractions = validate_fractions(dict(fractions), 1 if reserve else 2)
    if reserve and len(set(fractions) | set(reserve)) < 2:
        raise SplitError("至少需要兩個切分")

    excluded: Counter[str] = Counter()
    usable: list[dict[str, Any]] = []
    for r in records:
        if not r.get("player_id"):
            excluded["missing_player_id"] += 1
        elif r.get("move_hash") is None:
            excluded["unparsed_or_missing_sgf"] += 1
        elif not r.get("n_moves"):
            # 零手的棋局手順雜湊全部相同，會被當成同一盤而互相剔除；也沒有可學的內容。
            excluded["empty_game"] += 1
        # R2 的等級就是標籤：不論是否分層，非法等級都不能進任何切分。
        elif (task == "r2" or stratify_by_rank) and r.get("rank") not in RANK_TO_ID:
            excluded["invalid_rank"] += 1
        else:
            usable.append(r)

    # 1. 玩家分層與指派
    player_ranks: dict[str, Counter[str]] = defaultdict(Counter)
    for r in usable:
        player_ranks[r["player_id"]][r.get("rank", "")] += 1
    black_before = _black_games(usable)
    reserved = (reserve_players(black_before, reserve, reserve_min_black_games, seed)
                if reserve is not None else {})
    rest = [p for p in player_ranks if p not in reserved]
    if stratify_by_rank:
        strata = {p: player_stratum(player_ranks[p]) for p in rest}
    else:
        strata = {p: "all" for p in rest}
    player_part = {**assign_players(strata, fractions, seed, 1 if reserve else 2), **reserved}

    # 2. 同手順跨切分：只留最高優先度那一側
    #
    # 刻意**不**沿用 TrainAuditor 的 min_moves_for_dedup：稽核的門檻回答「是不是同一盤棋」，
    # 這裡回答「同一份模型輸入會不會同時出現在訓練與評估」。手順完全相同的短局，
    # 輸入（盤面歷史）就完全相同，跨切分就是樣本洩漏，不論它們是不是不同的對局。
    # 代價是可能移除少數巧合相同的短局；數量另計於 cross_partition_duplicate_short_rows。
    by_hash: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in usable:
        by_hash[r["move_hash"]].append(r)
    dropped: set[tuple[str, int]] = set()
    dropped_short = 0
    cross_groups = 0
    for grp in by_hash.values():
        parts = {player_part[r["player_id"]] for r in grp}
        if len(parts) > 1:
            cross_groups += 1
            keep = max(parts, key=PRIORITY.__getitem__)
            for r in grp:
                if player_part[r["player_id"]] != keep:
                    dropped.add((r["source"], r["row"]))
                    if r["n_moves"] < SHORT_GAME_MOVES:
                        dropped_short += 1
    excluded["cross_partition_duplicate"] = len(dropped)

    assignments = sorted(
        (
            {"source": r["source"], "row": r["row"], "game_id": r["game_id"],
             "player_id": r["player_id"], "rank": r.get("rank", ""),
             "partition": player_part[r["player_id"]]}
            for r in usable if (r["source"], r["row"]) not in dropped
        ),
        key=lambda a: (a["source"], a["row"]),
    )

    # 3. 驗證：玩家與手順皆不得跨切分（由構造保證，這裡重新計算以防日後改壞）
    hash_of = {(r["source"], r["row"]): r["move_hash"] for r in usable}
    player_parts: dict[str, set[str]] = defaultdict(set)
    hash_parts: dict[str, set[str]] = defaultdict(set)
    for a in assignments:
        player_parts[a["player_id"]].add(a["partition"])
        hash_parts[hash_of[(a["source"], a["row"])]].add(a["partition"])
    player_overlap = sum(1 for s in player_parts.values() if len(s) > 1)
    game_overlap = sum(1 for s in hash_parts.values() if len(s) > 1)
    if player_overlap or game_overlap:   # pragma: no cover - 構造上不可能，發生即為程式錯誤
        raise SplitError(f"切分後仍有重疊：玩家 {player_overlap}、棋局 {game_overlap}")

    # 4. 統計與警告
    per_part: dict[str, dict[str, Any]] = {}
    kept = {(a["source"], a["row"]) for a in assignments}
    black_after = _black_games(r for r in usable if (r["source"], r["row"]) in kept)
    for p in [q for q in PARTITIONS if q in fractions or q in (reserve or {})]:
        rows = [a for a in assignments if a["partition"] == p]
        rc = Counter(a["rank"] for a in rows)
        per_part[p] = {
            "rows": len(rows),
            "players": len({a["player_id"] for a in rows}),
            "rank_counts": {lv: rc.get(lv, 0) for lv in LEVELS},
        }
        if reserve is not None:
            per_part[p]["reserved_players"] = sum(1 for v in reserved.values() if v == p)
            per_part[p]["eligible_players"] = sum(
                1 for pid in {a["player_id"] for a in rows} if black_after.get(pid, 0) >= reserve_min_black_games)
    warnings = [f"切分 {p} 沒有任何玩家（資料量或分層太小）"
                for p, v in per_part.items() if v["players"] == 0]
    if reserve is not None:
        fell = sorted(p for p in reserved if black_after.get(p, 0) < reserve_min_black_games)
        if fell:
            warnings.append(f"{len(fell)} 位保留玩家在跨切分去重後執黑不同棋局低於 {reserve_min_black_games}，"
                            "出題時可能不合格")

    h = hashlib.sha256()
    h.update(f"{SPLIT_VERSION}\n".encode())
    for a in assignments:
        h.update(f"{a['source']}\t{a['row']}\t{a['game_id']}\t{a['player_id']}\t{a['partition']}\n"
                 .encode("utf-8"))

    manifest = {
        "split_version": SPLIT_VERSION,
        "task": task,
        "seed": seed,
        "fractions": fractions,
        "reserve": None if reserve is None else {
            "counts": dict(sorted(reserve.items(), key=lambda kv: PRIORITY[kv[0]])),
            "min_black_games": reserve_min_black_games,
            "basis": "執黑不同棋局數（手順雜湊去重），去重前計算；依排序鍵、優先度高的切分先取",
            "eligible_players": sum(1 for n in black_before.values() if n >= reserve_min_black_games),
            "eligible_left_to_fractions": sum(1 for p, n in black_before.items()
                                              if n >= reserve_min_black_games and p not in reserved)},
        "unit": "player",
        "stratify_by_rank": stratify_by_rank,
        "stratum_basis": "玩家最常見等級，平手取官方順序較低者" if stratify_by_rank else None,
        "duplicate_policy": "同手順跨切分時只保留於優先度最高者：" + " > ".join(reversed(PARTITIONS)),
        "rows_input": len(usable) + sum(v for k, v in excluded.items() if k != "cross_partition_duplicate"),
        "rows_assigned": len(assignments),
        "excluded": dict(sorted(excluded.items())),
        "cross_partition_duplicate_groups": cross_groups,
        "cross_partition_duplicate_short_rows": dropped_short,
        "short_game_moves": SHORT_GAME_MOVES,
        "partitions": per_part,
        "checks": {"player_overlap": player_overlap, "game_overlap": game_overlap},
        "warnings": warnings,
        "split_hash": h.hexdigest(),
    }
    return SplitResult(assignments, manifest)
