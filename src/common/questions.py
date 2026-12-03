"""共用本機出題器（PROJECT_PLAN.md §3.2「模擬題」、`APR-20261013-02`）。R1、R2 共用唯一一份。

依官網題型（`docs/official_spec_audit.md` §3，`OFFICIAL_TEXT`）把**一個切分內**的棋局組成本機評估題：

* **兩題共通**：每題局數 ``N ∈ {5, 10, 15, 20}``，各 N 題數相等（官方各 100 題）。
* **R2**：一題 = 一位玩家的 N 盤，**全部同一執色**；答案是該玩家的等級。
* **R1**：候選池每人 ``candidate_games``（官方 100）盤**執黑**作參考；一題 = 池內某位玩家**另外**的 N 盤執黑；
  答案必在該題所屬的池內。各池玩家互斥。

紀律：

* **以玩家為單位**：輸入應來自 ``split.build_split`` 的某一個切分（例如 validation），切分已保證玩家與棋局不跨切分。
* **不重用棋局**：以 ``game_key``（手順雜湊）判定同一盤棋；同一盤棋在全部題目與候選參考中最多出現一次，
  重複列只留 ``(source, row)`` 最小者並計數。
* **確定性且與輸入順序無關**：所有排序鍵都是 ``sha256(版本|seed|…)``；重排輸入列不會改變結果。
* **缺額如實記錄**：玩家或棋局不夠時，那一格少出題並寫進 ``shortfalls``，**不**放寬條件或重用棋局湊數（§3.2）。
* **R2 等級比例由呼叫端決定**：官方測試題的等級分布未知，``level_balance`` 沒有預設值
  （``uniform``＝十級等量；``player_proportional``＝依該切分內可出題玩家數比例）。W1 不替 R2 作者決定（§2.2）。
* **答案不進題目**：``QuestionSet.questions`` 只有題號、局數、執色與棋局定位；答案在 ``truth``、出題玩家在 ``clusters``
  （供以玩家分群的 Bootstrap，§4.1）。棋局定位的 ``source`` 是 ``train_<等級>.csv``，**本身會洩漏 R2 答案**，
  所以預測端只能拿 ``official_question_rows()``／``official_candidate_rows()`` 產生的**官方格式**資料列（只有 SGF 與執色）。
* **題目含 ID、Manifest 不含**：題目、答案、候選都帶官方 ``player_id``／``game_id``，只能寫進不進 Git 的檔案；
  ``manifest`` 只有計數、參數與雜湊。

本模組不讀寫檔案；CSV 讀取與輸出見 ``tools/dataset_audit.py make-questions``。
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter, defaultdict, deque
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Mapping

from src.common.schema import COLORS, LEVELS, RANK_TO_ID

QUESTIONS_VERSION = "questions.v1"
# 格位分給玩家的規則（W1-D07-07 起寫入 Manifest）。排序鍵仍用 QUESTIONS_VERSION，max_questions_per_player=1 的題目與之前相同；
# 沒有這個欄位的舊 Manifest＝依種子順序塞滿（max_questions_per_player>1 時題目集中在前面的玩家）。
ALLOCATION_RULE = "fewest_questions_first"

# 官方題型（官網資料說明）：兩題每題 5／10／15／20 盤，各 100 題；題目檔固定 sgf_1…sgf_20、color_1…color_20 欄。
OFFICIAL_NUM_GAMES: tuple[int, ...] = (5, 10, 15, 20)
OFFICIAL_MAX_GAMES = 20
# 官方 R1 候選庫：400 位候選、每人 100 盤、只收執黑。
R1_POOL_SIZE = 400
R1_CANDIDATE_GAMES = 100
R1_COLOR = "B"

LEVEL_BALANCES = ("uniform", "player_proportional")
# 本機題不對應任何官方池：不用 pub_／priv_ 前綴，避免被計分器當成官方 Public／Private 題。
QUESTION_ID_PREFIX = "loc_"
CANDIDATE_COLUMNS = ("game_id", "player_id", "sgf_content", "color")


class QuestionError(ValueError):
    """出題參數或輸入不合法。"""


@dataclass
class QuestionSet:
    task: str                                   # "R1" / "R2"
    questions: list[dict[str, Any]]             # 題號、局數、執色、R1 池別、棋局定位（含 ID，不給預測端）
    truth: dict[str, str]                       # question_id → 答案（R1：player_id；R2：等級）
    clusters: dict[str, str]                    # question_id → 出題玩家（以玩家分群的 Bootstrap 用）
    manifest: dict[str, Any]                    # 只含計數、參數與雜湊
    candidates: list[dict[str, Any]] = field(default_factory=list)   # R1 候選參考棋局（含 ID）


# --- 小工具 -----------------------------------------------------------------

def _key(seed: int, *parts: Any) -> str:
    return hashlib.sha256("|".join([QUESTIONS_VERSION, str(seed), *map(str, parts)]).encode("utf-8")).hexdigest()


def _check_int(name: str, v: Any, minimum: int) -> int:
    if isinstance(v, bool) or not isinstance(v, int) or v < minimum:
        raise QuestionError(f"{name} 必須是 ≥ {minimum} 的整數：{v!r}")
    return v


def _check_num_games(num_games: Iterable[int]) -> tuple[int, ...]:
    ns = tuple(num_games)
    if not ns:
        raise QuestionError("num_games 不可為空")
    for n in ns:
        _check_int("num_games 的每個值", n, 1)
    if len(set(ns)) != len(ns):
        raise QuestionError(f"num_games 有重複：{ns}")
    return tuple(sorted(ns))


def apportion(total: int, weights: Mapping[str, float], order: list[str]) -> dict[str, int]:
    """最大餘數法：把 ``total`` 依 ``weights`` 分配成整數，總和恰為 ``total``。

    餘數相同時依 ``order`` 先後決定（呼叫端以種子雜湊排出 ``order``，結果確定且不固定偏向某一類）。
    權重全為 0 時無從分配：全部回 0，由呼叫端記缺額。
    """
    if set(order) != set(weights) or len(order) != len(weights):
        raise QuestionError("apportion 的 order 必須恰好是 weights 的所有鍵")
    if any(w < 0 for w in weights.values()):
        raise QuestionError(f"權重不可為負：{dict(weights)}")
    s = sum(weights.values())
    if total <= 0 or s <= 0:
        return {k: 0 for k in order}
    exact = {k: total * weights[k] / s for k in order}
    out = {k: int(exact[k]) for k in order}
    rest = total - sum(out.values())
    rank = {k: i for i, k in enumerate(order)}
    for k in sorted(order, key=lambda k: (-(exact[k] - out[k]), rank[k]))[:rest]:
        out[k] += 1
    return out


def _ref(r: Mapping[str, Any], color: str) -> dict[str, Any]:
    return {"source": r["source"], "row": r["row"], "game_id": r["game_id"], "color": color}


def _prepare(records: Iterable[Mapping[str, Any]], *, task: str) -> tuple[list[dict[str, Any]], Counter[str], int]:
    """篩出可用列並對同一盤棋去重。回傳 (可用列, 排除計數, 輸入列數)。

    先依 ``(source, row)`` 排序再去重，所以「保留哪一列」與輸入順序無關。
    """
    rows = sorted((dict(r) for r in records), key=lambda r: (str(r.get("source")), r.get("row") or 0))
    excluded: Counter[str] = Counter()
    seen: set[str] = set()
    usable: list[dict[str, Any]] = []
    for r in rows:
        color = (r.get("color") or "").strip()
        if not r.get("player_id"):
            excluded["missing_player_id"] += 1
        elif color not in COLORS:
            excluded["illegal_color"] += 1
        elif not r.get("game_key"):
            excluded["unparsed_or_missing_game"] += 1
        elif task == "r2" and r.get("rank") not in RANK_TO_ID:
            excluded["invalid_rank"] += 1
        elif task == "r1" and color != R1_COLOR:
            excluded["not_black"] += 1          # 官方 R1 題目與候選只收執黑
        elif r["game_key"] in seen:
            excluded["duplicate_game"] += 1
        else:
            seen.add(r["game_key"])
            r["color"] = color
            usable.append(r)
    return usable, excluded, len(rows)


def _hash_json(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
                          .encode("utf-8")).hexdigest()


def _input_hash(usable: list[dict[str, Any]]) -> str:
    h = hashlib.sha256(f"{QUESTIONS_VERSION}\n".encode())
    for r in usable:
        h.update(f"{r['source']}\t{r['row']}\t{r['game_id']}\t{r['player_id']}\t{r['color']}\t{r.get('rank', '')}\t"
                 f"{r['game_key']}\n".encode("utf-8"))
    return h.hexdigest()


def _verify(questions: list[dict[str, Any]], candidates: list[dict[str, Any]],
            key_of: Mapping[tuple[str, int], str], num_games: tuple[int, ...]) -> dict[str, int]:
    """由構造保證的性質，這裡重新計算以防日後改壞。違反即拋例外（程式錯誤，不是資料問題）。"""
    used: Counter[str] = Counter()
    for c in candidates:
        for g in c["games"]:
            used[key_of[(g["source"], g["row"])]] += 1
    bad_shape = 0
    for q in questions:
        if (q["num_games"] not in num_games or len(q["games"]) != q["num_games"]
                or any(g["color"] != q["color"] for g in q["games"])):
            bad_shape += 1
        for g in q["games"]:
            used[key_of[(g["source"], g["row"])]] += 1
    reuse = sum(1 for n in used.values() if n > 1)
    ids = [q["question_id"] for q in questions]
    dup_ids = len(ids) - len(set(ids))
    if reuse or bad_shape or dup_ids:   # pragma: no cover - 構造上不可能，發生即為程式錯誤
        raise QuestionError(f"出題結果不一致：棋局重用 {reuse}、題目形狀錯誤 {bad_shape}、題號重複 {dup_ids}")
    return {"game_reuse": reuse, "bad_shape": bad_shape, "duplicate_question_ids": dup_ids}


def _round_robin_slots(quota: Mapping[Any, int], cells: list[Any]) -> list[Any]:
    """依 ``cells`` 的順序一輪各取一格，直到各格配額取完。配額不可行時，排在後面的格位才會落空，
    所以缺額分散到各格，而不是集中在某一格。"""
    out: list[Any] = []
    for r in range(max(quota.values(), default=0)):
        out += [cell for cell in cells if r < quota.get(cell, 0)]
    return out


def _match_slots(slots: list[tuple[int, str]], players: list[str], budget: Mapping[tuple[str, str], int],
                 max_q: int) -> dict[int, str]:
    """把題目格位（每格要一位玩家出 N 盤某執色）分給玩家：增廣路徑法，盡量填滿。

    限制：每位玩家最多 ``max_q`` 題；同一執色各題局數總和不超過 ``budget[(玩家, 執色)]``。
    ``max_q=1`` 時就是二分圖最大匹配——只要配額可行就一定填滿，不會因為先把「唯一能出大 N 的玩家」
    用在小 N 而產生人為缺額；``max_q>1`` 時是同一方法的啟發式延伸。
    格位依 ``slots`` 順序嘗試；能直接接手的玩家中，先給**目前題數最少**者（同數依 ``players`` 的種子排序），
    讓 ``max_q>1`` 時題目分散到最多玩家（``ALLOCATION_RULE``，W1-D07-07）。結果確定。回傳格位索引 → 玩家。
    """
    owner: dict[int, str] = {}
    held: dict[str, list[int]] = defaultdict(list)
    used: Counter[tuple[str, str]] = Counter()          # (玩家, 執色) → 已用局數；檢查為 O(1)

    def can_add(p: str, s: int) -> bool:
        n, c = slots[s]
        return len(held[p]) < max_q and used[(p, c)] + n <= budget.get((p, c), 0)

    def can_swap(p: str, out: int, s: int) -> bool:
        """p 釋出 ``out``、改接 ``s`` 後是否放得下（題數不變，只看該執色局數）。"""
        n, c = slots[s]
        n_out, c_out = slots[out]
        return used[(p, c)] - (n_out if c_out == c else 0) + n <= budget.get((p, c), 0)

    def give(p: str, s: int) -> None:
        owner[s] = p
        held[p].append(s)
        used[(p, slots[s][1])] += slots[s][0]

    def take_back(p: str, s: int) -> None:
        held[p].remove(s)
        used[(p, slots[s][1])] -= slots[s][0]

    def augment(i: int) -> bool:
        """以 BFS 找增廣路徑（迴圈實作，不受遞迴深度限制）。

        節點 = 「玩家 p 接下格位 s」；若 p 放不下，就讓 p 釋出手上某一格 j（換成 s 後仍放得下），
        再替 j 找下一位玩家。同一玩家在搜尋中只出現一次，所以路徑上的玩家互不相同、可直接套用。
        第一層依 ``players`` 順序檢查，能直接接手者優先（不必動到別人）。
        """
        unseen = list(players)                             # 每個玩家在一次搜尋中最多進佇列一次；名單隨展開縮小
        nodes: list[tuple[str, int, int | None]] = []      # (玩家, 要接的格位, 父節點：其玩家釋出了這一格)
        queue: deque[int] = deque()

        def expand(s: int, parent: int | None) -> None:
            nonlocal unseen
            n, c = slots[s]
            rest = []
            for p in unseen:
                if budget.get((p, c), 0) >= n:
                    nodes.append((p, s, parent))
                    queue.append(len(nodes) - 1)
                else:
                    rest.append(p)
            unseen = rest

        # 快路徑：能直接接手者優先，不動到別人；其中先給目前題數最少者（sorted 是穩定排序，同數仍依種子順序）。
        # 依序塞滿會讓前面的玩家各出滿 max_q 題、後面的玩家一題都沒有，評估涵蓋的玩家變少（W1-D07-07 實測：
        # R2 validation 4,000 題只用到 801 人中的 514 人）。max_q=1 時題數只有 0／1，已有題者本來就接不了，與依序檢查相同。
        for p in sorted(players, key=lambda q: len(held[q])):
            if can_add(p, i):
                give(p, i)
                return True
        expand(i, None)
        while queue:
            k = queue.popleft()
            p, s, _ = nodes[k]
            if can_add(p, s):
                cur: int | None = k
                while cur is not None:                     # 沿路徑套用：父節點的玩家先釋出該格，每位玩家再接下自己的格位
                    p2, s2, par = nodes[cur]
                    if par is not None:
                        take_back(nodes[par][0], s2)
                    give(p2, s2)
                    cur = par
                return True
            for j in held[p]:
                if can_swap(p, j, s):
                    expand(j, k)
        return False

    # 同型格位（相同 N 與執色）能接手的玩家集合相同；增廣路徑法中「現在找不到增廣路徑的點，之後也找不到」，
    # 所以某型失敗一次後，之後同型格位直接略過（記為缺額），不必每格重搜——否則不可行時會是平方級時間。
    failed: set[tuple[int, str]] = set()
    for i in range(len(slots)):
        if slots[i] not in failed and not augment(i):
            failed.add(slots[i])
    return owner


def _assign_ids(built: list[dict[str, Any]], id_fmt: Callable[[int], str]) -> list[dict[str, Any]]:
    """依種子排序鍵排好後編題號；排序鍵只用於排序，不留在題目裡。"""
    built.sort(key=lambda q: q["_order"])
    out = []
    for i, q in enumerate(built, start=1):
        out.append({"question_id": id_fmt(i), **{k: v for k, v in q.items() if k != "_order"}})
    return out


def _split_private(built: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], dict[str, str], dict[str, str]]:
    """把答案與出題玩家從題目中拿掉，各自成表。"""
    questions, truth, clusters = [], {}, {}
    for q in built:
        truth[q["question_id"]] = q.pop("_answer")
        clusters[q["question_id"]] = q.pop("_cluster")
        questions.append(q)
    return questions, truth, clusters


def _common_manifest(task: str, seed: int, params: dict[str, Any], n_input: int, usable: list[dict[str, Any]],
                     excluded: Counter[str], qs: QuestionSet, n_requested: int, shortfalls: list[dict[str, Any]],
                     checks: dict[str, Any], num_games: tuple[int, ...]) -> dict[str, Any]:
    per_player = Counter(qs.clusters.values())
    by_n = {str(n): sum(1 for q in qs.questions if q["num_games"] == n) for n in num_games}
    warnings = []
    if len(qs.questions) < n_requested:
        warnings.append(f"只出了 {len(qs.questions)}／{n_requested} 題；缺額見 shortfalls")
    if len(set(by_n.values())) > 1:
        warnings.append(f"各 N 題數不相等（官方各 N 等量）：{by_n}；按 N 分層報告時須注意")
    if num_games != OFFICIAL_NUM_GAMES:
        warnings.append(f"num_games={list(num_games)} 不是官方題型 {list(OFFICIAL_NUM_GAMES)}，分數不可與官方形狀的結果比較")
    return {
        "questions_version": QUESTIONS_VERSION,
        "allocation": ALLOCATION_RULE,
        "task": task,
        "seed": seed,
        "parameters": params,
        "num_games_is_official": num_games == OFFICIAL_NUM_GAMES,
        "rows_input": n_input,
        "rows_usable": len(usable),
        "excluded": dict(sorted(excluded.items())),
        "players_usable": len({r["player_id"] for r in usable}),
        "n_questions_requested": n_requested,
        "n_questions_built": len(qs.questions),
        "by_num_games": by_n,
        "players_in_questions": len(per_player),
        "questions_per_player": {str(k): v for k, v in sorted(Counter(per_player.values()).items())},
        "games_used": sum(len(q["games"]) for q in qs.questions) + sum(len(c["games"]) for c in qs.candidates),
        "shortfalls": shortfalls,
        "checks": checks,
        "input_hash": _input_hash(usable),
        "questions_hash": _hash_json({"questions": qs.questions, "truth": qs.truth, "clusters": qs.clusters,
                                      "candidates": qs.candidates}),
        "warnings": warnings,
        "contains_ids": False,
        "note": "Manifest 只含計數、參數與雜湊；題目、答案與候選檔含官方 ID，不進 Git",
    }


# --- R2 ---------------------------------------------------------------------

def build_r2_questions(records: Iterable[Mapping[str, Any]], *, n_questions: int, seed: int, level_balance: str,
                       max_questions_per_player: int = 1, num_games: Iterable[int] = OFFICIAL_NUM_GAMES,
                       id_prefix: str = QUESTION_ID_PREFIX) -> QuestionSet:
    """R2 本機題。``records`` 每列需有 ``source, row, game_id, player_id, rank, color, game_key``。

    配額：總題數依 N 等分（必須整除），每個 N 內依 ``level_balance`` 分給十級，每格再黑白對半（最大餘數法）。
    出題順序由大 N 到小 N（大 N 最難湊齊），同格內依種子排序的玩家逐一挑選「該執色尚有 ≥ N 盤未用」者。
    """
    seed = _check_int("seed", seed, 0)
    ns = _check_num_games(num_games)
    _check_int("n_questions", n_questions, 1)
    max_q = _check_int("max_questions_per_player", max_questions_per_player, 1)
    if level_balance not in LEVEL_BALANCES:
        raise QuestionError(f"level_balance 必須是 {LEVEL_BALANCES} 之一（沒有預設：官方等級分布未知，由 R2 作者決定）")
    if n_questions % len(ns):
        raise QuestionError(f"n_questions={n_questions} 必須是題型數 {len(ns)} 的倍數（官方各 N 題數相等）")

    usable, excluded, n_input = _prepare(records, task="r2")
    ranks: dict[str, set[str]] = defaultdict(set)
    for r in usable:
        ranks[r["player_id"]].add(r["rank"])
    multi = {p for p, rs in ranks.items() if len(rs) > 1}
    if multi:
        # 玩家層級標籤不一致：無從決定答案，整位玩家排除。
        excluded["multi_rank_player_rows"] += sum(1 for r in usable if r["player_id"] in multi)
        usable = [r for r in usable if r["player_id"] not in multi]
    games: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in usable:
        games[(r["player_id"], r["color"])].append(r)
    for lst in games.values():
        lst.sort(key=lambda r: _key(seed, "game", r["game_key"]))
    level_of = {p: next(iter(rs)) for p, rs in ranks.items() if p not in multi}
    players_by_level: dict[str, list[str]] = {
        lv: sorted((p for p, l in level_of.items() if l == lv), key=lambda p: _key(seed, "player", p)) for lv in LEVELS}

    def can_answer(p: str, n: int) -> bool:
        return any(len(games.get((p, c), [])) >= n for c in COLORS)

    eligible = {lv: sum(1 for p in players_by_level[lv] if can_answer(p, min(ns))) for lv in LEVELS}
    weights = ({lv: 1.0 for lv in LEVELS} if level_balance == "uniform" else {lv: float(eligible[lv]) for lv in LEVELS})
    per_n = n_questions // len(ns)

    shortfalls: list[dict[str, Any]] = []
    quotas: dict[tuple[int, str, str], int] = {}
    sw = sum(weights.values())
    if sw <= 0:
        # player_proportional 且沒有任何可出題玩家：無從分配，整批記缺額，不能變成「要求 0 題、出 0 題」。
        shortfalls.append({"reason": "沒有任何等級有可出題玩家", "quota": n_questions, "built": 0})
    else:
        # 餘數（例如十級等分不盡、某格奇數題要分黑白）優先給「到目前為止分得比應得少」的類別，
        # 所以跨 N、跨格累積後整體仍接近目標比例，而不是每次都由同一類別拿走餘數。
        lv_tot: Counter[str] = Counter()
        lv_due: dict[str, float] = defaultdict(float)
        c_tot: Counter[str] = Counter()
        for n in ns:
            for lv in LEVELS:
                lv_due[lv] += per_n * weights[lv] / sw
            # 「本輪整數部分加上去之後」仍落後應得最多者先拿餘數（不加整數部分會讓權重大的類別一直拿走餘數）。
            lv_q = apportion(per_n, weights, sorted(
                LEVELS, key=lambda lv: (lv_tot[lv] + int(per_n * weights[lv] / sw) - lv_due[lv],
                                        _key(seed, "level", n, lv))))
            for lv in LEVELS:
                lv_tot[lv] += lv_q[lv]
                c_q = apportion(lv_q[lv], {c: 1.0 for c in COLORS},
                                sorted(COLORS, key=lambda c: (c_tot[c], _key(seed, "color", n, lv, c))))
                for c in COLORS:
                    quotas[(n, lv, c)] = c_q[c]
                    c_tot[c] += c_q[c]

    got: Counter[tuple[int, str, str]] = Counter()
    built: list[dict[str, Any]] = []
    ns_desc = sorted(ns, reverse=True)
    for lv in LEVELS:
        # 格位依「輪流」排序：同一等級內各格（N × 執色）一輪各一題；每個等級的起始 N 依種子輪轉。
        # 配對（_match_slots）保證可行的配額都會填滿；真的不可行時，落空的是排在後面的格位，
        # 所以缺額分散到不同 N，不會整個 N 為 0。
        rot = int(_key(seed, "rotate", lv), 16) % len(ns_desc)
        cells = [(n, c) for n in ns_desc[rot:] + ns_desc[:rot]
                 for c in sorted(COLORS, key=lambda c, n=n: _key(seed, "color_order", n, lv, c))]
        slots = _round_robin_slots({(n, c): quotas.get((n, lv, c), 0) for n, c in cells}, cells)
        players = players_by_level[lv]
        budget = {(p, c): len(games.get((p, c), [])) for p in players for c in COLORS}
        owner = _match_slots(slots, players, budget, max_q)
        pointer: Counter[tuple[str, str]] = Counter()
        for i in sorted(owner):
            n, c = slots[i]
            p = owner[i]
            pick = games[(p, c)][pointer[(p, c)]:pointer[(p, c)] + n]
            pointer[(p, c)] += n
            got[(n, lv, c)] += 1
            built.append({"task": "R2", "num_games": n, "color": c, "games": [_ref(g, c) for g in pick],
                          "_answer": lv, "_cluster": p,
                          "_order": _key(seed, "question", *(g["game_key"] for g in pick))})
    for (n, lv, c), need in sorted(quotas.items(), key=lambda kv: (kv[0][0], RANK_TO_ID[kv[0][1]], kv[0][2])):
        if got[(n, lv, c)] < need:
            shortfalls.append({"num_games": n, "level": lv, "color": c, "quota": need, "built": got[(n, lv, c)]})

    questions, truth, clusters = _split_private(_assign_ids(built, lambda i: f"{id_prefix}r2_q_{i:05d}"))
    qs = QuestionSet("R2", questions, truth, clusters, {})
    key_of = {(r["source"], r["row"]): r["game_key"] for r in usable}
    checks: dict[str, Any] = _verify(questions, [], key_of, ns)
    checks["truth_is_player_level"] = all(truth[q] == level_of[clusters[q]] for q in truth)
    qs.manifest = _common_manifest(
        "R2", seed, {"n_questions": n_questions, "level_balance": level_balance, "max_questions_per_player": max_q,
                     "num_games": list(ns), "id_prefix": id_prefix}, n_input, usable, excluded, qs,
        n_questions, shortfalls, checks, ns)
    qs.manifest["eligible_players_by_level"] = {lv: eligible[lv] for lv in LEVELS}
    qs.manifest["quotas"] = {f"{n}|{lv}|{c}": quotas[(n, lv, c)] for (n, lv, c) in sorted(
        quotas, key=lambda k: (k[0], RANK_TO_ID[k[1]], k[2]))}
    qs.manifest["level_counts"] = {lv: sum(1 for a in truth.values() if a == lv) for lv in LEVELS}
    qs.manifest["color_counts"] = {c: sum(1 for q in questions if q["color"] == c) for c in COLORS}
    return qs


# --- R1 ---------------------------------------------------------------------

def build_r1_questions(records: Iterable[Mapping[str, Any]], *, n_pools: int, seed: int,
                       pool_size: int = R1_POOL_SIZE, candidate_games: int = R1_CANDIDATE_GAMES,
                       questions_per_pool: int | None = None, max_questions_per_player: int = 1,
                       num_games: Iterable[int] = OFFICIAL_NUM_GAMES,
                       id_prefix: str = QUESTION_ID_PREFIX) -> QuestionSet:
    """R1 本機題。``records`` 每列需有 ``source, row, game_id, player_id, color, game_key``；只用執黑列。

    候選資格：執黑不同棋局 ≥ ``candidate_games + max(num_games)``，保證任何題型都出得了題。
    每位候選依種子排序的前 ``candidate_games`` 盤為參考，其餘才可當查詢，兩者不重疊。
    每池題數預設等於池大小（官方 400 題對 400 位候選），依 N 等分。
    """
    seed = _check_int("seed", seed, 0)
    ns = _check_num_games(num_games)
    _check_int("n_pools", n_pools, 1)
    _check_int("pool_size", pool_size, 1)
    _check_int("candidate_games", candidate_games, 1)
    max_q = _check_int("max_questions_per_player", max_questions_per_player, 1)
    qpp = pool_size if questions_per_pool is None else _check_int("questions_per_pool", questions_per_pool, 1)
    if qpp % len(ns):
        raise QuestionError(f"questions_per_pool={qpp} 必須是題型數 {len(ns)} 的倍數（官方各 N 題數相等）")
    if qpp > pool_size * max_q:
        raise QuestionError(f"questions_per_pool={qpp} 超過 pool_size × max_questions_per_player＝{pool_size * max_q}")

    usable, excluded, n_input = _prepare(records, task="r1")
    games: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in usable:
        games[r["player_id"]].append(r)
    for lst in games.values():
        lst.sort(key=lambda r: _key(seed, "game", r["game_key"]))
    need_games = candidate_games + max(ns)
    eligible = sorted((p for p, lst in games.items() if len(lst) >= need_games), key=lambda p: _key(seed, "player", p))
    pools_built = min(n_pools, len(eligible) // pool_size)
    shortfalls: list[dict[str, Any]] = []
    if pools_built < n_pools:
        shortfalls.append({"reason": f"執黑 ≥ {need_games} 盤的玩家只有 {len(eligible)} 位，不足 {n_pools} 個 {pool_size} 人池",
                           "pools_requested": n_pools, "pools_built": pools_built})

    built_all: list[dict[str, Any]] = []
    candidates: list[dict[str, Any]] = []
    per_n = qpp // len(ns)
    for k in range(pools_built):
        pool_id = f"pool_{k}"
        members = eligible[k * pool_size:(k + 1) * pool_size]
        pointer: dict[str, int] = {}
        for p in members:
            candidates.append({"pool_id": pool_id, "player_id": p,
                               "games": [_ref(g, R1_COLOR) for g in games[p][:candidate_games]]})
            pointer[p] = candidate_games
        order = sorted(members, key=lambda p: _key(seed, "answer", pool_id, p))
        got: Counter[int] = Counter()
        built: list[dict[str, Any]] = []
        ns_desc = sorted(ns, reverse=True)
        rot = int(_key(seed, "rotate", pool_id), 16) % len(ns_desc)
        cells = [(n, R1_COLOR) for n in ns_desc[rot:] + ns_desc[:rot]]
        # 同 R2：輪流排序的格位＋配對；每位候選的可用查詢局數＝執黑局數扣掉參考局數。
        slots = _round_robin_slots({cell: per_n for cell in cells}, cells)
        owner = _match_slots(slots, order, {(p, R1_COLOR): len(games[p]) - candidate_games for p in members}, max_q)
        for i in sorted(owner):
            n, _ = slots[i]
            p = owner[i]
            pick = games[p][pointer[p]:pointer[p] + n]
            pointer[p] += n
            got[n] += 1
            built.append({"task": "R1", "pool_id": pool_id, "num_games": n, "color": R1_COLOR,
                          "games": [_ref(g, R1_COLOR) for g in pick], "_answer": p, "_cluster": p,
                          "_order": _key(seed, "question", *(g["game_key"] for g in pick))})
        for n in ns:
            if got[n] < per_n:
                shortfalls.append({"pool_id": pool_id, "num_games": n, "quota": per_n, "built": got[n]})
        built_all += _assign_ids(built, lambda i, pid=pool_id: f"{id_prefix}r1_{pid}_q_{i:05d}")

    questions, truth, clusters = _split_private(built_all)
    qs = QuestionSet("R1", questions, truth, clusters, {}, candidates)
    key_of = {(r["source"], r["row"]): r["game_key"] for r in usable}
    checks: dict[str, Any] = _verify(questions, candidates, key_of, ns)
    pool_members: dict[str, set[str]] = defaultdict(set)
    for c in candidates:
        pool_members[c["pool_id"]].add(c["player_id"])
    pool_of_q = {q["question_id"]: q["pool_id"] for q in questions}
    checks["answer_in_own_pool"] = all(truth[q] in pool_members[pool_of_q[q]] for q in truth)
    checks["pools_player_disjoint"] = (sum(len(v) for v in pool_members.values())
                                       == len(set().union(*pool_members.values())))
    checks["all_black"] = all(g["color"] == R1_COLOR for x in questions + candidates for g in x["games"])
    qs.manifest = _common_manifest(
        "R1", seed, {"n_pools": n_pools, "pool_size": pool_size, "candidate_games": candidate_games,
                     "questions_per_pool": qpp, "max_questions_per_player": max_q, "num_games": list(ns),
                     "id_prefix": id_prefix}, n_input, usable, excluded, qs, n_pools * qpp, shortfalls, checks, ns)
    qs.manifest.update(eligible_players=len(eligible), min_black_games_for_candidate=need_games,
                       pools_built=pools_built, candidates=len(candidates))
    # 候選池大小、每人參考盤數、每池題數都會改變題目難度（例如 20 人池遠比 400 人池容易）；
    # 非官方時明寫，避免把小池的分數拿去和官方形狀比較（W1-D05-04 實跑發現只記在 parameters 不夠醒目）。
    off = {k: v for k, v in (("pool_size", pool_size), ("candidate_games", candidate_games), ("questions_per_pool", qpp))
           if v != {"pool_size": R1_POOL_SIZE, "candidate_games": R1_CANDIDATE_GAMES, "questions_per_pool": R1_POOL_SIZE}[k]}
    qs.manifest["r1_shape_is_official"] = not off
    if off:
        qs.manifest["warnings"].append(
            f"R1 池形狀不是官方（池 {R1_POOL_SIZE} 人、每人 {R1_CANDIDATE_GAMES} 盤參考、每池 {R1_POOL_SIZE} 題）：{off}；"
            "分數不可與官方形狀的結果比較")
    return qs


# --- 官方格式（給預測端） ---------------------------------------------------

def official_question_columns(qs: QuestionSet) -> list[str]:
    """官方題目檔欄位：``question_id, num_games, sgf_1…sgf_K, color_1…color_K``，``K = max(20, 最大題型)``。

    只依題型參數決定、與實際出了幾題無關——一題都沒出（全部缺額）時，輸出檔仍是同一個官方 Schema。
    """
    k = max([OFFICIAL_MAX_GAMES] + list(qs.manifest.get("parameters", {}).get("num_games", []))
            + [q["num_games"] for q in qs.questions])
    return (["question_id", "num_games"] + [f"sgf_{i}" for i in range(1, k + 1)]
            + [f"color_{i}" for i in range(1, k + 1)])


def official_question_rows(qs: QuestionSet, sgf_of: Callable[[str, int], str],
                           pool_id: str | None = None) -> list[dict[str, Any]]:
    """題目轉成官方題目檔的列（欄位見 ``official_question_columns``；不足補空字串）。``sgf_of(source, row)`` 回傳棋譜原文。

    **不含答案、出題玩家或來源檔名**：預測端只能看這裡的欄位。R1 以 ``pool_id`` 只取該池的題目（官方一個題目檔對一個候選庫）。
    """
    k = (len(official_question_columns(qs)) - 2) // 2
    rows = []
    for q in qs.questions:
        if pool_id is not None and q.get("pool_id") != pool_id:
            continue
        row: dict[str, Any] = {"question_id": q["question_id"], "num_games": q["num_games"]}
        for i in range(1, k + 1):
            g = q["games"][i - 1] if i <= len(q["games"]) else None
            row[f"sgf_{i}"] = sgf_of(g["source"], g["row"]) if g else ""
        for i in range(1, k + 1):
            g = q["games"][i - 1] if i <= len(q["games"]) else None
            row[f"color_{i}"] = g["color"] if g else ""
        rows.append(row)
    return rows


def official_candidate_rows(qs: QuestionSet, sgf_of: Callable[[str, int], str], pool_id: str,
                            seed: int) -> list[dict[str, Any]]:
    """R1 某一池的候選庫，轉成官方候選檔的列：``game_id, player_id, sgf_content, color``。

    ``game_id`` 換成不透明的本機 ID（``loc_g_`` + 雜湊），不沿用官方 ``game_id``（它只在單一等級檔內唯一）。
    """
    rows = []
    for c in qs.candidates:
        if c["pool_id"] != pool_id:
            continue
        for g in c["games"]:
            rows.append({"game_id": "loc_g_" + _key(seed, "candidate_game", g["source"], g["row"])[:16],
                         "player_id": c["player_id"], "sgf_content": sgf_of(g["source"], g["row"]),
                         "color": g["color"]})
    return rows
