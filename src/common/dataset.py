"""共用 Dataset：特徵快取與逐局特徵表（PROJECT_PLAN.md §2.4、§3.4、§7）。R1、R2、Joint 共用唯一一份。

* **快取以 ``feature_set_hash`` 分庫**：``<root>/<hash 前 16 碼>/features.sqlite``。任何 Feature Card
  改版、或特徵集合增減，雜湊就變，自然落到新庫，**舊值不會被沿用**（§2.4）。庫內 Meta 存完整雜湊，
  開啟時逐欄比對，前綴碰撞或被改過都拒絕。
* **鍵是內容雜湊**：``sha256(版本|棋色|SGF 原文)``，與 ``game_id`` 無關；同一盤棋換檔名或重複出現都會命中。
  **快取不存棋譜原文**（§5.5），只存雜湊與數值。
* **錯誤隔離**：解析失敗也快取（``error_kind``），不重算也不中斷整批；非法棋色、缺 SGF 記在該列，不拋例外。
* **NaN 保真**：未定義就是 NaN（見 ``features``），存取後仍是 NaN，不會變 0 或 None。
* **可重播**：``build_feature_table`` 依輸入順序輸出，同一批輸入兩次結果相同；報表含命中數與錯誤分布。
* **平行**：未命中的項目（同內容只算一次）以 ``parallel_map`` 計算後寫入；``workers`` 只影響速度，不影響數值與順序。
  全量預建快取用 ``fill_cache``（分批、不回傳逐列表，記憶體有上限），CLI 見 ``tools/feature_cache_manager.py``。

本模組不讀 CSV（見 ``tools/dataset_audit.py``），也不決定切分或特徵有效性。
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sqlite3
from contextlib import contextmanager
from dataclasses import dataclass, field
from itertools import islice
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping

from src.common import features as F
from src.common.parallel import parallel_map
from src.common.schema import COLORS

CACHE_VERSION = "feature_cache.v1"
DB_NAME = "features.sqlite"
STORE_PREFIX_LEN = 16

# 表中每列固定帶的識別欄位（不含 sgf_content）。
ID_COLUMNS: tuple[str, ...] = ("player_id", "game_id", "rank", "color")

ERR_ILLEGAL_COLOR = "illegal_color"
ERR_MISSING_SGF = "missing_sgf"


class FeatureCacheError(RuntimeError):
    """快取 Meta 不符、內容損壞或用法錯誤。"""


@dataclass(frozen=True)
class CacheResult:
    features: dict[str, float] | None
    error_kind: str | None
    hit: bool


def content_key(sgf_text: str, target_color: str) -> str:
    """快取鍵。棋色先正規化（``B``／``b`` 同鍵）；SGF 以原文位元組計，不做任何改寫。"""
    color = F.normalize_color(target_color)
    h = hashlib.sha256(f"{CACHE_VERSION}|{color}|".encode())
    h.update(sgf_text.encode("utf-8", errors="surrogatepass"))
    return h.hexdigest()


def store_dir(root: str | os.PathLike[str], feature_set_hash: str) -> Path:
    return Path(root) / feature_set_hash[:STORE_PREFIX_LEN]


class FeatureCache:
    """單一特徵集合的快取。``with FeatureCache(...) as c:`` 用完即關閉連線。

    ``feature_ids`` 為 None 時用全部特徵；順序不影響雜湊，也不影響存取。
    """

    def __init__(self, root: str | os.PathLike[str], feature_ids: Iterable[str] | None = None):
        ids = F._resolve(feature_ids)  # 驗證未知或重複的 feature_id
        self.feature_ids: tuple[str, ...] = tuple(sorted(ids))
        self.feature_set_hash = F.feature_set_hash(ids)
        self.dir = store_dir(root, self.feature_set_hash)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.path = self.dir / DB_NAME
        # 自行管理交易（autocommit + 明確 BEGIN），建庫與批次寫入才能用 BEGIN IMMEDIATE 序列化。
        self._conn = sqlite3.connect(self.path, timeout=30, isolation_level=None)
        self._in_tx = False
        self.hits = 0
        self.misses = 0
        try:
            self._init_schema()
        except BaseException:
            self._conn.close()
            raise

    # --- Meta ---

    def _expected_meta(self) -> dict[str, str]:
        return {"cache_version": CACHE_VERSION, "feature_api_version": F.FEATURE_API_VERSION,
                "feature_set_hash": self.feature_set_hash,
                "feature_ids": json.dumps(list(self.feature_ids))}

    def _init_schema(self) -> None:
        """只有「全新的空庫」才寫 Meta；既有庫缺 Meta 或不符一律拒絕，**不自動補寫**。

        BEGIN IMMEDIATE 讓多程序同時建庫時排隊：先到者建表寫 Meta，後到者看到完整 Meta 再比對。
        """
        c = self._conn
        expected = self._expected_meta()
        c.execute("BEGIN IMMEDIATE")
        try:
            tables = {r[0] for r in c.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
            if not tables:
                c.execute("CREATE TABLE meta (k TEXT PRIMARY KEY, v TEXT NOT NULL)")
                c.execute("CREATE TABLE entries (key TEXT PRIMARY KEY, features TEXT, error_kind TEXT, "
                          "CHECK ((features IS NULL) <> (error_kind IS NULL)))")
                c.executemany("INSERT INTO meta (k, v) VALUES (?, ?)", expected.items())
                c.execute("COMMIT")
                return
            c.execute("COMMIT")
        except BaseException:
            c.execute("ROLLBACK")
            raise
        if tables != {"meta", "entries"}:
            raise FeatureCacheError(f"{self.path} 的資料表 {sorted(tables)} 不完整或有多餘，拒絕沿用")
        stored = dict(c.execute("SELECT k, v FROM meta").fetchall())
        diff = {k: (stored.get(k), v) for k, v in expected.items() if stored.get(k) != v}
        extra = sorted(set(stored) - set(expected))
        if diff or extra:
            raise FeatureCacheError(f"{self.path} 的 Meta 與目前特徵集合不符，拒絕沿用：{diff or extra}")

    # --- 生命週期 ---

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> FeatureCache:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    @contextmanager
    def transaction(self) -> Iterator[None]:
        """大量寫入時包起來，最後一次 commit；例外時回滾，這批新值全不寫入。"""
        if self._in_tx:
            raise FeatureCacheError("不支援巢狀 transaction")
        self._in_tx = True
        try:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                yield
            except BaseException:
                self._conn.execute("ROLLBACK")
                raise
            self._conn.execute("COMMIT")
        finally:
            self._in_tx = False

    # --- 存取 ---

    def _decode(self, key: str, features: str | None, error_kind: str | None) -> CacheResult:
        if features is None:
            return CacheResult(None, error_kind, True)
        try:
            vals = json.loads(features)
        except json.JSONDecodeError as exc:
            raise FeatureCacheError(f"快取項目 {key[:12]} 無法解析：{exc}") from exc
        if not isinstance(vals, dict) or set(vals) != set(self.feature_ids):
            raise FeatureCacheError(f"快取項目 {key[:12]} 的特徵欄位與 Meta 不符")
        return CacheResult({f: float(vals[f]) for f in self.feature_ids}, None, True)

    def lookup(self, key: str) -> CacheResult | None:
        row = self._conn.execute("SELECT features, error_kind FROM entries WHERE key = ?", (key,)).fetchone()
        return None if row is None else self._decode(key, *row)

    def put(self, key: str, feats: dict[str, float] | None, err: str | None) -> CacheResult:
        """寫入一筆計算結果（``compute_entry`` 的輸出）。已存在就不覆寫（同內容的計算結果相同）。"""
        payload = json.dumps(feats, sort_keys=True, allow_nan=True) if feats is not None else None
        # 交易外為 autocommit：單筆即落盤；交易內等 transaction() 一次 COMMIT。
        self._conn.execute("INSERT OR IGNORE INTO entries (key, features, error_kind) VALUES (?, ?, ?)",
                           (key, payload, None if feats is not None else err))
        return CacheResult(feats, None if feats is not None else err, False)

    def get(self, sgf_text: str, target_color: str) -> CacheResult | None:
        return self.lookup(content_key(sgf_text, target_color))

    def get_or_compute(self, sgf_text: str, target_color: str) -> CacheResult:
        """命中就回快取值；否則計算並寫入。棋色不合法時拋 ValueError（不快取）。"""
        key = content_key(sgf_text, target_color)
        hit = self.lookup(key)
        if hit is not None:
            self.hits += 1
            return hit
        res = self.put(key, *compute_entry((sgf_text, target_color, self.feature_ids)))
        self.misses += 1
        return res

    def __len__(self) -> int:
        return self._conn.execute("SELECT COUNT(*) FROM entries").fetchone()[0]


def compute_entry(job: tuple[str, str, tuple[str, ...]]) -> tuple[dict[str, float] | None, str | None]:
    """一筆特徵 ``(sgf, 棋色, feature_ids)`` → ``(特徵或 None, 錯誤種類或 None)``。模組頂層函式，供 ``parallel_map`` 使用。"""
    sgf_text, color, feature_ids = job
    feats, err = F.features_from_sgf(sgf_text, color, feature_ids)
    if feats is None:
        return None, err or "unknown"
    return {f: float(feats[f]) for f in feature_ids}, None


def stale_stores(root: str | os.PathLike[str], feature_ids: Iterable[str] | None = None) -> list[Path]:
    """列出 ``root`` 下不屬於目前特徵集合的庫（供人工清理）。**本函式不刪任何東西。**"""
    current = store_dir(root, F.feature_set_hash(feature_ids))
    r = Path(root)
    if not r.is_dir():
        return []
    return sorted(p for p in r.iterdir() if p.is_dir() and (p / DB_NAME).exists() and p != current)


# --- 特徵表 -----------------------------------------------------------------

@dataclass
class TableReport:
    feature_set_hash: str
    feature_ids: list[str]
    n_rows: int = 0
    n_ok: int = 0
    cache_hits: int = 0
    cache_misses: int = 0
    errors: dict[str, int] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {"cache_version": CACHE_VERSION, "feature_set_hash": self.feature_set_hash,
                "feature_ids": self.feature_ids, "n_rows": self.n_rows, "n_ok": self.n_ok,
                "coverage": self.n_ok / self.n_rows if self.n_rows else math.nan,
                "cache_hits": self.cache_hits, "cache_misses": self.cache_misses,
                "errors": dict(sorted(self.errors.items()))}


def _prepare(rec: Mapping[str, Any]) -> tuple[dict[str, Any], str | None, str | None, str, str]:
    """(識別欄位, 輸入錯誤, 內容鍵, SGF, 棋色)。輸入錯誤時內容鍵為 None。"""
    row: dict[str, Any] = {c: rec.get(c) for c in ID_COLUMNS}
    raw_color = rec.get("color")
    color = raw_color.strip() if isinstance(raw_color, str) else ""
    sgf = rec.get("sgf_content")
    if color not in COLORS:
        return row, ERR_ILLEGAL_COLOR, None, "", color
    if not isinstance(sgf, str) or not sgf.strip():
        return row, ERR_MISSING_SGF, None, "", color
    return row, None, content_key(sgf, color), sgf, color


def _resolve_batch(prepared: list[tuple[dict[str, Any], str | None, str | None, str, str]], cache: FeatureCache,
                   workers: int | None) -> tuple[dict[str, CacheResult], set[str]]:
    """這批用到的內容鍵 → 結果。快取沒有的（同內容只算一次）平行計算後在一個交易內寫入。回傳 (結果, 本次新算的鍵)。"""
    todo: dict[str, tuple[str, str]] = {}
    found: dict[str, CacheResult] = {}
    for _, err, key, sgf, color in prepared:
        if err is None and key not in found and key not in todo:
            hit = cache.lookup(key)
            if hit is not None:
                found[key] = hit
            else:
                todo[key] = (sgf, color)
    computed = parallel_map(compute_entry, [(s, c, cache.feature_ids) for s, c in todo.values()], workers=workers)
    with cache.transaction():
        for key, (feats, err) in zip(todo, computed):
            found[key] = cache.put(key, feats, err)
    return found, set(todo)


def _tally(report: TableReport, cache: FeatureCache, err: str | None, key: str | None,
           found: dict[str, CacheResult], fresh: set[str], counted: set[str]) -> CacheResult | None:
    """命中／未命中計數與舊版逐筆 ``get_or_compute`` 相同：本次新算的鍵第一次出現算未命中，其餘算命中。"""
    report.n_rows += 1
    res = None
    if err is None:
        res = found[key]
        if key in fresh and key not in counted:
            counted.add(key)
            report.cache_misses += 1
            cache.misses += 1
        else:
            report.cache_hits += 1
            cache.hits += 1
        err = res.error_kind if res.features is None else None
    if err is None:
        report.n_ok += 1
    else:
        report.errors[err] = report.errors.get(err, 0) + 1
    return res


def build_feature_table(records: Iterable[Mapping[str, Any]], cache: FeatureCache, *, workers: int | None = 1
                        ) -> tuple[list[dict[str, Any]], TableReport]:
    """逐局特徵表。每筆輸入產生一列（順序不變），失敗列的特徵為 NaN 並帶 ``error_kind``。

    ``records`` 需有 ``sgf_content`` 與 ``color``；``player_id``／``game_id``／``rank`` 有就照抄，
    沒有就是 None。輸出**不含** ``sgf_content``。``workers`` 只影響速度（見 ``src.common.parallel``）。
    輸入有誤（例如某列不是 dict）時在寫入任何快取前就拋出。
    """
    report = TableReport(cache.feature_set_hash, list(cache.feature_ids))
    prepared = [_prepare(rec) for rec in records]
    found, fresh = _resolve_batch(prepared, cache, workers)
    nan_feats = {f: math.nan for f in cache.feature_ids}
    rows: list[dict[str, Any]] = []
    counted: set[str] = set()
    for row, err, key, _, _ in prepared:
        res = _tally(report, cache, err, key, found, fresh, counted)
        feats = res.features if res is not None and res.features is not None else nan_feats
        row.update(feats)
        row["error_kind"] = err if res is None else res.error_kind
        rows.append(row)
    return rows, report


def fill_cache(records: Iterable[Mapping[str, Any]], cache: FeatureCache, *, workers: int | None = 1,
               chunk_size: int = 20000) -> TableReport:
    """只預建快取、不回傳逐列表（全量資料用）。每 ``chunk_size`` 筆一個交易；中途失敗時已完成的批次保留
    （快取值與重算結果相同，不影響正確性），重跑會從命中處接續。"""
    if chunk_size < 1:
        raise ValueError("chunk_size 必須 ≥ 1")
    report = TableReport(cache.feature_set_hash, list(cache.feature_ids))
    it = iter(records)
    while True:
        batch = [_prepare(rec) for rec in islice(it, chunk_size)]
        if not batch:
            return report
        found, fresh = _resolve_batch(batch, cache, workers)
        counted: set[str] = set()
        for _, err, key, _, _ in batch:
            _tally(report, cache, err, key, found, fresh, counted)
