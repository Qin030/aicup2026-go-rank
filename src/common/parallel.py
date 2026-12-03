"""共用平行計算（W1-D06-01）。R1、R2、Joint 共用唯一一份。

``parallel_map(fn, items)`` 與 ``[fn(x) for x in items]`` **結果與順序完全相同**，只是分到多個程序計算——
特徵、訓練資料與分數都不會因 ``workers`` 不同而改變，所以 ``workers`` 不屬於實驗設定（不進 resolved_config）。

* ``fn`` 必須是模組頂層函式（可 pickle）；錯誤隔離由 ``fn`` 自己負責（例如解析失敗回 None）。
  ``fn`` 拋出的例外會原樣傳回呼叫端，不會被吞掉。
* 程序以 ``forkserver`` 建立：主程序可能已載入 torch／CUDA 或有其他執行緒，直接 fork 有死結風險。
* ``workers <= 1`` 或項目太少時直接在本程序計算（測試與小樣本不必付啟動成本）。
"""

from __future__ import annotations

import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor
from typing import Callable, Iterable, TypeVar

T = TypeVar("T")
R = TypeVar("R")

# 每個程序至少分到這麼多項才值得開程序（程序啟動與傳輸成本約數百毫秒）。
MIN_ITEMS_PER_WORKER = 64
# 預設最多用幾個程序：本機 WSL 24 個邏輯核心，留一些給系統與 GPU 餵資料。
DEFAULT_MAX_WORKERS = 16


def default_workers() -> int:
    """可用 CPU 數（受 affinity 限制）與 ``DEFAULT_MAX_WORKERS`` 取小者。"""
    try:
        n = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        n = os.cpu_count() or 1
    return max(1, min(n, DEFAULT_MAX_WORKERS))


def resolve_workers(workers: int | None) -> int:
    """``None`` 或 ``0`` 表示自動；負數不合法。"""
    if workers is None or workers == 0:
        return default_workers()
    if isinstance(workers, bool) or not isinstance(workers, int) or workers < 0:
        raise ValueError(f"workers 必須是 ≥ 0 的整數（0 = 自動），收到 {workers!r}")
    return workers


def parallel_map(fn: Callable[[T], R], items: Iterable[T], *, workers: int | None = None,
                 chunksize: int | None = None) -> list[R]:
    """保序的多程序 map；回傳 list，順序與 ``items`` 相同。"""
    seq = list(items)
    n = resolve_workers(workers)
    n = min(n, len(seq) // MIN_ITEMS_PER_WORKER)
    if n <= 1:
        return [fn(x) for x in seq]
    if chunksize is None:
        chunksize = max(1, len(seq) // (n * 8))
    ctx = mp.get_context("forkserver")
    mod = getattr(fn, "__module__", None)
    if mod and mod not in ("__main__", "builtins"):
        # forkserver 第一次啟動時預先載入 fn 所在模組（例如含 torch 的範本），子程序從它 fork，不必各自重新匯入。
        # 已啟動的 forkserver 不受影響（子程序遇到未載入的模組才自行匯入，結果不變，只是較慢）。
        ctx.set_forkserver_preload(["__main__", mod])
    with ProcessPoolExecutor(max_workers=n, mp_context=ctx) as ex:
        return list(ex.map(fn, seq, chunksize=chunksize))
