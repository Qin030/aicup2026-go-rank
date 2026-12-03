"""共用 Checkpoint：Best／Last／Resume 與 Hash（PROJECT_PLAN.md §4.2、§7）。R1、R2、Joint 共用唯一一份。

一個模型資料夾（``exp/<task>/models/<model_id>/``）最多三個檔：

* ``last.ckpt``：可續跑狀態（Model、Optimizer、Scheduler、RNG、呼叫端自訂的 ``extra``）。每次存檔覆寫。
* ``best.ckpt``：**只**在「固定完整 Validation 的正式分數」改善時寫入（§4.2）。
  Preview、失敗評估、NaN／Inf 分數一律不更新 Best，也不被當成 0 分。
* ``checkpoint_manifest.json``：兩檔的 SHA-256、位元組數、Epoch／Step、分數與指標版本。

紀律：

* **不建空檔**：還沒存過就沒有 Manifest；沒有合法評估就沒有 ``best.ckpt``（§7：不強行產生不適用檔案）。
* **同一把尺**：Manifest 固定 ``metric_name``／``metric_version``／``higher_is_better``／``min_delta``。
  以不同設定開啟既有資料夾即拒絕（版本漂移），不默默比較不同尺度的分數。
* **讀檔先驗 Hash**：與 Manifest 不符就拒絕，不載入被竄改或寫到一半的檔案。
* **兩段式提交**：新內容先寫成 ``<name>.staged``，再原子改寫 Manifest（提交點），最後才換上正式檔名。
  任何一步中斷，下次開啟都能還原成「舊版完整」或「新版完整」其中之一（見 ``_recover``），
  不會出現 Manifest 與檔案 Hash 對不上而無檔可續跑。
* **安全載入**：``torch.load(weights_only=True)``；RNG 狀態轉成純 Python／Tensor 型別存放。

本模組不決定何時存檔或 Early Stop 規則（那是 Trainer／Epoch Monitor 的職責），也不寫事件紀錄；
呼叫端拿回傳值寫 Activity。
"""

from __future__ import annotations

import errno
import hashlib
import json
import math
import os
import random
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from src.common.event_store import utc_now

CHECKPOINT_VERSION = "checkpoint.v1"

LAST_NAME = "last.ckpt"
BEST_NAME = "best.ckpt"
MANIFEST_NAME = "checkpoint_manifest.json"
STAGED_SUFFIX = ".staged"

# 只有這種評估能決定 Best（§4.2）。其他（preview 等）一律只供診斷。
FULL_VALIDATION = "full_validation"

# 開啟既有資料夾時必須一致的設定。
_FIXED_KEYS = ("model_id", "metric_name", "metric_version", "higher_is_better", "min_delta")


class CheckpointError(RuntimeError):
    """Checkpoint 缺檔、Hash 不符、設定漂移或內容不合法。"""


@dataclass(frozen=True)
class BestDecision:
    updated: bool
    reason: str
    previous_score: float | None
    score: float | None


@dataclass(frozen=True)
class ResumeState:
    epoch: int
    step: int
    extra: dict[str, Any]
    sha256: str
    rng_restored: bool


# --- 小工具 -----------------------------------------------------------------

def sha256_file(path: str | os.PathLike[str]) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic_write_bytes(path: Path, write) -> None:
    """在同目錄寫暫存檔、fsync 後 ``os.replace``，再 fsync 目錄讓 rename 落盤。``write(f)`` 負責寫入內容。

    目錄 fsync 不可省：否則斷電後可能「新 Manifest 在、staged 檔的 rename 不在」，兩段式提交失去意義。
    """
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            write(f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
        _fsync_dir(path.parent)
    except BaseException:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass
        raise


def _fsync_dir(path: Path) -> None:
    """讓 rename 本身落盤。

    只略過「平台／檔案系統不支援目錄 fsync」（Windows、回 EINVAL／ENOTSUP 者）；
    EIO 等真正的儲存錯誤照拋，否則兩段式提交的落盤順序就不再成立。
    """
    if os.name == "nt":
        return
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    except OSError as exc:
        if exc.errno not in _DIR_FSYNC_UNSUPPORTED:
            raise
    finally:
        os.close(fd)


_DIR_FSYNC_UNSUPPORTED = {errno.EINVAL, errno.ENOTSUP, errno.EOPNOTSUPP}


def _promote(staged: Path, final: Path) -> None:
    """提交後把 staged 換上正式檔名。獨立成函式以便測試模擬此步中斷。"""
    os.replace(staged, final)
    _fsync_dir(final.parent)


def capture_rng_state() -> dict[str, Any]:
    """Python、NumPy、Torch CPU／CUDA 的 RNG 狀態，只含 ``weights_only`` 可載入的型別。"""
    py_version, py_internal, py_gauss = random.getstate()
    np_name, np_keys, np_pos, np_has_gauss, np_gauss = np.random.get_state(legacy=True)
    return {
        "python": [py_version, list(py_internal), py_gauss],
        "numpy": {"name": np_name, "keys": torch.from_numpy(np_keys.astype(np.int64)),
                  "pos": int(np_pos), "has_gauss": int(np_has_gauss), "cached_gaussian": float(np_gauss)},
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
    }


def restore_rng_state(state: dict[str, Any]) -> bool:
    """還原 RNG。CUDA 裝置數與存檔時不同則不還原 CUDA，回傳 False（CPU 部分仍還原）。

    RNG Tensor 一律先移回 CPU：以 ``map_location="cuda"`` 載入時它們也會被搬上 GPU，
    而 ``Tensor.numpy()``、``torch.set_rng_state`` 都只接受 CPU Tensor。
    """
    version, internal, gauss = state["python"]
    random.setstate((version, tuple(internal), gauss))
    n = state["numpy"]
    np.random.set_state((n["name"], n["keys"].cpu().numpy().astype(np.uint32), n["pos"],
                         n["has_gauss"], n["cached_gaussian"]))
    torch.set_rng_state(state["torch_cpu"].cpu())
    cuda_states = [t.cpu() for t in (state.get("torch_cuda") or [])]
    if not torch.cuda.is_available():
        return not cuda_states
    if len(cuda_states) != torch.cuda.device_count():
        return False
    torch.cuda.set_rng_state_all(cuda_states)
    return True


def _finite_float(x: Any) -> float | None:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


# --- 主體 -------------------------------------------------------------------

class CheckpointManager:
    """單一模型資料夾的 Best／Last 管理。

    ``metric_name``／``metric_version`` 指正式分數（R1 Top-5 加權、R2 級距加權，§0），
    不是 Loss。``min_delta`` 須在訓練前固定（§4.2），改善必須嚴格超過 ``best ± min_delta``。

    單一 Writer：同一資料夾同時間只能有一個 manager 存檔（與事件紀錄同原則，§2.3）；
    Manifest 只在建構時讀入，其他程序的寫入不會被看見。
    """

    def __init__(self, model_dir: str | os.PathLike[str], *, model_id: str, metric_name: str,
                 metric_version: str, higher_is_better: bool = True, min_delta: float = 0.0):
        if not model_id or not metric_name or not metric_version:
            raise CheckpointError("model_id、metric_name、metric_version 不可為空")
        md = _finite_float(min_delta)
        if md is None or md < 0:
            raise CheckpointError(f"min_delta 必須是有限且 ≥ 0 的數：{min_delta!r}")
        self.dir = Path(model_dir)
        self.config = {"model_id": model_id, "metric_name": metric_name,
                       "metric_version": metric_version, "higher_is_better": bool(higher_is_better),
                       "min_delta": md}
        self._manifest = self._load_manifest()
        if self._manifest is not None:
            drift = {k: (self._manifest.get(k), self.config[k]) for k in _FIXED_KEYS
                     if self._manifest.get(k) != self.config[k]}
            if drift:
                raise CheckpointError(f"既有 Manifest 與本次設定不一致（版本漂移，拒絕沿用）：{drift}")
        self._recover()   # 確認是同一把尺之後才動磁碟

    # --- Manifest ---

    @property
    def manifest_path(self) -> Path:
        return self.dir / MANIFEST_NAME

    def _load_manifest(self) -> dict[str, Any] | None:
        if not self.manifest_path.exists():
            for name in (LAST_NAME, BEST_NAME):
                if (self.dir / name).exists():
                    raise CheckpointError(f"{self.dir / name} 存在但缺 {MANIFEST_NAME}，無法驗證 Hash")
            return None
        try:
            data = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise CheckpointError(f"Manifest 無法讀取：{exc}") from exc
        if not isinstance(data, dict) or not isinstance(data.get("files"), dict):
            raise CheckpointError("Manifest 格式不合法（需為含 files 的物件）")
        if data.get("checkpoint_version") != CHECKPOINT_VERSION:
            raise CheckpointError(f"不支援的 checkpoint_version：{data.get('checkpoint_version')!r}")
        return data

    def _recover(self) -> None:
        """收拾上次中斷的存檔（兩段式提交的還原端）。

        * staged 的 Hash 等於 Manifest、正式檔不等於 → 已提交但未換名：補完換名（前滾）。
        * 正式檔等於 Manifest → staged 是未提交的殘留：刪除（回滾）。
        * Manifest 沒有該種類 → 從未提交過：刪除 staged。
        * 兩者都對不上 → 不動，交給 ``load`` 以 Hash 不符拒絕。
        """
        files = (self._manifest or {}).get("files", {})
        for kind, name in (("last", LAST_NAME), ("best", BEST_NAME)):
            final = self.dir / name
            staged = self.dir / (name + STAGED_SUFFIX)
            if not staged.exists():
                continue
            entry = files.get(kind)
            if entry is None:
                staged.unlink()
                continue
            final_ok = final.exists() and sha256_file(final) == entry["sha256"]
            if final_ok:
                staged.unlink()
            elif sha256_file(staged) == entry["sha256"]:
                # 覆蓋舊正式檔之前，先確保「指向新版的 Manifest」這次 rename 已落盤；
                # 失敗就拋出、兩個檔都留著，下次再還原。
                _fsync_dir(self.dir)
                _promote(staged, final)

    def manifest(self) -> dict[str, Any] | None:
        """目前 Manifest 的副本；尚未存檔時為 None。"""
        return json.loads(json.dumps(self._manifest)) if self._manifest is not None else None

    def _write_manifest(self) -> None:
        payload = json.dumps(self._manifest, ensure_ascii=False, indent=2, sort_keys=True).encode("utf-8")
        _atomic_write_bytes(self.manifest_path, lambda f: f.write(payload))

    def _ensure_manifest(self) -> dict[str, Any]:
        if self._manifest is None:
            self._manifest = {"checkpoint_version": CHECKPOINT_VERSION, **self.config,
                              "torch_version": torch.__version__, "created_at": utc_now(),
                              "files": {}}
        return self._manifest

    # --- 存檔 ---

    def _save(self, name: str, kind: str, *, model: torch.nn.Module, optimizer, scheduler,
              epoch: int, step: int, extra: dict[str, Any] | None, score: float | None) -> dict[str, Any]:
        if int(epoch) < 0 or int(step) < 0:
            raise CheckpointError(f"epoch／step 不可為負：{epoch}, {step}")
        self.dir.mkdir(parents=True, exist_ok=True)
        # 上次存檔若已提交但未換名，staged 是唯一符合 Manifest 的檔；先前滾，免得被這次覆寫。
        self._recover()
        saved_at = utc_now()
        payload = {
            "checkpoint_version": CHECKPOINT_VERSION, "kind": kind,
            "model_id": self.config["model_id"], "epoch": int(epoch), "step": int(step),
            "saved_at": saved_at, "score": score,
            "metric_name": self.config["metric_name"], "metric_version": self.config["metric_version"],
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict() if optimizer is not None else None,
            "scheduler": scheduler.state_dict() if scheduler is not None else None,
            "rng": capture_rng_state(),
            "extra": dict(extra or {}),
        }
        final = self.dir / name
        staged = self.dir / (name + STAGED_SUFFIX)
        _atomic_write_bytes(staged, lambda f: torch.save(payload, f))
        try:
            # torch.save 什麼都收，但 weights_only 載入會拒絕 NumPy、Path 等型別（多半來自 extra）。
            # 提交前先試載，免得用讀不回來的檔取代仍可續跑的舊版。
            torch.load(staged, map_location="cpu", weights_only=True)
        except Exception as exc:
            staged.unlink(missing_ok=True)
            raise CheckpointError(f"{name} 無法以 weights_only 載入，未提交（extra 只能放 Tensor 與 "
                                  f"Python 基本型別）：{exc}") from exc
        entry = {"path": name, "sha256": sha256_file(staged), "bytes": staged.stat().st_size,
                 "epoch": int(epoch), "step": int(step), "saved_at": saved_at}
        if score is not None:
            entry["score"] = score
        before = json.loads(json.dumps(self._manifest)) if self._manifest is not None else None
        m = self._ensure_manifest()
        m["files"][kind] = entry
        m["updated_at"] = saved_at
        try:
            self._write_manifest()           # 提交點
        except BaseException:
            # 例外可能發生在 Manifest 已換上之後（例如目錄 fsync 時中斷），不能假設未提交。
            # 以磁碟為準重讀，再由 _recover 決定前滾（已提交）或刪掉 staged（未提交）。
            try:
                self._manifest = self._load_manifest()
            except CheckpointError:
                self._manifest = before
            try:
                self._recover()
            except Exception:
                pass                         # 留給下次開啟時還原；保留原始例外
            raise
        _promote(staged, final)
        return dict(entry)

    def save_last(self, *, model: torch.nn.Module, optimizer=None, scheduler=None,
                  epoch: int, step: int, extra: dict[str, Any] | None = None) -> dict[str, Any]:
        """寫 ``last.ckpt``（覆寫）。回傳 Manifest 中的該筆紀錄（含 SHA-256），供呼叫端寫事件。"""
        return self._save(LAST_NAME, "last", model=model, optimizer=optimizer, scheduler=scheduler,
                          epoch=epoch, step=step, extra=extra, score=None)

    def best_score(self) -> float | None:
        best = (self._manifest or {}).get("files", {}).get("best")
        return best["score"] if best else None

    def consider_best(self, *, score: Any, evaluation_kind: str, model: torch.nn.Module,
                      optimizer=None, scheduler=None, epoch: int, step: int,
                      extra: dict[str, Any] | None = None) -> BestDecision:
        """正式完整 Validation 分數改善時寫 ``best.ckpt``；否則不動，回傳原因。"""
        prev = self.best_score()
        if evaluation_kind != FULL_VALIDATION:
            return BestDecision(False, f"evaluation_kind={evaluation_kind!r} 不是 {FULL_VALIDATION}，"
                                       "只供診斷（§4.2）", prev, None)
        s = _finite_float(score)
        if s is None:
            return BestDecision(False, f"分數非有限數值（{score!r}），視為評估失敗，不當 0 分", prev, None)
        if prev is not None:
            md = self.config["min_delta"]
            improved = s > prev + md if self.config["higher_is_better"] else s < prev - md
            if not improved:
                return BestDecision(False, f"未超過現有 Best {prev}（min_delta={md}）", prev, s)
        self._save(BEST_NAME, "best", model=model, optimizer=optimizer, scheduler=scheduler,
                   epoch=epoch, step=step, extra=extra, score=s)
        return BestDecision(True, "首個合法 Best" if prev is None else f"改善 {prev} → {s}", prev, s)

    # --- 讀檔 ---

    def load(self, kind: str, *, map_location: Any = "cpu") -> dict[str, Any]:
        """驗 Hash 後載入 ``kind``（``last``／``best``）的完整內容。"""
        self._recover()   # 同一 manager 存檔換名失敗後，已提交的新版仍在 staged
        entry = (self._manifest or {}).get("files", {}).get(kind)
        if entry is None:
            raise CheckpointError(f"Manifest 沒有 {kind} 紀錄")
        path = self.dir / entry["path"]
        if not path.exists():
            raise CheckpointError(f"缺檔：{path}")
        actual = sha256_file(path)
        if actual != entry["sha256"]:
            raise CheckpointError(f"{path.name} 的 SHA-256 與 Manifest 不符（{actual[:12]} ≠ {entry['sha256'][:12]}）")
        data = torch.load(path, map_location=map_location, weights_only=True)
        if data.get("checkpoint_version") != CHECKPOINT_VERSION or data.get("kind") != kind:
            raise CheckpointError(f"{path.name} 內容版本或種類不符")
        for k in ("model_id", "metric_name", "metric_version"):
            if data.get(k) != self.config[k]:
                raise CheckpointError(f"{path.name} 的 {k}={data.get(k)!r} 與設定 {self.config[k]!r} 不符")
        return data

    def resume(self, *, model: torch.nn.Module, optimizer=None, scheduler=None,
               restore_rng: bool = True, map_location: Any = "cpu") -> ResumeState | None:
        """從 ``last.ckpt`` 還原。沒有 Last 時回傳 None（從頭訓練），有但壞掉時拋例外。"""
        if "last" not in (self._manifest or {}).get("files", {}):
            return None
        data = self.load("last", map_location=map_location)
        for obj, key in ((optimizer, "optimizer"), (scheduler, "scheduler")):
            if obj is not None and data[key] is None:   # 先檢查齊全再動任何物件，失敗不留半套狀態
                raise CheckpointError(f"last.ckpt 未保存 {key} 狀態，無法續跑")
        model.load_state_dict(data["model"])
        for obj, key in ((optimizer, "optimizer"), (scheduler, "scheduler")):
            if obj is not None:
                obj.load_state_dict(data[key])
        rng_ok = restore_rng_state(data["rng"]) if restore_rng else False
        return ResumeState(epoch=data["epoch"], step=data["step"], extra=data["extra"],
                           sha256=self._manifest["files"]["last"]["sha256"], rng_restored=rng_ok)

    def verify(self) -> dict[str, bool]:
        """逐檔核對 Hash。回傳 ``{kind: 是否一致}``；缺檔記 False。"""
        self._recover()
        out: dict[str, bool] = {}
        for kind, entry in (self._manifest or {}).get("files", {}).items():
            path = self.dir / entry["path"]
            out[kind] = path.exists() and sha256_file(path) == entry["sha256"]
        return out
