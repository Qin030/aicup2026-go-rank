"""SE 模型的逐盤面打分工具，由 ``oofse_20261106/score.py`` 與 ``r2_07_final.py`` 匯入。

* ``load_model``：載入 SE 訓練 Run 的 Checkpoint，核對 SHA-256、特徵版本與切分。
* ``board_scores``：對每局目標玩家全部落子（剛落子後的盤面）算分數，回傳 ``BoardScores``（每局分數依手順串接＋offsets＋手數）。
  ``tta=8`` 時每個盤面套 8 種 D4 對稱（定義同訓練增強 ``r2_04_se.symmetry``）各算一次再平均；預設 1＝不做對稱平均。"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from src.common.schema import LEVELS
from src.t2_strength import r2_00_baseline as B
from src.t2_strength import r2_04_se as S
from tools.dataset_audit import (ANSWER_KEY, AuditInputError, file_sha256, load_partition, read_partition_games,
                                 resolve_inputs)


class R2DecodeError(RuntimeError):
    """設定、輸入或模型 Run 的狀態不允許執行。"""


# --- 逐盤面分數 -------------------------------------------------------------

@dataclass
class BoardScores:
    """每局目標玩家全部落子的分數（依手順串接）：第 i 局是 ``values[offsets[i]:offsets[i+1]]``，手數在 ``move_no``。"""
    values: np.ndarray
    move_no: np.ndarray
    offsets: np.ndarray

    def __len__(self) -> int:
        return len(self.offsets) - 1

    def game(self, i: int) -> np.ndarray:
        return self.values[self.offsets[i]:self.offsets[i + 1]]

    def n_boards(self) -> np.ndarray:
        return np.diff(self.offsets)

    def game_means(self) -> np.ndarray:
        n = self.n_boards()
        cs = np.concatenate([[0.0], np.cumsum(self.values.astype(np.float64))])
        sums = cs[self.offsets[1:]] - cs[self.offsets[:-1]]
        return np.where(n > 0, sums / np.maximum(n, 1), np.nan)

    def save(self, path: Path) -> None:
        np.savez(path, values=self.values, move_no=self.move_no, offsets=self.offsets)


class BoardDataset(torch.utils.data.Dataset):
    """一局 → ``(序號, 目標玩家每手剛落子後的盤面 (n,18,19,19) uint8, 手數 (n,))``；無法解析或沒有目標落子時後兩項為 None。"""

    def __init__(self, texts: B.GameTexts, colors: Sequence[str], features: Sequence[str] = ()):
        if len(texts) != len(colors):
            raise R2DecodeError("棋譜與執色筆數不同")
        self.texts, self.colors = texts, [c.strip().lower() for c in colors]
        self.features = S.normalize_features(features)      # 與模型訓練時相同的輸入特徵層

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, i: int):
        g = S._game(self.texts[i], self.colors[i])
        if g is None:
            return i, None, None
        states, _, moves = g
        x = np.stack([S.score_state(states, m, self.colors[i], self.features) for m in moves])
        return i, torch.from_numpy(x), torch.tensor(moves, dtype=torch.int16)


def _items(batch: list) -> list:
    return batch


TTA_CHOICES = (1, S.N_SYMMETRIES)


def symmetry_t(x: torch.Tensor, k: int) -> torch.Tensor:
    """``r2_04_se.symmetry`` 的 Tensor 版：最後兩維旋轉 k mod 4 次 90°，k ≥ 4 再左右翻轉。"""
    x = torch.rot90(x, k % 4, dims=(-2, -1))
    return torch.flip(x, dims=(-1,)) if k >= 4 else x


@torch.no_grad()
def board_scores(model: S.SENet, texts: B.GameTexts, colors: Sequence[str], *, device: torch.device, precision: str,
                 workers: int, games_per_batch: int, batch_boards: int, tta: int = 1,
                 features: Sequence[str] = ()) -> BoardScores:
    """評估模式（BatchNorm 用訓練時的移動平均），所以每個盤面的分數與同批次放了哪些盤面無關。
    ``tta`` 個對稱各算一次分數再平均（1＝原盤面）；``features``＝模型的輸入特徵。"""
    if tta not in TTA_CHOICES:
        raise R2DecodeError(f"tta 只能是 {TTA_CHOICES}：{tta!r}")
    model.eval()
    ds = BoardDataset(texts, colors, features)
    extra: dict[str, Any] = {"persistent_workers": False, "prefetch_factor": 2} if workers > 0 else {}
    loader = torch.utils.data.DataLoader(ds, batch_size=games_per_batch, shuffle=False, num_workers=workers,
                                         collate_fn=_items, pin_memory=device.type == "cuda", **extra)
    vals: list[np.ndarray | None] = [None] * len(ds)
    moves: list[np.ndarray | None] = [None] * len(ds)
    for items in loader:
        ok = [(i, x, m) for i, x, m in items if x is not None]
        if not ok:
            continue
        x = torch.cat([x for _, x, _ in ok])
        out = []
        for k in range(0, len(x), batch_boards):
            xb = x[k:k + batch_boards].to(device, non_blocking=True).float()
            if tta == 1:
                with B.autocast(device, precision):
                    out.append(model.score(xb).float().cpu())
                continue
            acc = torch.zeros(len(xb), dtype=torch.float32, device=xb.device)
            for j in range(tta):
                with B.autocast(device, precision):
                    acc += model.score(symmetry_t(xb, j).contiguous()).float()
            out.append((acc / tta).cpu())
        s = torch.cat(out).numpy().astype(np.float32)
        pos = 0
        for i, xi, m in ok:
            vals[i], moves[i] = s[pos:pos + len(xi)], m.numpy()
            pos += len(xi)
    lengths = np.array([0 if v is None else len(v) for v in vals], dtype=np.int64)
    present = [v for v in vals if v is not None]
    return BoardScores(values=np.concatenate(present) if present else np.zeros(0, np.float32),
                       move_no=np.concatenate([m for m in moves if m is not None]) if present else np.zeros(0, np.int16),
                       offsets=np.concatenate([[0], np.cumsum(lengths)]).astype(np.int64))


# --- 載入模型 ---------------------------------------------------------------

def load_model(spec: dict[str, Any], split_manifest: dict[str, Any], device: torch.device
               ) -> tuple[S.SENet, dict[str, Any], dict[str, Any]]:
    """載入 SE 訓練 Run 的 Checkpoint：SHA-256 必須等於 ``spec`` 與 Checkpoint Manifest 的紀錄；特徵版本與切分必須相同。"""
    run_dir = Path(spec["run"])
    mdir = run_dir / "models" / run_dir.name
    try:
        man = json.loads((mdir / "checkpoint_manifest.json").read_text(encoding="utf-8"))
        cfg = json.loads((run_dir / "resolved_config.json").read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise R2DecodeError(f"讀不到模型 Run 的紀錄 {run_dir}：{exc}") from exc
    snap = spec.get("snapshot")
    if snap is None:
        p = mdir / f"{spec['checkpoint']}.ckpt"
        recorded = ((man.get("files") or {}).get(spec["checkpoint"]) or {}).get("sha256")
    else:   # 訓練中途快照（r2_04_se train 每段末複製一份，SHA-256 記在 snapshots.jsonl）
        p, recorded = _snapshot(run_dir, snap)
    if not p.is_file():
        raise R2DecodeError(f"找不到 Checkpoint：{p}")
    sha = file_sha256(p)
    if sha != spec["sha256"] or recorded != sha:
        raise R2DecodeError("Checkpoint 的 SHA-256 與設定或 Checkpoint Manifest（快照：snapshots.jsonl）不符：模型被換過")
    if cfg.get("r2_04_version") != S.R2_04_VERSION:
        raise R2DecodeError(f"模型的特徵版本 {cfg.get('r2_04_version')!r} 與目前 {S.R2_04_VERSION!r} 不同")
    if cfg.get("split_hash") != split_manifest.get("split_hash"):
        raise R2DecodeError("模型訓練用的切分與本次不同（split_hash 不符）")
    if ("train" in cfg) == ("smoke" in cfg):
        raise R2DecodeError("模型 Run 的 resolved_config 必須正好有 train（正式訓練）或 smoke（冒煙）其中一段")
    arch = cfg.get("train") or cfg.get("smoke") or {}
    if not all(isinstance(arch.get(k), int) for k in ("blocks", "channels")):
        raise R2DecodeError("模型 Run 的 resolved_config 沒有 blocks／channels")
    ck = torch.load(p, map_location="cpu", weights_only=True)
    if ck.get("model_id") != run_dir.name:
        raise R2DecodeError(f"Checkpoint 不是 {run_dir.name} 的（model_id={ck.get('model_id')!r}）")
    classify = (cfg.get("train") or {}).get("objective", "rank") == "classify"     # 十級分類對照：score() 是期望等級
    try:
        features = S.normalize_features((cfg.get("train") or {}).get("input_features"))   
    except S.R2SEError as exc:
        raise R2DecodeError(f"模型 Run 的 input_features 不合法：{exc}") from exc
    model = S.SENet(arch["channels"], arch["blocks"], n_out=len(LEVELS) if classify else 1,
                    in_channels=S.input_channels(features))
    model.load_state_dict(ck["model"])
    info = {"run": str(run_dir), "checkpoint": spec["checkpoint"] if snap is None else f"snapshot:{snap}", "sha256": sha,
            "step": ck.get("step"), "epoch": ck.get("epoch"), "blocks": arch["blocks"], "channels": arch["channels"],
            "precision": cfg["precision"], "train_seed": cfg.get("seed"),
            "objective": "classify" if classify else "rank", "input_features": list(features)}
    return model.to(device).eval(), info, cfg


def _snapshot(run_dir: Path, segment: int) -> tuple[Path, str | None]:
    """第 ``segment`` 段的快照路徑與 snapshots.jsonl 記錄的 SHA-256；只接受 Run 目錄 snapshots/ 底下的檔案。"""
    try:
        rows = [json.loads(line) for line in (run_dir / (S.SNAPSHOTS + ".jsonl")).read_text(encoding="utf-8").splitlines()
                if line.strip()]
    except (OSError, json.JSONDecodeError) as exc:
        raise R2DecodeError(f"讀不到快照紀錄 {run_dir / (S.SNAPSHOTS + '.jsonl')}：{exc}") from exc
    hits = [r for r in rows if r.get("segment") == segment]
    if not hits:
        raise R2DecodeError(f"{run_dir.name} 沒有第 {segment} 段的快照")
    rec = hits[-1]                                   # 接續訓練補寫時以最後一筆為準（同段同檔）
    p = (run_dir / str(rec.get("path", ""))).resolve()
    if p.parent != (run_dir / S.SNAPSHOTS).resolve():
        raise R2DecodeError(f"快照路徑不在 {run_dir.name}/{S.SNAPSHOTS}/ 底下：{rec.get('path')!r}")
    return p, rec.get("sha256")
