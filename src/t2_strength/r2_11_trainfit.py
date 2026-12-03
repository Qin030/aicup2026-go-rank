"""R2-11/step-14：用 Train 擬合的兩個判級來源——J-LR（step-09）與同一玩家 N 盤的集合模型 S（step-11）——凍結成 Artifact，
供 ``r2_07_final apply`` 的管線開關 ``j_lr``、``set_model`` 使用。

判定在 R2 activity：J 重判 ACT-98da24369ed94315、集合模型重判 ACT-a220c22347ba4021、組合 ACT-6aa2105169304fdf（唯一候選
P7＋S＝R2-00＋9 SE＋J-LR＋S，Calibration CV 0.7494，較 P6 +0.0210）。本模組把判定程式（``exp/t2/analysis/hsl_train_20261104/judge.py``、
``setmodel_20261104/judge.py``）的擬合步驟原樣搬進正式程式，資料順序與亂數也相同，所以重擬合的結果應與判定一致：

* 逐局特徵（``game_features``）：自己 9 個 profile 的平均 log 機率、對手 9 個、讓子 4 個（目標視角有號 HD、HD≥1、HD≥2、HD）、
  log 自己手數；集合模型另加走子習慣 26 個（``movehabit``：只靠棋譜座標，與對方／自己上一手的距離、離邊線、前 50 手）。
* J-LR：題目特徵＝HumanSL 依自己手數加權平均＋其餘逐局平均＋N one-hot，標準化後多類 LR；λ 以 Train 偽題玩家分組交叉驗證選。
* S：逐局 MLP（→h→h，ReLU）→ 盤間平均＋標準差 → 加 N one-hot → MLP（→h→10）；每步抽同一玩家同一執色的 N 盤，
  依種子保留部分玩家，驗證損失連續 ``patience`` 次沒進步就停，取最佳權重。

指令：
* ``fit``：只讀 Train 切分——HumanSL 抽取表（自己、對手全部的手；路徑與 SHA-256 寫在設定）的每一局都必須在 Train 且玩家、
  等級相符；讓子數從官方 v1.1（核對 ``data_hash``）以 ``(source, game_id)`` 對回；走子習慣從 ``run.input`` 的棋譜算
  → ``<run>/artifacts/{jlr.npz, set_model.pt, set_norm.npz}``＋``run_manifest.json``（輸入、Artifact 的 SHA-256、λ、早停）。
  不讀 Pilot、Calibration、Validation、Holdout。
* ``question_logprobs``：題目的逐局輸入（HumanSL 自己／對手、HD、執色、走子習慣）＋各題局號 → J-LR、S 的十級對數機率；
  r2_07_final 對 Calibration 題目與目標題目各呼叫一次。HumanSL 抽取失敗的局（任一方 n=0）不進特徵；一題全部失敗就拒絕。

紀律：結果只寫進本次 Run 目錄；不寫 Registry。

用法：python -m src.t2_strength.r2_11_trainfit fit --config configs/experiments/R2-11-trainfit.yaml --run-dir exp/t2/runs/<id>
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import pandas as pd
import torch
import yaml

from src.common.event_store import utc_now
from src.common.parallel import parallel_map
from src.common.schema import LEVELS, RANK_TO_ID
from src.common.sgf_parser import parse_sgf
from src.t2_strength import r2_00_baseline as B
from src.t2_strength import r2_11_humansl as H
from src.t2_strength.minimal_baseline import environment
from tools.dataset_audit import AuditInputError, file_sha256, load_partition, read_partition_games, resolve_inputs

R2_11_TRAINFIT_VERSION = "r2_11_trainfit.v1"
N_LEVELS = len(LEVELS)
MH_NAMES = ["opp_dist_mean", "opp_dist_le1", "opp_dist_le2", "opp_dist_ge8", "own_dist_mean", "line12", "line34", "center",
            "opp_dist_mean_50", "opp_dist_le2_50", "opp_dist_ge8_50", "own_dist_mean_50", "line12_50", "n_moves"]
MH_COLUMNS = [f"own_{n}" for n in MH_NAMES] + [f"opp_{n}" for n in MH_NAMES]
MH_USED = [i for i, c in enumerate(MH_COLUMNS) if not c.endswith("n_moves")]     # 26 個（手數另有 log 自己手數）
N_HSL = 18                                                                        # 自己 9＋對手 9 個 profile
ARTIFACTS = ("jlr.npz", "set_model.pt", "set_norm.npz")
CONFIG_KEYS = {"train_hsl", "hd", "profiles", "positions_per_game", "num_games", "jlr", "set_model"}
JLR_KEYS = {"per_n", "seed", "lambdas", "folds"}
SET_KEYS = {"hidden", "lr", "batch_size", "max_steps", "eval_every", "patience", "min_delta", "val_fraction", "val_batches",
            "val_batch_size", "val_seed", "seed", "threads"}


class R2TrainFitError(RuntimeError):
    """設定、輸入或 Artifact 不允許執行。"""


# --- 設定 -------------------------------------------------------------------

def load_config(path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    try:
        cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError) as exc:
        raise R2TrainFitError(f"無法讀取設定 {path}：{exc}") from exc
    tf, run = cfg.get("trainfit"), cfg.get("run")
    if not isinstance(tf, dict) or set(tf) != CONFIG_KEYS or not isinstance(run, dict):
        raise R2TrainFitError(f"設定需要 trainfit（鍵 {sorted(CONFIG_KEYS)}）與 run 兩個區段")
    th = tf["train_hsl"]
    if not isinstance(th, dict) or set(th) != {"own", "opponent"} or not all(
            isinstance(th[s], list) and th[s] and all(isinstance(t, dict) and set(t) == {"path", "sha256"} for t in th[s]) for s in th) \
            or len(th["own"]) != len(th["opponent"]):
        raise R2TrainFitError("trainfit.train_hsl 必須是 {own, opponent}，各為等長的 {path, sha256} 清單（同一批棋局的兩方）")
    if not isinstance(tf["hd"], dict) or set(tf["hd"]) != {"input", "data_hash"}:
        raise R2TrainFitError("trainfit.hd 必須是 {input, data_hash}（官方 v1.1）")
    if not isinstance(tf["profiles"], list) or len(tf["profiles"]) != N_HSL // 2 or type(tf["positions_per_game"]) is not int:
        raise R2TrainFitError(f"trainfit.profiles 必須是 {N_HSL // 2} 個 profile、positions_per_game 是整數")
    ng = tf["num_games"]
    if not isinstance(ng, list) or not ng or sorted(set(ng)) != ng or not all(type(k) is int and k > 0 for k in ng):
        raise R2TrainFitError("trainfit.num_games 必須是遞增的正整數清單")
    if not isinstance(tf["jlr"], dict) or set(tf["jlr"]) != JLR_KEYS or not isinstance(tf["set_model"], dict) or set(tf["set_model"]) != SET_KEYS:
        raise R2TrainFitError(f"trainfit.jlr 需要 {sorted(JLR_KEYS)}、trainfit.set_model 需要 {sorted(SET_KEYS)}")
    for k, typ in (("input", str), ("split_dir", str), ("data_kind", str), ("workers", int)):
        if not isinstance(run.get(k), typ) or isinstance(run.get(k), bool):
            raise R2TrainFitError(f"run.{k} 型別應為 {typ.__name__}")
    return tf, run


# --- 特徵 -------------------------------------------------------------------

def movehabit_side(moves: Sequence[tuple[str, tuple[int, int] | None]], side: str) -> list[float]:
    """moves：[(執色, (x, y) 或 None)]；side 'b'／'w'。14 個特徵（``MH_NAMES``；沒有可用手時為 NaN）。"""
    od, sd, lines, idx = [], [], [], []
    last: dict[str, tuple[int, int] | None] = {"b": None, "w": None}
    for t, (c, p) in enumerate(moves):
        if c == side and p is not None:
            o = last["w" if side == "b" else "b"]
            od.append(max(abs(p[0] - o[0]), abs(p[1] - o[1])) if o is not None else np.nan)
            m = last[side]
            sd.append(max(abs(p[0] - m[0]), abs(p[1] - m[1])) if m is not None else np.nan)
            lines.append(min(p[0], p[1], 18 - p[0], 18 - p[1]))
            idx.append(t)
        if p is not None:
            last[c] = p
    if not lines:
        return [np.nan] * len(MH_NAMES)
    oda, sda, la, ia = np.array(od, float), np.array(sd, float), np.array(lines), np.array(idx)

    def stats(mask: np.ndarray) -> tuple[float, ...]:
        o, s_, ln = oda[mask], sda[mask], la[mask]
        o, s_ = o[~np.isnan(o)], s_[~np.isnan(s_)]
        return (o.mean() if len(o) else np.nan, (o <= 1).mean() if len(o) else np.nan, (o <= 2).mean() if len(o) else np.nan,
                (o >= 8).mean() if len(o) else np.nan, s_.mean() if len(s_) else np.nan, (ln <= 1).mean(), ((ln >= 2) & (ln <= 3)).mean(),
                (ln >= 4).mean())
    early = ia < 50
    a = stats(np.ones(len(la), bool))
    b = stats(early) if early.any() else (np.nan,) * 8
    return [float(v) for v in a] + [float(b[0]), float(b[2]), float(b[3]), float(b[4]), float(b[5]), float(len(la))]


def movehabit(item: tuple[str, str]) -> list[float]:
    """（棋譜, 目標執色）→ 28 個值（目標 14＋對手 14，順序同 ``MH_COLUMNS``）；無法解析時全為 NaN。"""
    sgf, color = item
    game = parse_sgf(sgf).game
    if game is None:
        return [np.nan] * len(MH_COLUMNS)
    mv = [(m.color, m.point) for m in game.moves]
    c = color.strip().lower()
    return movehabit_side(mv, c) + movehabit_side(mv, "w" if c == "b" else "b")


def movehabit_matrix(sgfs: Sequence[str], colors: Sequence[str], workers: int | None) -> np.ndarray:
    return np.array(parallel_map(movehabit, list(zip(sgfs, colors)), workers=workers, chunksize=500), dtype=np.float64).reshape(len(sgfs), len(MH_COLUMNS))


def game_features(lp_own: np.ndarray, lp_opp: np.ndarray, n_own: np.ndarray, hd: np.ndarray, white: np.ndarray) -> np.ndarray:
    """每局 23 個：自己 9、對手 9 個 profile 的平均 log 機率，有號 HD（目標執白為 +）、HD≥1、HD≥2、HD、log 自己手數。"""
    hd = np.asarray(hd, dtype=np.float64)
    signed = np.where(hd > 0, np.where(np.asarray(white, dtype=bool), hd, -hd), 0.0)
    return np.concatenate([lp_own, lp_opp, signed[:, None], (hd >= 1)[:, None], (hd >= 2)[:, None], hd[:, None],
                           np.log(np.maximum(n_own, 1))[:, None]], 1)


def jlr_matrix(G: np.ndarray, w: np.ndarray, games: Sequence[Sequence[int]], nlist: Sequence[int], num_games: Sequence[int]) -> np.ndarray:
    """題目特徵：HumanSL（前 18 欄）依 ``w``（自己手數）加權平均、其餘欄逐局平均、N one-hot。"""
    rows = []
    for gs in games:
        gs = np.asarray(gs)
        ws = w[gs]
        if ws.sum() <= 0:
            raise R2TrainFitError("有一題的局全部沒有 HumanSL（自己手數為 0），無法計算 J-LR 特徵")
        rows.append(np.concatenate([(G[gs, :N_HSL] * ws[:, None]).sum(0) / ws.sum(), G[gs, N_HSL:].mean(0)]))
    X = np.array(rows)
    return np.concatenate([X, np.stack([(np.asarray(nlist) == q).astype(float) for q in num_games], 1)], 1)


class SetModel(torch.nn.Module):
    """逐局 MLP → 盤間平均＋標準差 → 加 N one-hot → MLP → 十級 logits。"""

    def __init__(self, d: int, hidden: int, n_num: int):
        super().__init__()
        self.phi = torch.nn.Sequential(torch.nn.Linear(d, hidden), torch.nn.ReLU(), torch.nn.Linear(hidden, hidden), torch.nn.ReLU())
        self.rho = torch.nn.Sequential(torch.nn.Linear(2 * hidden + n_num, hidden), torch.nn.ReLU(), torch.nn.Linear(hidden, N_LEVELS))

    def forward(self, x: torch.Tensor, mask: torch.Tensor, nh: torch.Tensor) -> torch.Tensor:
        h = self.phi(x) * mask[..., None]
        cnt = mask.sum(1, keepdim=True)
        mean = h.sum(1) / cnt
        var = ((h - mean[:, None]) ** 2 * mask[..., None]).sum(1) / cnt
        return self.rho(torch.cat([mean, var.clamp_min(1e-8).sqrt(), nh], 1))


# --- fit：只用 Train ----------------------------------------------------------

def _train_tables(tf: dict[str, Any]) -> pd.DataFrame:
    """自己、對手抽取表（各批依設定順序串接）→ 同一局兩方合併，只留兩方都有手的局（同判定程式）。"""
    out = {}
    for side in ("own", "opponent"):
        parts = []
        for t in tf["train_hsl"][side]:
            p = Path(t["path"])
            if not p.is_file() or file_sha256(p) != t["sha256"]:
                raise R2TrainFitError(f"Train HumanSL 抽取表不存在或 SHA-256 與設定不符：{p}")
            parts.append(pd.read_parquet(p))
        out[side] = pd.concat(parts, ignore_index=True)
    cols = [f"lp_{p}" for p in tf["profiles"]]
    for side, t in out.items():
        need = {"source", "row", "game_id", "player_id", "rank", "color", "n", *cols}
        if not need <= set(t.columns) or t.duplicated(["source", "row"]).any():
            raise R2TrainFitError(f"Train HumanSL 抽取表（{side}）缺欄位 {sorted(need - set(t.columns))} 或局重複")
    tr = out["own"].merge(out["opponent"], on=["source", "row"], suffixes=("_o", "_p"))
    if len(tr) != len(out["own"]) or len(tr) != len(out["opponent"]) or \
            not (tr[["player_id_o", "rank_o", "color_o"]].to_numpy() == tr[["player_id_p", "rank_p", "color_p"]].to_numpy()).all():
        raise R2TrainFitError("自己與對手的 Train 抽取表不是同一批棋局")
    return tr[(tr["n_o"] > 0) & (tr["n_p"] > 0)].reset_index(drop=True)


def _check_train_only(tr: pd.DataFrame, run: dict[str, Any]) -> tuple[list[Path], dict[tuple[str, int], dict[str, Any]], dict[str, Any]]:
    split_dir = Path(run["split_dir"])
    sm = json.loads((split_dir / "split_manifest.json").read_text(encoding="utf-8"))
    files = resolve_inputs([run["input"]])
    _, wanted, _ = load_partition(split_dir, task="r2", data_kind=run["data_kind"], partition="train", files=files)
    bad = [(s, r) for s, r, p, rk in zip(tr["source"], tr["row"].astype(int), tr["player_id_o"], tr["rank_o"])
           if (s, r) not in wanted or wanted[s, r]["player_id"] != p or wanted[s, r]["rank"] != rk]
    if bad:
        raise R2TrainFitError(f"Train 抽取表有 {len(bad)} 局不在 Train 切分或玩家／等級不符（例如 {bad[0]}）：只能用 Train 擬合")
    return files, wanted, sm


def _set_batch(G: np.ndarray, levels: np.ndarray, pools: dict[tuple[str, str], np.ndarray], keys: list[tuple[str, str]],
               num_games: Sequence[int], rng: np.random.Generator, bs: int) -> tuple[torch.Tensor, ...]:
    """同判定程式：每列抽一個（玩家, 執色），在可用的 N 裡隨機挑一個，抽 N 局（不重複）。"""
    mx = max(num_games)
    ks = [keys[i] for i in rng.integers(0, len(keys), bs)]
    X = np.zeros((bs, mx, G.shape[1]), np.float32)
    M = np.zeros((bs, mx), np.float32)
    NH = np.zeros((bs, len(num_games)), np.float32)
    Y = np.zeros(bs, np.int64)
    for b, k in enumerate(ks):
        pool = pools[k]
        cand = [q for q in num_games if q <= len(pool)]
        n = cand[rng.integers(0, len(cand))]
        g = rng.choice(pool, n, replace=False)
        X[b, :n] = G[g]
        M[b, :n] = 1
        NH[b, list(num_games).index(n)] = 1
        Y[b] = levels[g[0]]
    return torch.from_numpy(X), torch.from_numpy(M), torch.from_numpy(NH), torch.from_numpy(Y)


def fit_set_model(G: np.ndarray, levels: np.ndarray, players: np.ndarray, colors: np.ndarray, num_games: Sequence[int],
                  sp: dict[str, Any]) -> tuple[SetModel, dict[str, Any]]:
    torch.set_num_threads(int(sp["threads"]))
    pools: dict[tuple[str, str], list[int]] = {}
    for i, (p, c) in enumerate(zip(players, colors)):
        pools.setdefault((p, c), []).append(i)
    pools_a = {k: np.array(v) for k, v in pools.items() if len(v) >= min(num_games)}
    keys = list(pools_a)
    uniq = np.array(sorted({p for p, _ in keys}))
    val_players = set(np.random.default_rng(int(sp["seed"])).choice(uniq, max(1, int(len(uniq) * sp["val_fraction"])), replace=False))
    tr_keys = [k for k in keys if k[0] not in val_players]
    va_keys = [k for k in keys if k[0] in val_players]
    if not tr_keys or not va_keys:
        raise R2TrainFitError("集合模型的訓練或早停玩家是空的")
    torch.manual_seed(int(sp["seed"]))
    model = SetModel(G.shape[1], int(sp["hidden"]), len(num_games))
    opt = torch.optim.Adam(model.parameters(), lr=float(sp["lr"]))
    lossf = torch.nn.CrossEntropyLoss()
    rng = np.random.default_rng(int(sp["seed"]))
    vrng = np.random.default_rng(int(sp["val_seed"]))
    val = [_set_batch(G, levels, pools_a, va_keys, num_games, vrng, int(sp["val_batch_size"])) for _ in range(int(sp["val_batches"]))]
    best, best_state, bad, step, best_step = float("inf"), None, 0, 0, 0
    for step in range(1, int(sp["max_steps"]) + 1):
        model.train()
        X, M, NH, Y = _set_batch(G, levels, pools_a, tr_keys, num_games, rng, int(sp["batch_size"]))
        loss = lossf(model(X, M, NH), Y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % int(sp["eval_every"]) == 0:
            model.eval()
            with torch.no_grad():
                vl = float(np.mean([lossf(model(*b[:3]), b[3]).item() for b in val]))
            if vl < best - float(sp["min_delta"]):
                best, best_state, bad, best_step = vl, {k: v.clone() for k, v in model.state_dict().items()}, 0, step
            else:
                bad += 1
            if bad >= int(sp["patience"]):
                break
    if best_state is None:
        raise R2TrainFitError("集合模型沒有任何一次驗證（max_steps 小於 eval_every）")
    model.load_state_dict(best_state)
    model.eval()
    return model, {"stop_step": step, "best_step": best_step, "best_val_loss": best, "train_players": len({p for p, _ in tr_keys}),
                   "val_players": len(val_players), "pools": len(keys)}


def fit(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.perf_counter()
    cfg_path = Path(args.config)
    tf, run = load_config(cfg_path)
    run_dir = Path(args.run_dir)
    if run_dir.exists() and any(run_dir.iterdir()):
        raise R2TrainFitError(f"{run_dir} 已有內容；結果不覆寫，請換目錄")
    tr = _train_tables(tf)
    files, wanted, sm = _check_train_only(tr, run)
    from src.t2_strength import r2_07_final as F                        # 延後匯入：r2_07_final 也會匯入本模組
    hd = F._calibration_hd(tf["hd"], pd.DataFrame({"source": tr["source"], "game_id": tr["game_id_o"]})).astype(np.float64)
    keys = list(zip(tr["source"], tr["row"].astype(int)))
    _, sgf = read_partition_games(files, {k: wanted[k] for k in keys}, game_key=False)
    mh = movehabit_matrix([sgf[k] for k in keys], list(tr["color_o"]), run["workers"])
    del sgf
    cols = [f"lp_{p}" for p in tf["profiles"]]
    white = tr["color_o"].str.strip().str.lower().eq("w").to_numpy()
    G = game_features(tr[[f"{c}_o" for c in cols]].to_numpy(float), tr[[f"{c}_p" for c in cols]].to_numpy(float), tr["n_o"].to_numpy(float), hd, white)
    levels = np.array([RANK_TO_ID[r] for r in tr["rank_o"]])
    num_games = list(tf["num_games"])
    # J-LR：Train 偽題 → λ 交叉驗證 → 全量擬合
    jp = tf["jlr"]
    pqs = H.pseudo_questions(tr["player_id_o"].to_numpy(), tr["color_o"].to_numpy(), levels, np.ones(len(tr), bool), num_games, jp["per_n"], jp["seed"])
    y = np.array([int(levels[g[0]]) for _, _, g in pqs])
    groups = np.array([p for p, _, _ in pqs])
    X = jlr_matrix(G, tr["n_o"].to_numpy(float), [g for _, _, g in pqs], [n for _, n, _ in pqs], num_games)
    mu, sd = X.mean(0), X.std(0) + 1e-9
    Z = (X - mu) / sd
    lam, cv = H.choose_lambda(Z, y, groups, jp["lambdas"], jp["folds"])
    lr = H.fit_lr(Z, y, lam)
    # S：逐局特徵＋走子習慣，標準化後訓練
    Gs = np.concatenate([G, np.nan_to_num(mh[:, MH_USED])], 1)
    smu, ssd = Gs.mean(0), Gs.std(0) + 1e-6
    model, sinfo = fit_set_model(((Gs - smu) / ssd).astype(np.float32), levels, tr["player_id_o"].to_numpy(), tr["color_o"].to_numpy(),
                                 num_games, tf["set_model"])
    art = run_dir / "artifacts"
    art.mkdir(parents=True, exist_ok=True)
    np.savez(art / "jlr.npz", mu=mu, sd=sd, lambda_=np.array(lam), **{f"lr_{k}": v for k, v in lr.items()})
    torch.save(model.state_dict(), art / "set_model.pt")
    np.savez(art / "set_norm.npz", mu=smu, sd=ssd)
    man = {"run_id": run_dir.name, "task": "R2", "experiment_id": "R2-11", "step": "step-14", "subcommand": "fit",
           "r2_11_trainfit_version": R2_11_TRAINFIT_VERSION,
           "purpose": "Train 擬合的 J-LR 與集合模型 S（P7＋S 的兩個來源），凍結供 r2_07_final apply 使用",
           "evidence_level": "L2" if run["data_kind"] == "real" else "L1", "fit_partition": "train", "split_hash": sm.get("split_hash"),
           "train_hsl": tf["train_hsl"], "hd": tf["hd"], "profiles": tf["profiles"], "positions_per_game": tf["positions_per_game"],
           "num_games": num_games, "games": len(tr), "players": int(tr["player_id_o"].nunique()), "pseudo_questions": len(pqs),
           "jlr": {"lambda": lam, "cv": cv, "features": int(X.shape[1])}, "set_model": {**sinfo, "features": int(Gs.shape[1]), "hidden": tf["set_model"]["hidden"]},
           "artifacts": {name: file_sha256(art / name) for name in ARTIFACTS},
           "config_file": args.config, "config_sha256": file_sha256(cfg_path), "git_commit": B._git("rev-parse", "HEAD"),
           "git_dirty": bool(B._git("status", "--porcelain")), "created_at": utc_now(), "registry": "not_written"}
    B._write_json(run_dir / "run_manifest.json", man)
    B._write_json(run_dir / "resolved_config.json", {"trainfit": tf, "run": run})
    B._write_json(run_dir / "environment.json", {**environment(), "device": "cpu", "torch_threads": int(tf["set_model"]["threads"])})
    B._write_json(run_dir / "resource_usage.json", {"device": "cpu", "wall_seconds_total": round(time.perf_counter() - t0, 2), "paid_gpu_cost": 0})
    return {k: man[k] for k in ("run_id", "games", "players", "pseudo_questions", "jlr", "set_model", "artifacts")}


# --- 套用 -------------------------------------------------------------------

def load_artifacts(run_dir: Path, manifest_sha256: str) -> dict[str, Any]:
    """讀 fit 的 Run：run_manifest.json 的 SHA-256 必須等於設定，三個 Artifact 的 SHA-256 必須等於 Manifest。"""
    mp = run_dir / "run_manifest.json"
    if not mp.is_file() or file_sha256(mp) != manifest_sha256:
        raise R2TrainFitError(f"trainfit Run 的 run_manifest.json 不存在或 SHA-256 與設定不符：{mp}")
    man = json.loads(mp.read_text(encoding="utf-8"))
    art = run_dir / "artifacts"
    for name in ARTIFACTS:
        if not (art / name).is_file() or file_sha256(art / name) != man["artifacts"].get(name):
            raise R2TrainFitError(f"trainfit Artifact {name} 不存在或與 Manifest 的 SHA-256 不符")
    j = np.load(art / "jlr.npz")
    sn = np.load(art / "set_norm.npz")
    model = SetModel(len(sn["mu"]), int(man["set_model"]["hidden"]), len(man["num_games"]))
    model.load_state_dict(torch.load(art / "set_model.pt", weights_only=True))
    model.eval()
    return {"manifest": man, "jlr_mu": j["mu"], "jlr_sd": j["sd"], "lr": {k[3:]: j[k] for k in j.files if k.startswith("lr_")},
            "set_mu": sn["mu"], "set_sd": sn["sd"], "set_model": model}


def question_logprobs(a: dict[str, Any], lp_own: np.ndarray, n_own: np.ndarray, lp_opp: np.ndarray, n_opp: np.ndarray, hd: np.ndarray,
                      white: np.ndarray, mh: np.ndarray, games: Sequence[Sequence[int]]) -> dict[str, np.ndarray]:
    """題目的逐局輸入 → {"j_lr", "set_model"} 十級對數機率（題數 × 10）。N 用題目的官方局數（``len(games[i])``）；
    任一方 HumanSL 失敗的局不進特徵（一題全部失敗就拒絕）。"""
    num_games = list(a["manifest"]["num_games"])
    nlist = [len(g) for g in games]
    if not set(nlist) <= set(num_games):
        raise R2TrainFitError(f"題目局數 {sorted(set(nlist) - set(num_games))} 不在 trainfit 的 num_games {num_games}")
    ok = (np.asarray(n_own) > 0) & (np.asarray(n_opp) > 0) & ~np.isnan(lp_own).any(1) & ~np.isnan(lp_opp).any(1)
    use = [np.asarray([g for g in gs if ok[g]], dtype=np.int64) for gs in games]
    if any(len(u) == 0 for u in use):
        raise R2TrainFitError("有一題的局全部沒有 HumanSL（自己或對手抽取失敗），無法計算 J-LR／集合模型")
    G = game_features(np.nan_to_num(lp_own), np.nan_to_num(lp_opp), np.asarray(n_own, float), hd, white)
    X = jlr_matrix(G, np.where(ok, np.asarray(n_own, float), 0.0), use, nlist, num_games)
    p = H.lr_probs(a["lr"], (X - a["jlr_mu"]) / a["jlr_sd"])
    Gs = ((np.concatenate([G, np.nan_to_num(mh[:, MH_USED])], 1) - a["set_mu"]) / a["set_sd"]).astype(np.float32)
    mx = max(num_games)
    Xs = np.zeros((len(games), mx, Gs.shape[1]), np.float32)
    Ms = np.zeros((len(games), mx), np.float32)
    NH = np.zeros((len(games), len(num_games)), np.float32)
    for i, u in enumerate(use):
        Xs[i, :len(u)] = Gs[u]
        Ms[i, :len(u)] = 1
        NH[i, num_games.index(nlist[i])] = 1
    with torch.no_grad():
        ls = torch.log_softmax(a["set_model"](torch.from_numpy(Xs), torch.from_numpy(Ms), torch.from_numpy(NH)), 1).numpy().astype(np.float64)
    return {"j_lr": np.log(np.clip(p, 1e-300, None)), "set_model": ls}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="R2-11/step-14：Train 擬合的 J-LR 與集合模型（凍結 Artifact）")
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fit")
    f.add_argument("--config", required=True)
    f.add_argument("--run-dir", required=True)
    args = ap.parse_args(argv)
    try:
        from src.t2_strength import r2_07_final as F
        result = fit(args)
    except (R2TrainFitError, H.R2HumanSLError, F.R2FinalError, AuditInputError) as exc:
        print(json.dumps({"error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
