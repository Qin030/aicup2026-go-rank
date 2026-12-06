"""KataGo HumanSL 多段位走子機率抽取。

方法依 Kuboki 等（arXiv 2505.00279，SE 的後續研究）：同一局面在不同的人類段位 profile 下，HumanSL 網路給「實際落子」的機率
不同；把每局目標玩家各手的 log 機率在每個 profile 下平均，整條「段位—吻合度」曲線就是辨級特徵。

* 引擎：``katago analysis``，HumanSL 網路（``b18c384nbt-humanv0.bin.gz``，KataGo v1.15.0 release）當主模型，``maxVisits 1``
  （只算一次網路，不搜尋——官方說明這最接近該段位的人類落子分布），``overrideSettings.humanSLProfile`` 逐 profile 指定，
  ``ignorePreRootHistory false``（保留落子歷史）。執行檔與模型的 SHA-256 必須等於設定。
* 取手：每局目標玩家的落子（非 Pass）中，以 ``seed`` 與局鍵決定的亂數取 ``positions_per_game`` 手（不足就全取）；
  查詢的是**落子前**的局面（``analyzeTurns`` 為該手之前的手數），讀取 policy 在實際落子點的機率（下限 1e-6 再取 log）。
* 對象（``--part``）：``calibration``＝Calibration 切分的全部棋局（局鍵 source、row）；``questions``＝
  ``--questions-dir`` 題目檔的棋局，只讀 ``questions.csv`` 與出題 Manifest（不讀答案，供凍結管線套用到 Validation／測試集）；
  ``pilot``＝``run.questions_dir`` 題目檔的棋局
  （局鍵 question_id、game＝第幾盤，順序同 ``r2_04_decode``；只讀 questions.csv 的棋譜與執色）。
* 輸出：``shards/part-NNNNN.parquet``（每塊 ``chunk_games`` 局，可中斷後 ``--resume`` 接續）與 ``games.parquet``（全部合併）：
  局鍵、``n``（取到的手數）、``lp_<profile>``（平均 log 機率）、``error``（引擎拒絕的查詢；該局各欄為 NaN）。

用法：
    python -m src.t2_strength.r2_11_humansl extract --config configs/experiments/R2-11-extract-all.yaml --part calibration \
        --run-dir exp/t2/runs/<id> [--katago-dir DIR] [--resume]

本模組另提供供其他程式匯入的函式：``part_games``／``opponent_games``／``question_rows``（取出各對象的棋局）、``player_folds``（依玩家分折）、
``_hsl``（讀取並核對 HumanSL 抽取結果）。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np
import pandas as pd
import yaml

from src.common.event_store import utc_now
from src.common.schema import RANK_TO_ID
from src.common.sgf_parser import BOARD_SIZE, parse_sgf
from src.t2_strength import r2_00_baseline as B
from src.t2_strength import r2_08_calibration as C
from src.t2_strength.minimal_baseline import BaselineError, environment, load_questions
from tools.dataset_audit import (QUESTION_MANIFEST, AuditInputError, _set_csv_field_limit, file_sha256, load_partition,
                                 read_partition_games, resolve_inputs)

R2_11_VERSION = "r2_11_humansl.v1"
PARTS = ("calibration", "pilot")
EXTRACT_PARTS = PARTS + ("questions",)
# --part questions 接受的題目切分（test＝官方測試題，r2_07_final prepare-test）。
# 題目抽取只讀 questions.csv 與出題 Manifest，不讀正解。
QUESTION_PARTITIONS = ("pilot", "validation", "test", "holdout")
GTP_COLUMNS = "ABCDEFGHJKLMNOPQRST"                     # GTP 座標：沒有 I
MIN_PROB = 1e-6
_PROFILE_RANKS = [f"rank_{k}k" for k in range(20, 0, -1)] + [f"rank_{d}d" for d in range(1, 10)]
TARGET_SIDES = ("own", "opponent")                      # 抽目標玩家的手，或對手的手（一題的 N 局是 N 位不同的對手）
RUN_KEYS = {"input": str, "split_dir": str, "data_kind": str, "questions_dir": str, "profiles": list,
            "positions_per_game": int, "seed": int, "rules": str, "komi": float, "chunk_games": int, "katago": dict}
KATAGO_KEYS = {"dir": str, "binary": str, "model": str, "binary_sha256": str, "model_sha256": str, "analysis_threads": int,
               "nn_max_batch_size": int, "fp16": bool}
MAX_INFLIGHT = 128          # katago.max_inflight_queries 的預設：同時在引擎裡的查詢上限


class R2HumanSLError(RuntimeError):
    """設定、輸入或引擎狀態不允許執行。"""


# --- 座標與取手 -------------------------------------------------------------

def gtp(point: tuple[int, int] | None) -> str:
    """``(x, y)``（SGF：x 由左、y 由上，0 起算）→ GTP 座標（欄 A–T 無 I，列 19 在上）；None＝pass。"""
    if point is None:
        return "pass"
    x, y = point
    return f"{GTP_COLUMNS[x]}{BOARD_SIZE - y}"


def policy_index(point: tuple[int, int]) -> int:
    """KataGo policy 陣列：由左上（A19）起逐列攤平，最後一格是 pass。"""
    x, y = point
    return y * BOARD_SIZE + x


def game_queries(sgf_text: str, color: str, *, key: str, seed: int, positions: int
                 ) -> tuple[list[list[str]], dict[int, tuple[int, int]], list[list[str]]] | None:
    """一局 → （全部落子的 GTP 手順, {查詢手數: 目標玩家該手的落子點}, 預先擺放的子〔AB／AW；官方資料沒有，仍照傳〕）；
    無法解析或目標玩家沒有落子時為 None。取手只依 ``seed`` 與局鍵（與處理順序、分塊無關）。"""
    game = parse_sgf(sgf_text).game
    if game is None:
        return None
    color = color.strip().lower()
    moves = [["B" if m.color == "b" else "W", gtp(m.point)] for m in game.moves]
    turns = [t for t, m in enumerate(game.moves) if m.color == color and m.point is not None]
    if not turns:
        return None
    rng = np.random.default_rng(int(hashlib.sha256(f"{seed}|{key}".encode()).hexdigest()[:16], 16))
    pick = sorted(int(t) for t in rng.choice(turns, size=min(positions, len(turns)), replace=False))
    initial = [["B", gtp(p)] for p in game.setup_black] + [["W", gtp(p)] for p in game.setup_white]
    return moves, {t: game.moves[t].point for t in pick}, initial


# --- 引擎 -------------------------------------------------------------------

def analysis_config(kg: dict[str, Any], log_dir: Path) -> str:
    return "\n".join([f"logDir = {log_dir}", "reportAnalysisWinratesAs = SIDETOMOVE", "maxVisits = 1",
                      f"numAnalysisThreads = {kg['analysis_threads']}", "numSearchThreadsPerAnalysisThread = 1",
                      f"nnMaxBatchSize = {kg['nn_max_batch_size']}", "nnCacheSizePowerOfTwo = 18",
                      "nnMutexPoolSizePowerOfTwo = 14", "numNNServerThreadsPerModel = 1",
                      f"cudaUseFP16 = {'true' if kg['fp16'] else 'false'}", ""])


class Engine:
    """常駐的 ``katago analysis``：另開執行緒寫查詢（避免兩邊管線互等），主執行緒讀回應。"""

    def __init__(self, cmd: list[str], stderr_path: Path, max_inflight: int = MAX_INFLIGHT):
        self.stderr = stderr_path.open("a", encoding="utf-8")
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.stderr, text=True,
                                     bufsize=1)
        self.max_inflight = max_inflight

    def run(self, queries: list[dict[str, Any]]) -> Iterator[dict[str, Any]]:
        """送出查詢、依序產出回應（不保證順序）；直到每個查詢都回完（每個分析手一筆，或一筆 error）。
        同時在引擎裡的查詢最多 ``max_inflight`` 個（一次全送會讓引擎為每個排隊的查詢配置記憶體）。"""
        expected = {q["id"]: len(q["analyzeTurns"]) for q in queries}
        slots = threading.BoundedSemaphore(self.max_inflight)

        def feed() -> None:
            for q in queries:
                slots.acquire()
                self.proc.stdin.write(json.dumps(q) + "\n")
                self.proc.stdin.flush()

        threading.Thread(target=feed, daemon=True).start()
        while expected:
            line = self.proc.stdout.readline()
            if not line:
                raise R2HumanSLError(f"KataGo 提前結束（exit={self.proc.poll()}），尚有 {len(expected)} 個查詢沒有回應")
            d = json.loads(line)
            qid = d.get("id")
            if qid not in expected or ("warning" in d and "turnNumber" not in d and "error" not in d):
                continue                                            # 警告或與本批無關的訊息
            if "error" in d:
                expected.pop(qid)
                slots.release()
            else:
                expected[qid] -= 1
                if expected[qid] == 0:
                    expected.pop(qid)
                    slots.release()
            yield d

    def close(self) -> None:
        if self.proc.stdin and not self.proc.stdin.closed:
            self.proc.stdin.close()
        try:
            self.proc.wait(timeout=60)
        except subprocess.TimeoutExpired:
            self.proc.kill()
        self.stderr.close()


def extract_chunk(engine: Engine, games: list[dict[str, Any]], *, profiles: Sequence[str], run: dict[str, Any]
                  ) -> pd.DataFrame:
    """一塊棋局 → 每局一列（局鍵、n、各 profile 平均 log 機率、error）。"""
    prepared, queries = [], []
    for gi, g in enumerate(games):
        q = game_queries(g["sgf"], g["color"], key=g["key"], seed=run["seed"], positions=run["positions_per_game"])
        prepared.append(q)
        if q is None:
            continue
        moves, targets, initial = q
        for pi, p in enumerate(profiles):
            queries.append({"id": f"{gi}|{pi}", "moves": moves, "initialStones": initial, "rules": run["rules"], "komi": run["komi"],
                            "boardXSize": BOARD_SIZE, "boardYSize": BOARD_SIZE, "analyzeTurns": sorted(targets),
                            "maxVisits": 1, "includePolicy": True,
                            "overrideSettings": {"humanSLProfile": p, "ignorePreRootHistory": False}})
    sums = np.zeros((len(games), len(profiles)))
    counts = np.zeros((len(games), len(profiles)), dtype=np.int64)
    errors: dict[int, str] = {}
    for d in engine.run(queries):
        gi, pi = (int(v) for v in d["id"].split("|"))
        if "error" in d:
            errors[gi] = str(d["error"])
            continue
        point = prepared[gi][1][int(d["turnNumber"])]
        sums[gi, pi] += np.log(max(float(d["policy"][policy_index(point)]), MIN_PROB))
        counts[gi, pi] += 1
    rows = []
    for gi, g in enumerate(games):
        n = 0 if prepared[gi] is None else len(prepared[gi][1])
        ok = n > 0 and gi not in errors and bool((counts[gi] == n).all())
        rows.append({**g["out"], "n": n if ok else 0, "error": errors.get(gi, "" if ok or n == 0 else "incomplete"),
                     **{f"lp_{p}": (sums[gi, pi] / n if ok else np.nan) for pi, p in enumerate(profiles)}})
    return pd.DataFrame(rows)


# --- 設定與輸入 -------------------------------------------------------------

def load_config(path: Path) -> dict[str, Any]:
    try:
        cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    except (OSError, yaml.YAMLError) as exc:
        raise R2HumanSLError(f"無法讀取設定 {path}：{exc}") from exc
    run = cfg.get("run") if isinstance(cfg, dict) else None
    if not isinstance(run, dict) or set(run) - {"target_side"} != set(RUN_KEYS):
        raise R2HumanSLError(f"run 區段必須正好有 {sorted(RUN_KEYS)}，可選 target_side")
    if run.get("target_side", "own") not in TARGET_SIDES:
        raise R2HumanSLError(f"run.target_side 只能是 {TARGET_SIDES}")
    for k, typ in RUN_KEYS.items():
        v = run[k]
        ok = isinstance(v, (int, float)) and not isinstance(v, bool) if typ is float else isinstance(v, typ) and not isinstance(v, bool)
        if not ok:
            raise R2HumanSLError(f"run.{k} 型別應為 {typ.__name__}：{v!r}")
    kg = run["katago"]
    kg.setdefault("max_inflight_queries", MAX_INFLIGHT)
    if set(kg) != set(KATAGO_KEYS) | {"max_inflight_queries"} or not all(isinstance(kg[k], t) for k, t in KATAGO_KEYS.items()) \
            or not isinstance(kg["max_inflight_queries"], int) or isinstance(kg["max_inflight_queries"], bool):
        raise R2HumanSLError(f"run.katago 必須正好有 {sorted(KATAGO_KEYS)}（型別正確），另可選 max_inflight_queries")
    prof = run["profiles"]
    if not prof or len(set(prof)) != len(prof) or not set(prof) <= set(_PROFILE_RANKS):
        raise R2HumanSLError(f"run.profiles 必須是不重複的 rank_20k…rank_9d：{prof!r}")
    if min(run["positions_per_game"], run["chunk_games"], kg["analysis_threads"], kg["nn_max_batch_size"],
           kg["max_inflight_queries"]) < 1 or run["seed"] < 0:
        raise R2HumanSLError("positions_per_game／chunk_games／analysis_threads／nn_max_batch_size／max_inflight_queries 須為正整數、seed 不可為負")
    if run["rules"] not in ("japanese", "chinese", "korean", "aga", "tromp-taylor"):
        raise R2HumanSLError(f"run.rules 不認得：{run['rules']!r}")
    return run


def question_rows(qdir: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """只讀題目（不讀答案）：``questions.csv`` 的 SHA-256 必須等於出題 Manifest 的紀錄。"""
    try:
        qm = json.loads((qdir / QUESTION_MANIFEST).read_text(encoding="utf-8"))
        _set_csv_field_limit()
        with (qdir / "questions.csv").open(encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh, strict=True))
    except (OSError, json.JSONDecodeError, csv.Error) as exc:
        raise R2HumanSLError(f"無法讀取題目 {qdir}：{exc}") from exc
    want = (qm.get("files") or {}).get("questions.csv")
    if not want or file_sha256(qdir / "questions.csv") != want:
        raise R2HumanSLError(f"questions.csv 與 {QUESTION_MANIFEST} 記錄的 SHA-256 不符或未記錄")
    if qm.get("task") != "R2":
        raise R2HumanSLError(f"題目是 {qm.get('task')!r} 的，不是 R2")
    for r in rows:
        r["num_games"] = int(r["num_games"])
    return rows, qm


def part_games(run: dict[str, Any], part: str, questions_dir: Path | None = None
               ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """要抽取的棋局（依固定順序）：每項 ``sgf``、``color``、``key``（取手亂數用）、``out``（寫進輸出的局鍵欄位）。"""
    split_dir = Path(run["split_dir"])
    split_manifest = json.loads((split_dir / "split_manifest.json").read_text(encoding="utf-8"))
    if part == "questions":
        if questions_dir is None:
            raise R2HumanSLError("--part questions 需要 --questions-dir")
        q_rows, qm = question_rows(questions_dir)
        if qm.get("partition") not in QUESTION_PARTITIONS or qm.get("split_hash") != split_manifest.get("split_hash"):
            raise R2HumanSLError(f"題目必須出自同一份切分的 {QUESTION_PARTITIONS}：題目是 {qm.get('partition')!r}")
        games = [{"sgf": r[f"sgf_{k}"], "color": r[f"color_{k}"], "key": f"{r['question_id']}|{k}",
                  "out": {"question_id": r["question_id"], "game": k}}
                 for r in q_rows for k in range(1, r["num_games"] + 1)]
        return games, {"split_hash": split_manifest.get("split_hash"), "partition": qm.get("partition"),
                       "questions_hash": qm.get("questions_hash")}
    if part == "calibration":
        files = resolve_inputs([run["input"]])
        _, wanted, _ = load_partition(split_dir, task="r2", data_kind=run["data_kind"], partition="calibration", files=files)
        records, sgf = read_partition_games(files, wanted, game_key=False)
        records = [r for r in records if r["rank"] in RANK_TO_ID]
        games = [{"sgf": sgf[(r["source"], r["row"])], "color": r["color"], "key": f"{r['source']}|{r['row']}",
                  "out": {"source": r["source"], "row": int(r["row"])}} for r in records]
        return games, {"split_hash": split_manifest.get("split_hash"), "partition": "calibration"}
    q_rows, _, qm = load_questions(Path(run["questions_dir"]), split_manifest)
    if qm.get("partition") != B.SELECTION_PARTITION:
        raise R2HumanSLError(f"pilot 只能用 {B.SELECTION_PARTITION!r} 的題目：題目是 {qm.get('partition')!r}")
    games = [{"sgf": r[f"sgf_{k}"], "color": r[f"color_{k}"], "key": f"{r['question_id']}|{k}",
              "out": {"question_id": r["question_id"], "game": k}}
             for r in q_rows for k in range(1, r["num_games"] + 1)]
    return games, {"split_hash": split_manifest.get("split_hash"), "partition": B.SELECTION_PARTITION,
                   "questions_hash": qm.get("questions_hash")}


def opponent_games(games: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """同一批棋局改抽對手的手。局鍵不變，取手的亂數也不變。"""
    other = {"b": "w", "w": "b"}
    try:
        return [{**g, "color": other[g["color"].strip().lower()]} for g in games]
    except KeyError as exc:
        raise R2HumanSLError(f"執色不認得：{exc}") from exc


# --- 執行 -------------------------------------------------------------------

def extract(args: argparse.Namespace) -> dict[str, Any]:
    t0 = time.perf_counter()
    cfg_path = Path(args.config)
    run = load_config(cfg_path)
    if args.part not in EXTRACT_PARTS:
        raise R2HumanSLError(f"--part 只能是 {EXTRACT_PARTS}")
    kg = dict(run["katago"])
    if args.katago_dir:                                     # 容器與筆電的根目錄不同：相對路徑與 SHA-256 不變
        kg["dir"] = args.katago_dir
    for name in ("binary", "model"):
        p = Path(kg["dir"]) / kg[name]
        if not p.is_file() or file_sha256(p) != kg[f"{name}_sha256"]:
            raise R2HumanSLError(f"KataGo {name} 不存在或 SHA-256 與設定不符：{p}")
        kg[name] = str(p)
    run_dir = Path(args.run_dir)
    shards = run_dir / "shards"
    old: dict[str, Any] = {}
    if args.resume:
        try:
            old = json.loads((run_dir / "resolved_config.json").read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise R2HumanSLError(f"--resume 讀不到原 Run 的 resolved_config.json：{exc}") from exc
        if old.get("part") != args.part or old.get("config_sha256") != file_sha256(cfg_path):
            raise R2HumanSLError("--resume 的 --part 或設定與原 Run 不同")
    elif run_dir.exists() and any(run_dir.iterdir()):
        raise R2HumanSLError(f"{run_dir} 已有內容；接續請加 --resume")
    games, meta = part_games(run, args.part, Path(args.questions_dir) if getattr(args, "questions_dir", None) else None)
    if run.get("target_side") == "opponent":
        games = opponent_games(games)
        meta["target_side"] = "opponent"                    # 接續時核對；target_side 不同的分塊不能沿用
    # 棋局清單的指紋（依處理順序的局鍵）：接續時切分、題目或棋局順序變了，舊分塊就不能沿用
    meta["games_sha256"] = hashlib.sha256("\n".join(g["key"] for g in games).encode()).hexdigest()
    if args.resume and any(old.get(k) != v for k, v in meta.items()):
        raise R2HumanSLError("--resume 的輸入（split_hash／questions_hash／棋局清單）與原 Run 不同：舊分塊不能沿用")
    profiles = list(run["profiles"])
    run_dir.mkdir(parents=True, exist_ok=True)
    shards.mkdir(exist_ok=True)
    if not args.resume:
        B._write_json(run_dir / "resolved_config.json", {**run, "katago": kg, "part": args.part, "config_file": str(cfg_path),
                                                         "config_sha256": file_sha256(cfg_path), **meta,
                                                         "r2_11_version": R2_11_VERSION})
    (run_dir / "analysis.cfg").write_text(analysis_config(kg, run_dir / "katago_logs"), encoding="utf-8")
    version = subprocess.run([kg["binary"], "version"], capture_output=True, text=True).stdout.strip().splitlines()
    engine = Engine([kg["binary"], "analysis", "-config", str(run_dir / "analysis.cfg"), "-model", kg["model"]],
                    run_dir / "katago_stderr.log", kg["max_inflight_queries"])
    n_chunks = (len(games) + run["chunk_games"] - 1) // run["chunk_games"]
    t_eng, done = time.perf_counter(), 0
    try:
        for c in range(n_chunks):
            path = shards / f"part-{c:05d}.parquet"
            if path.is_file():
                continue                                        # --resume：已完成的分塊不重算
            chunk = games[c * run["chunk_games"]:(c + 1) * run["chunk_games"]]
            df = extract_chunk(engine, chunk, profiles=profiles, run=run)
            tmp = path.with_suffix(".tmp")
            df.to_parquet(tmp, index=False)
            tmp.replace(path)                                   # 寫完才改名：中斷時不留半個分塊
            done += int(df["n"].sum()) * len(profiles)
            print(json.dumps({"chunk": c + 1, "of": n_chunks, "evaluations_per_second": round(done / (time.perf_counter() - t_eng), 1)},
                             ensure_ascii=False), flush=True)
    finally:
        engine.close()
    out = pd.concat([pd.read_parquet(shards / f"part-{c:05d}.parquet") for c in range(n_chunks)], ignore_index=True)
    if len(out) != len(games):
        raise R2HumanSLError(f"分塊合計 {len(out)} 局，應為 {len(games)} 局")
    out.to_parquet(run_dir / "games.parquet", index=False)
    summary = {"run_id": run_dir.name, "experiment_id": "R2-11", "r2_11_version": R2_11_VERSION,
               "part": args.part, "games": len(out), "games_ok": int((out["n"] > 0).sum()),
               "games_error": int((out["error"].fillna("") != "").sum()), "positions": int(out["n"].sum()),
               "profiles": profiles, "mean_lp_by_profile": {p: float(out[f"lp_{p}"].mean()) for p in profiles},
               "evidence_level": "L2" if run["data_kind"] == "real" else "L1", "registry": "not_written"}
    B._write_json(run_dir / "run_manifest.json", {
        **summary, "purpose": "KataGo HumanSL 多段位走子機率（外部預訓練權重）",
        "katago": {"version": version, "binary_sha256": kg["binary_sha256"], "model_sha256": kg["model_sha256"],
                   "model": Path(kg["model"]).name, "license": "KataGo（MIT 授權程式）與其網路權重授權：使用須保留聲明，最終報告揭露"},
        "config_file": str(cfg_path), "config_sha256": file_sha256(cfg_path), "git_commit": B._git("rev-parse", "HEAD"),
        "git_dirty": bool(B._git("status", "--porcelain")), **meta, "created_at": utc_now()})
    B._write_json(run_dir / "environment.json", environment())
    B._write_json(run_dir / "resource_usage.json", {"wall_seconds_total": round(time.perf_counter() - t0, 2),
                                                    "engine_seconds": round(time.perf_counter() - t_eng, 2),
                                                    "evaluations": int(out["n"].sum()) * len(profiles), "paid_gpu_cost": 0})
    B._write_json(run_dir / "comparison.json", summary)
    return summary


# --- 玩家分折與 HumanSL 抽取結果讀取 ---------------------------------------


def player_folds(groups: Sequence[str], folds: int) -> np.ndarray:
    """玩家 → 折編號（雜湊，與資料順序無關）；交叉驗證與交叉擬合共用。"""
    return np.array([int(hashlib.sha256(str(g).encode()).hexdigest(), 16) % folds for g in groups])


def _hsl(spec: dict[str, Any], part: str, split_manifest: dict[str, Any], qm: dict[str, Any]) -> tuple[pd.DataFrame, dict[str, Any]]:
    run_dir = Path(spec["run"])
    path = run_dir / "games.parquet"
    if not path.is_file() or file_sha256(path) != spec["games_sha256"]:
        raise R2HumanSLError(f"HumanSL {part} 的 games.parquet 不存在或 SHA-256 與設定不符：{path}")
    man = json.loads((run_dir / "run_manifest.json").read_text(encoding="utf-8"))
    if man.get("part") != part or man.get("split_hash") != split_manifest.get("split_hash") or \
            (part == "pilot" and man.get("questions_hash") != qm.get("questions_hash")):
        raise R2HumanSLError(f"HumanSL Run {run_dir} 的對象、切分或題目與本次不同")
    return pd.read_parquet(path), man


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="KataGo HumanSL 多段位走子機率抽取")
    sub = ap.add_subparsers(dest="cmd", required=True)
    ex = sub.add_parser("extract")
    ex.add_argument("--config", required=True)
    ex.add_argument("--part", required=True, choices=EXTRACT_PARTS)
    ex.add_argument("--questions-dir", help="--part questions 的題目目錄（只讀 questions.csv 與出題 Manifest）")
    ex.add_argument("--run-dir", required=True)
    ex.add_argument("--katago-dir", help="改用這個目錄下同名的執行檔與模型（SHA-256 仍須相符）")
    ex.add_argument("--resume", action="store_true")
    args = ap.parse_args(argv)
    from src.t2_strength import r2_offline_decode as O
    from src.t2_strength import r2_07_ensemble as E
    try:
        result = extract(args)
    except (R2HumanSLError, BaselineError, AuditInputError, B.R2BaselineError, C.R2CalibrationError, O.R2OfflineError,
            E.R2EnsembleError) as exc:
        print(json.dumps({"error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 1
    print(json.dumps(result, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
