#!/usr/bin/env python3
"""資料稽核入口（PROJECT_PLAN.md §3.2、§7.1）。12 個公開工具入口之一（P0）。

子指令：
  * ``audit-train``：訓練集 Schema、解析失敗率、去重、同盤雙視角、Metadata 洩漏。
  * ``make-split``：以玩家為單位的 Train／Pilot／Calibration／Validation／Holdout 切分與 Manifest。
  * ``make-questions``：依官方題型從某一個切分出本機評估題（``src/common/questions.py``，W1-D04-12）。
  * ``make-sample``：依等級以種子抽玩家，輸出真實小樣本子集（玩家整批帶走；W1-D05-03），供切分與出題快速跑通。
  * ``eda``：依等級彙整每局手數、每位玩家局數與執色比例、SGF Root 屬性／擺子／Pass、首手分布，另可加切分 × 等級（HO-06，W1-D08-03）。

**目前驗證層級**：``audit-train`` 已在官方訓練集全量跑通（**L2**，2026-10-13，W1-D04-04，報告 ``docs/dataset_audit.md``）；
``make-split`` 仍為 L1（合成 CSV／SGF），真實切分待作者決定比例。

用法：
    python tools/dataset_audit.py audit-train --input DIR_OR_CSV [...] \\
        --data-kind {real,synthetic} [--limit-per-file N] [--out report.json] [--strict]

* ``--data-kind`` 必填：真實資料與合成資料的稽核結果不得混用（§0.3 第 5 條）。
* ``--limit-per-file`` 只取每檔**前 N 列**，報告會標為 head 抽樣，不得當成全量統計。
    python tools/dataset_audit.py make-split --input DIR_OR_CSV [...] --data-kind {real,synthetic} \\
        --task {r1,r2} --seed N --fractions train=0.8,validation=0.1,holdout=0.1 --out-dir DIR \\
        [--stratify {rank,none}] [--allow-schema-issues] \
        [--reserve validation=400,holdout=400 --reserve-min-black-games 120]   # R1 合格玩家保留（W1-D06-04）

* 報告只含計數、雜湊與定位，不含棋譜內容。
* ``--reserve``（只限 R1）：先在「執黑不同棋局 ≥ 門檻」的玩家中依種子保留指定人數給評估切分，其餘照 ``--fractions``
  （此時可只給一個比例，例如 ``train=1``）。人數與門檻沒有預設，由 R1 作者決定；合格玩家不足即拒絕。
* ``make-split`` 不覆寫：``--out-dir`` 必須不存在或為空目錄。正式固定的 Validation／Holdout
  一經建立，更動須人工批准（§9.2），所以工具不提供強制覆寫。
* ``make-split`` 遇到 Schema／解析問題預設拒絕；確認可接受後才加 ``--allow-schema-issues``，
  被排除的列會計入 Manifest。
* ``assignments.csv`` 含官方 player_id／game_id，**不進 Git**（.gitignore）；Manifest 只含計數與雜湊。

    python tools/dataset_audit.py make-questions --split-dir SPLIT --partition validation --input training \\
        --data-kind real --task r2 --seed N --n-questions 400 --level-balance {uniform,player_proportional} --out-dir DIR
    python tools/dataset_audit.py make-questions --split-dir SPLIT --partition validation --input training \\
        --data-kind real --task r1 --seed N [--n-pools 1 --pool-size 400 --candidate-games 100] --out-dir DIR

* 訓練檔必須與建立切分時相同（``data_hash`` 比對），task、data_kind 也要一致。
* ``--partition holdout`` 須 ``--approval``（該命名空間 ``approves`` 含 ``holdout``；CR-20261018-01 B），讀任何資料前就檢查；
  出題寫 activity ``holdout_questions_built``，**不計**開封次數——用 ``score_local`` 對這份正解計分時才算開封。
* 輸出：官方格式的 ``questions.csv``（R1 為每池 ``questions_pool_<k>.csv`` 與 ``candidates_pool_<k>.csv``）、
  答案 ``answer_key.jsonl``、``question_manifest.json``。前三者含 SGF／官方 ID，**不進 Git**；預測端只能讀官方格式的題目與候選檔。
    python tools/dataset_audit.py make-sample --input training --data-kind real --seed N \\
        --players-per-level K [--min-games M] --out-dir DIR

* ``make-sample`` 子集與官方同檔名、同欄；被抽中玩家的全部棋局整批帶走，切分才能以玩家為單位。
  子集 CSV 含 SGF 與官方 ID，不進 Git；``sample_manifest.json`` 只含計數、參數與來源／子集的 data_hash。
* R2 的 ``--level-balance`` 沒有預設（官方等級分布未知，由 R2 作者決定）。缺額寫在 Manifest 的 ``shortfalls``，不放寬條件湊數。

    python tools/dataset_audit.py eda --input training --data-kind real --out-dir exp/reports/eda \
        [--split-dir data/splits/r2 --split-dir data/splits/r1] [--limit-per-file N] [--workers N] [--no-figures]

* ``eda`` 只輸出聚合（計數、分位數、分布），不輸出 ``player_id``、``game_id`` 或棋譜；``--limit-per-file`` 為每檔前 N 列（head），
  報告標明抽樣、不得當成全量。輸出 ``eda_summary.json``、``eda_by_level.csv``、``game_length_hist.csv``、``first_moves.csv``，
  與三張圖（每張寫明 ``data_hash``、抽樣方法與覆蓋列數）。只陳述資料事實，不下研究結論。

退出碼：0 = 完成；1 = 輸入錯誤（找不到檔案、編碼錯誤、輸出目錄非空等）；
3 = ``--strict`` 且有 Schema／解析問題，或 ``make-split`` 遇 Schema 問題而未允許。
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
import textwrap
from collections import Counter, defaultdict
from datetime import datetime, timezone
from itertools import islice
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.common.data_audit import AUDIT_VERSION, TrainAuditor  # noqa: E402
from src.common.parallel import parallel_map  # noqa: E402
from src.common.questions import (  # noqa: E402
    CANDIDATE_COLUMNS, LEVEL_BALANCES, OFFICIAL_NUM_GAMES, R1_CANDIDATE_GAMES, R1_POOL_SIZE, QuestionError,
    QuestionSet, build_r1_questions, build_r2_questions, official_candidate_rows, official_question_columns,
    official_question_rows)
from src.common.schema import LEVELS, RANK_TO_ID, rank_from_train_filename  # noqa: E402
from src.common.sgf_parser import SAFE_METADATA_KEYS, parse_sgf, point_to_sgf  # noqa: E402
from src.common.split import SplitError, build_split, parse_fractions, parse_reserve  # noqa: E402
from tools import score_local as SL  # noqa: E402

# --strict 時視為失敗的問題種類。洩漏與重複屬於「切分時要處理」的診斷，不在此列。
STRICT_ISSUE_KINDS = (
    "missing_value", "illegal_color", "illegal_rank", "rank_filename_mismatch",
    "duplicate_game_id_in_file", "parse_failure", "surplus_fields",
)


class AuditInputError(ValueError):
    """輸入不可用。"""


def _set_csv_field_limit() -> None:
    # 單局 SGF 常超過 csv 預設的 131072 字元上限。
    limit = sys.maxsize
    while True:
        try:
            csv.field_size_limit(limit)
            return
        except OverflowError:
            limit //= 10


def resolve_inputs(inputs: list[str]) -> list[Path]:
    files: list[Path] = []
    for item in inputs:
        p = Path(item)
        if p.is_dir():
            found = sorted(p.glob("train_*.csv"))
            if not found:
                raise AuditInputError(f"目錄 {p} 底下沒有 train_*.csv")
            files.extend(found)
        elif p.is_file():
            files.append(p)
        else:
            raise AuditInputError(f"找不到輸入：{p}")
    # 同一檔案被列兩次會讓每列都變成「重複」，必須先擋下。
    seen: set[Path] = set()
    for f in files:
        rp = f.resolve()
        if rp in seen:
            raise AuditInputError(f"輸入檔重複列出：{f}")
        seen.add(rp)
    # source 以檔名識別；不同目錄的同名檔案會讓定位與跨檔判斷混淆。
    names = [f.name for f in files]
    if len(set(names)) != len(names):
        raise AuditInputError(f"輸入檔名重複（不同目錄同名）：{names}")
    return files


def ensure_out_not_input(out: Path, files: list[Path]) -> None:
    """輸出若與任一輸入是同一個檔案，寫報告時會把訓練資料覆寫掉。先擋再讀。

    只比 resolve() 擋得住 symlink，擋不住 hard link（路徑不同、inode 相同），
    所以檔案已存在時再以 samefile() 比對裝置與 inode。
    """
    if out.resolve() in {f.resolve() for f in files}:
        raise AuditInputError(f"--out {out} 指向輸入資料檔，拒絕覆寫")
    if out.exists():
        for f in files:
            try:
                same = out.samefile(f)
            except OSError as exc:
                raise AuditInputError(f"無法確認 --out {out} 是否為輸入檔：{exc}") from exc
            if same:
                raise AuditInputError(f"--out {out} 與輸入 {f} 是同一個檔案（hard link），拒絕覆寫")


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _feed(files: list[Path], auditor: TrainAuditor,
          limit_per_file: int | None = None) -> list[dict[str, Any]]:
    """把每個輸入檔餵給 auditor，回傳輸入檔清單（檔名、SHA-256、大小）。"""
    _set_csv_field_limit()
    inputs: list[dict[str, Any]] = []
    for f in files:
        try:
            with f.open("r", encoding="utf-8-sig", newline="") as fh:
                # strict=True：未閉合的引號等格式錯誤要拋 csv.Error，不可被寬鬆模式吞掉後當成乾淨資料。
                reader = csv.DictReader(fh, strict=True)
                rows = reader if limit_per_file is None else islice(reader, limit_per_file)
                auditor.add_file(f.name, reader.fieldnames, rows,
                                 expected_rank=rank_from_train_filename(f.name))
        except UnicodeDecodeError as exc:
            raise AuditInputError(f"{f} 不是 UTF-8：{exc}") from exc
        except csv.Error as exc:
            raise AuditInputError(f"{f} CSV 格式錯誤：{exc}") from exc
        except OSError as exc:
            raise AuditInputError(f"{f} 無法讀取：{exc}") from exc
        try:
            inputs.append({"file": f.name, "sha256": file_sha256(f), "bytes": f.stat().st_size})
        except OSError as exc:
            raise AuditInputError(f"{f} 無法計算雜湊：{exc}") from exc
    return inputs


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def audit_train(files: list[Path], data_kind: str, limit_per_file: int | None = None,
                max_examples: int = 20) -> dict[str, Any]:
    auditor = TrainAuditor(max_examples=max_examples)
    inputs = _feed(files, auditor, limit_per_file)
    report = auditor.report()
    return {
        "tool": "dataset_audit.audit-train",
        "audit_version": AUDIT_VERSION,
        "generated_at": _utc_now(),
        "data_kind": data_kind,
        "sampling": (
            {"method": "full"} if limit_per_file is None
            else {"method": "head", "limit_per_file": limit_per_file,
                  "note": "只取每檔前 N 列，非隨機抽樣，不得當成全量統計"}
        ),
        "inputs": inputs,
        **{k: v for k, v in report.items() if k != "audit_version"},
    }


def strict_failures(report: dict[str, Any]) -> list[str]:
    issues = report["schema"]["issue_counts"]
    out = [f"{k}={issues[k]}" for k in STRICT_ISSUE_KINDS if issues.get(k)]
    for f in report["files"]:
        if f["missing_columns"]:
            out.append(f"{f['source']} 缺欄位 {f['missing_columns']}")
        if f["duplicate_columns"]:
            out.append(f"{f['source']} 表頭重複 {f['duplicate_columns']}")
    return out


def data_hash(inputs: list[dict[str, Any]]) -> str:
    """輸入檔集合的指紋：依檔名排序後串接 (檔名, SHA-256)。"""
    h = hashlib.sha256()
    for i in sorted(inputs, key=lambda x: x["file"]):
        h.update(f"{i['file']}\t{i['sha256']}\n".encode("utf-8"))
    return h.hexdigest()


ASSIGNMENT_COLUMNS = ("source", "row", "game_id", "player_id", "rank", "partition")


def check_out_dir(out_dir: Path) -> None:
    """輸出目錄必須不存在或為空：既有切分不得被覆寫（§9.2）。"""
    if out_dir.exists():
        if not out_dir.is_dir():
            raise AuditInputError(f"--out-dir {out_dir} 已存在且不是目錄")
        if any(out_dir.iterdir()):
            raise AuditInputError(
                f"--out-dir {out_dir} 不是空目錄；既有切分不得覆寫，請改用新目錄")


def make_split(files: list[Path], *, data_kind: str, task: str, seed: int,
               fractions: dict[str, float], stratify_by_rank: bool,
               allow_schema_issues: bool, reserve: dict[str, int] | None = None,
               reserve_min_black_games: int | None = None) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    auditor = TrainAuditor()
    inputs = _feed(files, auditor)
    audit = auditor.report()
    fails = strict_failures(audit)
    if fails and not allow_schema_issues:
        raise SchemaIssuesError(fails)
    result = build_split(auditor.records(), task=task, fractions=fractions, seed=seed,
                         stratify_by_rank=stratify_by_rank, reserve=reserve,
                         reserve_min_black_games=reserve_min_black_games)
    manifest = {
        "tool": "dataset_audit.make-split",
        "generated_at": _utc_now(),
        "data_kind": data_kind,
        "inputs": inputs,
        "data_hash": data_hash(inputs),
        "audit_version": AUDIT_VERSION,
        "schema_issues_accepted": fails,
        **result.manifest,
    }
    return manifest, result.assignments


class SchemaIssuesError(Exception):
    def __init__(self, fails: list[str]):
        super().__init__("; ".join(fails))
        self.fails = fails


def write_split(out_dir: Path, manifest: dict[str, Any], assignments: list[dict[str, Any]]) -> None:
    """兩個檔案都以**獨佔建立**（``"x"`` 模式）寫入。

    空目錄檢查與寫入之間有時間差：兩個 make-split 同時指向同一目錄時，都會通過檢查。
    獨佔建立讓第一個建立 assignments.csv 的程序勝出，另一個拿到 FileExistsError 而停下，
    不會互相覆寫，也不會留下兩次執行混在一起的指派與 Manifest。
    先寫 assignments 再寫 manifest：中途失敗時不會留下「有 Manifest 卻缺指派」的假完成狀態。
    """
    try:
        with (out_dir / "assignments.csv").open("x", encoding="utf-8", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=ASSIGNMENT_COLUMNS)
            w.writeheader()
            w.writerows(assignments)
        with (out_dir / "split_manifest.json").open("x", encoding="utf-8") as fh:
            fh.write(json.dumps(manifest, ensure_ascii=False, indent=2))
    except FileExistsError as exc:
        raise AuditInputError(f"{exc.filename} 已被其他程序建立；既有切分不得覆寫") from exc


def _cmd_make_split(args: argparse.Namespace) -> int:
    try:
        reserve = parse_reserve(args.reserve) if args.reserve is not None else None
        if (reserve is None) != (args.reserve_min_black_games is None):
            raise SplitError("--reserve 與 --reserve-min-black-games 必須同時給（沒有預設，由 R1 作者決定）")
        fractions = parse_fractions(args.fractions, 2 if reserve is None else 1)   # 有保留時其餘玩家可只進一個切分
        files = resolve_inputs(args.input)
        out_dir = Path(args.out_dir)
        stratify = {"rank": True, "none": False}[args.stratify or ("rank" if args.task == "r2" else "none")]
        check_out_dir(out_dir)   # 讀資料前先擋，避免白跑
        manifest, assignments = make_split(
            files, data_kind=args.data_kind, task=args.task, seed=args.seed, fractions=fractions,
            stratify_by_rank=stratify, allow_schema_issues=args.allow_schema_issues, reserve=reserve,
            reserve_min_black_games=args.reserve_min_black_games)
        # 讀完、驗證完才建目錄：失敗時不留下空目錄。建立前再檢查一次，縮小與他人競寫的窗口。
        check_out_dir(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        write_split(out_dir, manifest, assignments)
    except SplitError as exc:
        print(json.dumps({"error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 1
    except AuditInputError as exc:
        print(json.dumps({"error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 1
    except SchemaIssuesError as exc:
        print(json.dumps({"error": "輸入有 Schema／解析問題，未加 --allow-schema-issues 不切分",
                          "strict_failures": exc.fails}, ensure_ascii=False), file=sys.stderr)
        return 3
    except OSError as exc:
        print(json.dumps({"error": f"寫入切分失敗：{exc}"}, ensure_ascii=False), file=sys.stderr)
        return 1
    print(json.dumps({"out_dir": str(out_dir), "split_hash": manifest["split_hash"],
                      "rows_assigned": manifest["rows_assigned"], "warnings": manifest["warnings"]},
                     ensure_ascii=False))
    return 0


SAMPLE_VERSION = "sample.v1"
SAMPLE_MANIFEST = "sample_manifest.json"


def _sample_key(seed: int, player_id: str) -> str:
    return hashlib.sha256(f"{SAMPLE_VERSION}|{seed}|{player_id}".encode("utf-8")).hexdigest()


def make_sample(files: list[Path], out_dir: Path, *, data_kind: str, seed: int, players_per_level: int,
                min_games: int) -> dict[str, Any]:
    """依等級以種子抽玩家，把被抽中玩家的**全部**列寫成同名同欄的子集 CSV（玩家不拆開，切分才能以玩家為單位）。

    第一遍只讀 ``player_id``／``rank`` 欄計數，不解析棋譜；第二遍照原順序寫出。等級以 ``rank`` 欄為準，
    同一玩家出現多個等級（官方資料實測 0 位）時整位排除並計數。回傳 Manifest（只有計數、參數與雜湊）。
    """
    _set_csv_field_limit()
    games: Counter[str] = Counter()
    ranks: dict[str, set[str]] = defaultdict(set)
    fieldnames: dict[str, list[str]] = {}
    for f in files:
        try:
            with f.open("r", encoding="utf-8-sig", newline="") as fh:
                reader = csv.DictReader(fh, strict=True)
                fieldnames[f.name] = list(reader.fieldnames or [])
                if not {"player_id", "rank"} <= set(fieldnames[f.name]):
                    raise AuditInputError(f"{f.name} 缺 player_id 或 rank 欄")
                for raw in reader:
                    pid = (raw.get("player_id") or "").strip()
                    if pid:
                        games[pid] += 1
                        ranks[pid].add((raw.get("rank") or "").strip())
        except UnicodeDecodeError as exc:
            raise AuditInputError(f"{f} 不是 UTF-8：{exc}") from exc
        except csv.Error as exc:
            raise AuditInputError(f"{f} CSV 格式錯誤：{exc}") from exc
    multi = {p for p, rs in ranks.items() if len(rs) > 1}
    by_level: dict[str, list[str]] = defaultdict(list)
    for p, rs in ranks.items():
        if p not in multi and games[p] >= min_games:
            by_level[next(iter(rs))].append(p)
    chosen: set[str] = set()
    per_level: dict[str, dict[str, int]] = {}
    shortfalls = []
    # 以來源出現過的所有等級為準（含玩家全被 --min-games／多等級排除者），否則整級落空時 Manifest 會誤報「無缺額」。
    source_levels = {r for rs in ranks.values() for r in rs if r}
    for lv in sorted(source_levels, key=lambda lv: (RANK_TO_ID.get(lv, len(RANK_TO_ID)), lv)):
        pick = sorted(by_level[lv], key=lambda p: _sample_key(seed, p))[:players_per_level]
        chosen.update(pick)
        per_level[lv] = {"eligible_players": len(by_level[lv]), "selected_players": len(pick),
                         "selected_rows": sum(games[p] for p in pick)}
        if len(pick) < players_per_level:
            shortfalls.append({"level": lv, "requested": players_per_level, "selected": len(pick)})
    check_out_dir(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    sample_inputs = []
    try:
        for f in files:
            dst = out_dir / f.name
            with f.open("r", encoding="utf-8-sig", newline="") as src, dst.open("x", encoding="utf-8", newline="") as fh:
                reader = csv.DictReader(src, strict=True)
                w = csv.DictWriter(fh, fieldnames=fieldnames[f.name])
                w.writeheader()
                n = 0
                for raw in reader:
                    if (raw.get("player_id") or "").strip() in chosen:
                        w.writerow(raw)
                        n += 1
            sample_inputs.append({"file": f.name, "sha256": file_sha256(dst), "bytes": dst.stat().st_size, "rows": n})
        source_inputs = [{"file": f.name, "sha256": file_sha256(f), "bytes": f.stat().st_size} for f in files]
        manifest = {
            "tool": "dataset_audit.make-sample", "sample_version": SAMPLE_VERSION, "generated_at": _utc_now(),
            "data_kind": data_kind,
            "source": {"inputs": source_inputs, "data_hash": data_hash(source_inputs),
                       "players": len(ranks), "multi_rank_players_excluded": len(multi)},
            "parameters": {"seed": seed, "players_per_level": players_per_level, "min_games": min_games,
                           "unit": "player（被抽中玩家的全部棋局）"},
            "per_level": per_level, "shortfalls": shortfalls,
            "sample": {"inputs": sample_inputs, "data_hash": data_hash(sample_inputs),
                       "players": len(chosen), "rows": sum(i["rows"] for i in sample_inputs)},
            "contains_ids": False,
            "note": "子集 CSV 含 SGF 與官方 ID，不進 Git；之後以子集目錄為 --input 執行 make-split／make-questions，"
                    "其 data_hash 即 sample.data_hash",
        }
        with (out_dir / SAMPLE_MANIFEST).open("x", encoding="utf-8") as fh:
            fh.write(json.dumps(manifest, ensure_ascii=False, indent=2))
    except FileExistsError as exc:
        raise AuditInputError(f"{exc.filename} 已存在；既有抽樣不得覆寫") from exc
    return manifest


def _cmd_make_sample(args: argparse.Namespace) -> int:
    try:
        if args.players_per_level < 1 or args.min_games < 1:
            raise AuditInputError("--players-per-level 與 --min-games 必須是正整數")
        files = resolve_inputs(args.input)
        out_dir = Path(args.out_dir)
        if out_dir.resolve() in {f.resolve().parent for f in files}:
            raise AuditInputError("--out-dir 不可是輸入資料所在目錄（子集與原檔同名，會互相混淆）")
        check_out_dir(out_dir)
        manifest = make_sample(files, out_dir, data_kind=args.data_kind, seed=args.seed,
                               players_per_level=args.players_per_level, min_games=args.min_games)
    except AuditInputError as exc:
        print(json.dumps({"error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 1
    except OSError as exc:
        print(json.dumps({"error": f"寫入抽樣失敗：{exc}"}, ensure_ascii=False), file=sys.stderr)
        return 1
    print(json.dumps({"out_dir": str(out_dir), "players": manifest["sample"]["players"],
                      "rows": manifest["sample"]["rows"], "data_hash": manifest["sample"]["data_hash"],
                      "shortfalls": manifest["shortfalls"]}, ensure_ascii=False))
    return 0


QUESTION_MANIFEST = "question_manifest.json"
ANSWER_KEY = "answer_key.jsonl"


def _parse_num_games(spec: str) -> tuple[int, ...]:
    try:
        ns = tuple(int(x) for x in spec.split(",") if x.strip())
    except ValueError as exc:
        raise AuditInputError(f"--num-games 格式應為逗號分隔的整數：{spec!r}") from exc
    if not ns:
        raise AuditInputError("--num-games 不可為空")
    return ns


def load_partition(split_dir: Path, *, task: str, data_kind: str, partition: str,
                   files: list[Path]) -> tuple[dict[str, Any], dict[tuple[str, int], dict[str, str]], list[dict[str, Any]]]:
    """讀 make-split 的結果，只取指定切分的列。訓練檔必須與切分時完全相同（以 data_hash 比對）。"""
    try:
        manifest = json.loads((split_dir / "split_manifest.json").read_text(encoding="utf-8"))
        with (split_dir / "assignments.csv").open("r", encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh, strict=True))
    except (OSError, json.JSONDecodeError, csv.Error, UnicodeDecodeError) as exc:
        raise AuditInputError(f"無法讀取切分 {split_dir}：{exc}") from exc
    if manifest.get("task") != task:
        raise AuditInputError(f"切分是 {manifest.get('task')!r} 的，與 --task {task!r} 不符（兩題切分分開保留，§3.4）")
    if manifest.get("data_kind") != data_kind:
        raise AuditInputError(f"切分的 data_kind={manifest.get('data_kind')!r} 與 --data-kind {data_kind!r} 不符")
    # 切分名稱＝比例裡的＋R1 合格玩家保留的（保留的切分可以不在比例裡，W1-D06-04）
    names = set(manifest.get("fractions") or {}) | set(((manifest.get("reserve") or {}).get("counts")) or {})
    if partition not in names:
        raise AuditInputError(f"切分沒有 {partition!r}；只有 {sorted(names)}")
    inputs = [{"file": f.name, "sha256": file_sha256(f), "bytes": f.stat().st_size} for f in files]
    if data_hash(inputs) != manifest.get("data_hash"):
        raise AuditInputError("訓練檔與切分時不同（data_hash 不符）；題目必須出自建立切分的同一份資料")
    wanted: dict[tuple[str, int], dict[str, str]] = {}
    for r in rows:
        if r.get("partition") == partition:
            try:
                wanted[(r["source"], int(r["row"]))] = r
            except (KeyError, ValueError) as exc:
                raise AuditInputError(f"assignments.csv 欄位不完整：{r}") from exc
    return manifest, wanted, inputs


def workers_arg(s: str) -> int:
    """argparse 型別：程序數，0＝自動。"""
    try:
        n = int(s)
    except ValueError:
        n = -1
    if n < 0:
        raise argparse.ArgumentTypeError("必須是 ≥ 0 的整數（0＝自動）")
    return n


def game_key_of(sgf_text: str) -> str | None:
    """「同一盤棋」的鍵＝解析後的手順雜湊；空白或無法解析為 None。模組頂層函式，供 ``parallel_map`` 使用。"""
    res = parse_sgf(sgf_text) if sgf_text.strip() else None
    return res.game.move_sequence_hash() if res is not None and res.game else None


def read_partition_games(files: list[Path], wanted: dict[tuple[str, int], dict[str, str]], *,
                         game_key: bool = True, workers: int | None = 1
                         ) -> tuple[list[dict[str, Any]], dict[tuple[str, int], str]]:
    """回讀訓練 CSV，補上切分沒有的執色。只讀切分內的列。

    ``game_key=True`` 時另以解析後的手順雜湊作為「同一盤棋」的鍵（出題要用；需解析每一局）。
    訓練範本用不到它，傳 ``game_key=False`` 可省下整個切分的解析時間（W1-D06-01），此時 ``game_key`` 為 None。
    ``workers`` 見 ``src.common.parallel``（只影響速度，不影響結果）。
    """
    _set_csv_field_limit()
    records: list[dict[str, Any]] = []
    sgf: dict[tuple[str, int], str] = {}
    for f in files:
        try:
            with f.open("r", encoding="utf-8-sig", newline="") as fh:
                for i, raw in enumerate(csv.DictReader(fh, strict=True), start=1):
                    a = wanted.get((f.name, i))
                    if a is None:
                        continue
                    if (raw.get("game_id") or "").strip() != a["game_id"] or (raw.get("player_id") or "").strip() != a["player_id"]:
                        raise AuditInputError(f"{f.name} 第 {i} 列與切分指派不一致（game_id／player_id）")
                    records.append({"source": f.name, "row": i, "game_id": a["game_id"], "player_id": a["player_id"],
                                    "rank": a["rank"], "color": (raw.get("color") or "").strip(), "game_key": None})
                    sgf[(f.name, i)] = raw.get("sgf_content") or ""
        except UnicodeDecodeError as exc:
            raise AuditInputError(f"{f} 不是 UTF-8：{exc}") from exc
        except csv.Error as exc:
            raise AuditInputError(f"{f} CSV 格式錯誤：{exc}") from exc
    if len(records) != len(wanted):
        raise AuditInputError(f"切分指派 {len(wanted)} 列，訓練檔只找到 {len(records)} 列")
    if game_key:
        keys = parallel_map(game_key_of, [sgf[(r["source"], r["row"])] for r in records], workers=workers)
        for r, k in zip(records, keys):
            r["game_key"] = k
    return records, sgf


def _write_csv(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> str:
    with path.open("x", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=columns)
        w.writeheader()
        w.writerows(rows)
    return file_sha256(path)


def write_questions(out_dir: Path, qs: QuestionSet, sgf: dict[tuple[str, int], str], seed: int,
                    manifest: dict[str, Any]) -> dict[str, str]:
    """以獨佔建立寫出（同 write_split）。題目 CSV 是官方格式；答案另存；Manifest 最後寫（中途失敗不留假完成）。

    回傳檔名 → SHA-256。題目、候選、答案檔都含官方 ID，**不進 Git**（.gitignore 依檔名排除）。
    """
    def sgf_of(source: str, row: int) -> str:
        return sgf[(source, row)]

    written: dict[str, str] = {}
    columns = official_question_columns(qs)   # 與出題數無關：全部缺額時仍是官方 Schema
    try:
        if qs.task == "R2":
            written["questions.csv"] = _write_csv(out_dir / "questions.csv", official_question_rows(qs, sgf_of), columns)
        else:
            for pool_id in sorted({c["pool_id"] for c in qs.candidates}):
                written[f"questions_{pool_id}.csv"] = _write_csv(
                    out_dir / f"questions_{pool_id}.csv", official_question_rows(qs, sgf_of, pool_id=pool_id), columns)
                cand = official_candidate_rows(qs, sgf_of, pool_id, seed)
                written[f"candidates_{pool_id}.csv"] = _write_csv(
                    out_dir / f"candidates_{pool_id}.csv", cand, list(CANDIDATE_COLUMNS))
        with (out_dir / ANSWER_KEY).open("x", encoding="utf-8") as fh:
            for q in qs.questions:
                fh.write(json.dumps({"question_id": q["question_id"], "answer": qs.truth[q["question_id"]],
                                     "cluster_id": qs.clusters[q["question_id"]], **{k: v for k, v in q.items()
                                                                                     if k != "question_id"}},
                                    ensure_ascii=False) + "\n")
        written[ANSWER_KEY] = file_sha256(out_dir / ANSWER_KEY)
        manifest = {**manifest, "files": written}
        with (out_dir / QUESTION_MANIFEST).open("x", encoding="utf-8") as fh:
            fh.write(json.dumps(manifest, ensure_ascii=False, indent=2))
    except FileExistsError as exc:
        raise AuditInputError(f"{exc.filename} 已被其他程序建立；既有題目不得覆寫") from exc
    return written


def _cmd_make_questions(args: argparse.Namespace) -> int:
    task = args.task.upper()
    holdout = args.partition == SL.HOLDOUT_PARTITION
    try:
        if holdout:     # 讀任何資料之前：Holdout 的題目與正解只在批准開封時才產生（CR-20261018-01 B）
            SL.require_holdout_approval(Path(args.project_root).resolve(), args.mode or task, task, args.approval)
        elif args.approval:
            print(json.dumps({"note": "不是 Holdout，--approval 未使用"}, ensure_ascii=False), file=sys.stderr)
        files = resolve_inputs(args.input)
        out_dir = Path(args.out_dir)
        num_games = _parse_num_games(args.num_games)
        if args.task == "r2" and (args.n_questions is None or args.level_balance is None):
            raise AuditInputError("--task r2 需要 --n-questions 與 --level-balance（等級比例沒有預設，由 R2 作者決定）")
        check_out_dir(out_dir)
        split_manifest, wanted, inputs = load_partition(Path(args.split_dir), task=args.task, data_kind=args.data_kind,
                                                        partition=args.partition, files=files)
        records, sgf = read_partition_games(files, wanted, workers=args.workers)
        if args.task == "r2":
            qs = build_r2_questions(records, n_questions=args.n_questions, seed=args.seed,
                                    level_balance=args.level_balance, max_questions_per_player=args.max_questions_per_player,
                                    num_games=num_games)
        else:
            qs = build_r1_questions(records, n_pools=args.n_pools, seed=args.seed, pool_size=args.pool_size,
                                    candidate_games=args.candidate_games, questions_per_pool=args.questions_per_pool,
                                    max_questions_per_player=args.max_questions_per_player, num_games=num_games)
        manifest = {"tool": "dataset_audit.make-questions", "generated_at": _utc_now(), "data_kind": args.data_kind,
                    "data_hash": data_hash(inputs), "split_hash": split_manifest.get("split_hash"),
                    "split_version": split_manifest.get("split_version"), "partition": args.partition,
                    **qs.manifest}
        check_out_dir(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        write_questions(out_dir, qs, sgf, args.seed, manifest)
    except (QuestionError, SL.ScoringError) as exc:
        print(json.dumps({"error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 1
    except AuditInputError as exc:
        print(json.dumps({"error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 1
    except OSError as exc:
        print(json.dumps({"error": f"寫入題目失敗：{exc}"}, ensure_ascii=False), file=sys.stderr)
        return 1
    if holdout:
        from src.common.event_store import EventStore
        EventStore(args.mode or task, project_root=Path(args.project_root).resolve()).log_activity(
            "holdout_questions_built", task=task, approval_id=args.approval, out_dir=str(out_dir),
            split_hash=manifest.get("split_hash"), questions_hash=manifest["questions_hash"],
            n_questions=manifest["n_questions_built"], evidence_level="L1",
            evidence_ref=str(out_dir / "question_manifest.json"),
            summary=f"{task} Holdout 出題（不計開封次數；計分時才算開封）")
    print(json.dumps({"out_dir": str(out_dir), "n_questions_built": manifest["n_questions_built"],
                      "n_questions_requested": manifest["n_questions_requested"],
                      "shortfalls": len(manifest["shortfalls"]), "questions_hash": manifest["questions_hash"],
                      "warnings": manifest["warnings"]}, ensure_ascii=False))
    return 0


# --- EDA（HO-06，W1-D08-03） ------------------------------------------------
# 企劃 §3.2：每局手數、每位玩家局數、棋色比例、SGF 解析與 Metadata；圖表寫明資料版本、抽樣方法與覆蓋率。
EDA_VERSION = "eda.v1"
EDA_LENGTH_BIN = 10
EDA_TOP_FIRST_MOVES = 10
EDA_FIGURES = ("fig_game_length_by_level.png", "fig_games_per_player_by_level.png", "fig_black_share_by_level.png")


def eda_game_stats(sgf_text: str) -> tuple[Any, ...] | None:
    """單局 →（手數, 首手座標, 首手執色, Root 屬性, 有無擺子, Pass 數）；無法解析為 None。模組頂層，供 ``parallel_map``。

    Root 屬性只保留白名單（``SAFE_METADATA_KEYS``）的值；其他鍵只記鍵名，不帶值出程序。
    """
    res = parse_sgf(sgf_text) if sgf_text.strip() else None
    if res is None or not res.game:
        return None
    g = res.game
    first = g.moves[0] if g.moves else None
    meta = tuple(sorted((k, v if k in SAFE_METADATA_KEYS else None) for k, v in g.metadata.items()))
    return (len(g.moves), point_to_sgf(first.point) if first and first.point is not None else None,
            first.color if first else None, meta, bool(g.setup_black or g.setup_white), sum(m.is_pass for m in g.moves))


def _quantiles(values: list[float]) -> dict[str, float] | None:
    """線性內插分位數（同 numpy 預設）；空集合回傳 None。"""
    v = sorted(values)
    n = len(v)
    if not n:
        return None

    def q(p: float) -> float:
        x = p * (n - 1)
        lo = int(x)
        hi = min(lo + 1, n - 1)
        return v[lo] + (v[hi] - v[lo]) * (x - lo)
    return {"n": n, "mean": sum(v) / n, "min": v[0], "p05": q(0.05), "p25": q(0.25), "median": q(0.5),
            "p75": q(0.75), "p95": q(0.95), "max": v[-1]}


def _eda_read(files: list[Path], limit_per_file: int | None) -> tuple[list[dict[str, Any]], list[tuple[str, str, str]], list[str]]:
    _set_csv_field_limit()
    inputs: list[dict[str, Any]] = []
    rows: list[tuple[str, str, str]] = []
    sgfs: list[str] = []
    for f in files:
        n = 0
        try:
            with f.open("r", encoding="utf-8-sig", newline="") as fh:
                for raw in csv.DictReader(fh, strict=True):
                    if limit_per_file is not None and n >= limit_per_file:
                        break
                    n += 1
                    rank = (raw.get("rank") or "").strip()
                    if rank not in RANK_TO_ID:
                        raise AuditInputError(f"{f.name} 第 {n} 列的等級 {rank!r} 不是官方十級之一（先跑 audit-train）")
                    rows.append((rank, (raw.get("player_id") or "").strip(), (raw.get("color") or "").strip()))
                    sgfs.append(raw.get("sgf_content") or "")
        except UnicodeDecodeError as exc:
            raise AuditInputError(f"{f} 不是 UTF-8：{exc}") from exc
        except csv.Error as exc:
            raise AuditInputError(f"{f} CSV 格式錯誤：{exc}") from exc
        inputs.append({"file": f.name, "sha256": file_sha256(f), "rows_read": n})
    return inputs, rows, sgfs


def _eda_splits(split_dirs: list[str], dhash: str) -> list[dict[str, Any]]:
    """切分 × 等級：每個切分的玩家數與棋局數（只讀計數，不輸出 ID）。"""
    out = []
    for s in split_dirs:
        d = Path(s)
        try:
            man = json.loads((d / "split_manifest.json").read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise AuditInputError(f"無法讀取 {d / 'split_manifest.json'}：{exc}") from exc
        games: dict[str, Counter] = defaultdict(Counter)
        players: dict[str, dict[str, set]] = defaultdict(lambda: defaultdict(set))
        try:
            with (d / "assignments.csv").open("r", encoding="utf-8", newline="") as fh:
                for r in csv.DictReader(fh):
                    games[r["partition"]][r["rank"]] += 1
                    players[r["partition"]][r["rank"]].add(r["player_id"])
        except (OSError, KeyError) as exc:
            raise AuditInputError(f"無法讀取 {d / 'assignments.csv'}：{exc}") from exc
        parts = [p for p in ("train", "pilot", "calibration", "validation", "holdout") if p in games]
        out.append({"split_dir": str(d), "task": man.get("task"), "split_hash": man.get("split_hash"),
                    "data_hash_matches": man.get("data_hash") == dhash,
                    "by_partition": {p: {lv: {"players": len(players[p][lv]), "games": games[p][lv]} for lv in LEVELS}
                                     for p in parts}})
    return out


def eda(files: list[Path], *, data_kind: str, limit_per_file: int | None = None, workers: int | None = 0,
        split_dirs: list[str] = ()) -> dict[str, Any]:
    """訓練集的聚合 EDA。只回傳計數與分布；``player_id`` 只在記憶體中用來算每位玩家的局數。"""
    inputs, rows, sgfs = _eda_read(files, limit_per_file)
    stats = parallel_map(eda_game_stats, sgfs, workers=workers)
    del sgfs
    lv_games = {lv: Counter() for lv in LEVELS}
    lengths: dict[str, list[int]] = {lv: [] for lv in LEVELS}
    hist: dict[str, Counter] = {lv: Counter() for lv in LEVELS}
    first: dict[str, Counter] = {lv: Counter() for lv in LEVELS}
    player: dict[str, dict[str, Any]] = {}
    root_keys: Counter = Counter()
    safe_values: Counter = Counter()
    facts = Counter()
    for (rank, pid, color), st in zip(rows, stats):
        lv_games[rank]["games"] += 1
        if color in ("B", "W"):
            lv_games[rank]["black_games" if color == "B" else "white_games"] += 1
        else:
            facts["illegal_color"] += 1
        p = player.setdefault(pid, {"levels": set(), "B": 0, "W": 0})
        p["levels"].add(rank)
        if color in ("B", "W"):
            p[color] += 1
        if st is None:
            lv_games[rank]["parse_failures"] += 1
            continue
        n_moves, first_pt, first_color, meta, has_setup, n_pass = st
        lengths[rank].append(n_moves)
        hist[rank][n_moves // EDA_LENGTH_BIN * EDA_LENGTH_BIN] += 1
        if first_pt:
            first[rank][first_pt] += 1
        facts["first_move_not_black"] += first_color not in (None, "b")       # sgf_parser 的執色是小寫 b／w
        for k, v in meta:
            root_keys[k] += 1
            if v is not None:
                safe_values[f"{k}[{v}]"] += 1
        facts["games_with_setup_stones"] += has_setup
        facts["passes_total"] += n_pass
        facts["games_with_pass"] += n_pass > 0
    per_player: dict[str, dict[str, list[float]]] = {lv: {"games": [], "black_share": []} for lv in LEVELS}
    same_color = {lv: Counter() for lv in LEVELS}
    r1_black = {lv: Counter() for lv in LEVELS}
    multi = 0
    for p in player.values():
        if len(p["levels"]) != 1:
            multi += 1
            continue
        lv = next(iter(p["levels"]))
        g = p["B"] + p["W"]
        if not g:
            continue
        per_player[lv]["games"].append(g)
        per_player[lv]["black_share"].append(p["B"] / g)
        for n in OFFICIAL_NUM_GAMES:
            same_color[lv][n] += max(p["B"], p["W"]) >= n
            r1_black[lv][n] += p["B"] >= R1_CANDIDATE_GAMES + n
    top = [pt for pt, _ in sum(first.values(), Counter()).most_common(EDA_TOP_FIRST_MOVES)]
    by_level = []
    for lv in LEVELS:
        n_first = sum(first[lv].values())
        by_level.append({
            "level": lv, "games": lv_games[lv]["games"], "black_games": lv_games[lv]["black_games"],
            "white_games": lv_games[lv]["white_games"], "parse_failures": lv_games[lv]["parse_failures"],
            "players": len(per_player[lv]["games"]), "game_length": _quantiles(lengths[lv]),
            "games_per_player": _quantiles(per_player[lv]["games"]),
            "black_share_per_player": _quantiles(per_player[lv]["black_share"]),
            "players_same_color_at_least": {str(n): same_color[lv][n] for n in OFFICIAL_NUM_GAMES},
            "players_black_at_least_candidates_plus_n": {str(n): r1_black[lv][n] for n in OFFICIAL_NUM_GAMES},
            "game_length_hist": {str(b): c for b, c in sorted(hist[lv].items())},
            "first_move_share": {pt: (first[lv][pt] / n_first if n_first else None) for pt in top},
        })
    all_lengths = [x for lv in LEVELS for x in lengths[lv]]
    total_first = sum(first.values(), Counter())
    n_total_first = sum(total_first.values())
    dhash = data_hash([{"file": i["file"], "sha256": i["sha256"]} for i in inputs])
    return {
        "tool": "dataset_audit.eda", "eda_version": EDA_VERSION, "generated_at": _utc_now(), "data_kind": data_kind,
        "sampling": ({"method": "full"} if limit_per_file is None else
                     {"method": "head", "limit_per_file": limit_per_file,
                      "note": "只取每檔前 N 列，非隨機抽樣，不得當成全量統計"}),
        "inputs": inputs, "data_hash": dhash, "rows_read": len(rows),
        "overall": {"games": len(rows), "players": len(player), "players_multi_level": multi,
                    "game_length": _quantiles(all_lengths), "root_property_keys": dict(root_keys),
                    "root_property_values_whitelisted": dict(safe_values.most_common(20)),
                    "first_moves_top": [{"point": pt, "count": c, "share": c / n_total_first}
                                        for pt, c in total_first.most_common(EDA_TOP_FIRST_MOVES)],
                    **{k: facts[k] for k in ("illegal_color", "first_move_not_black",
                                             "games_with_setup_stones", "passes_total", "games_with_pass")},
                    "parse_failures": sum(lv_games[lv]["parse_failures"] for lv in LEVELS)},
        "by_level": by_level,
        "splits": _eda_splits(list(split_dirs), dhash),
        "contains_ids": False,
        "note": "只含聚合（計數、分位數、分布），不含 player_id／game_id／棋譜；只陳述資料事實，不是研究結論",
    }


def _eda_footer(summary: dict[str, Any]) -> str:
    s = summary["sampling"]
    how = "full data" if s["method"] == "full" else f"head sample: first {s['limit_per_file']} rows per file (not random)"
    return (f"Source: AI CUP 2026 Go training set ({summary['data_kind']}), data_hash {summary['data_hash'][:12]}…; "
            f"{how}; coverage {summary['rows_read']:,} games read. Generated by dataset_audit eda ({EDA_VERSION}).")


def eda_figures(summary: dict[str, Any], out_dir: Path) -> list[str]:
    """三張範圍圖：每個等級一欄，粗條＝四分位距、細線＝5～95 百分位、圓點＝中位數。單一系列、不需圖例。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    surface, ink, ink2, grid, series = "#fcfcfb", "#0b0b0b", "#52514e", "#e6e5e1", "#2a78d6"
    specs = [(EDA_FIGURES[0], "Moves per game by level", "moves per game", "game_length", False, None),
             (EDA_FIGURES[1], "Games per player by level", "games per player (log scale)", "games_per_player", True, None),
             (EDA_FIGURES[2], "Share of a player's games played as Black, by level", "black share per player",
              "black_share_per_player", False, (-0.03, 1.03))]
    written = []
    for name, title, ylabel, key, log, ylim in specs:
        fig, ax = plt.subplots(figsize=(7.6, 4.0), dpi=150)
        fig.patch.set_facecolor(surface)
        ax.set_facecolor(surface)
        for x, row in enumerate(summary["by_level"]):
            q = row[key]
            if not q:
                continue
            ax.vlines(x, q["p05"], q["p95"], color=series, linewidth=2, alpha=0.45)
            ax.vlines(x, q["p25"], q["p75"], color=series, linewidth=9)
            ax.plot(x, q["median"], "o", ms=8, color=surface, mec=ink, mew=1.6, zorder=3)
            ax.annotate(f"{q['median']:.3g}", (x, q["median"]), xytext=(9, 0), textcoords="offset points",
                        va="center", fontsize=7.5, color=ink2)
        ax.set_xticks(range(len(LEVELS)), LEVELS)
        ax.set_xlabel("level (official order, weakest → strongest)", color=ink2, fontsize=9)
        ax.set_ylabel(ylabel, color=ink2, fontsize=9)
        if log:
            ax.set_yscale("log")
            ticks = [v for v in (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000) if v <= ax.get_ylim()[1]]
            ax.set_yticks(ticks, [str(v) for v in ticks])
            ax.minorticks_off()
        if ylim:
            ax.set_ylim(*ylim)
        ax.grid(axis="y", color=grid, linewidth=0.8)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(grid)
        ax.tick_params(colors=ink2, labelsize=8.5)
        ax.set_title(title, loc="left", color=ink, fontsize=11.5, pad=18)
        ax.text(0, 1.02, "bar = 25th–75th percentile · thin line = 5th–95th · dot = median (labelled)",
                transform=ax.transAxes, fontsize=8, color=ink2)
        fig.text(0.01, -0.06, "\n".join(textwrap.wrap(_eda_footer(summary), 120)), fontsize=6.5, color=ink2)
        fig.savefig(out_dir / name, facecolor=surface, bbox_inches="tight")
        plt.close(fig)
        written.append(name)
    return written


def _eda_write(summary: dict[str, Any], out_dir: Path, figures: bool) -> list[str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = [{"level": r["level"], "games": r["games"], "players": r["players"], "black_games": r["black_games"],
             "white_games": r["white_games"], "parse_failures": r["parse_failures"],
             **{f"moves_{k}": (r["game_length"] or {}).get(k) for k in ("mean", "p05", "p25", "median", "p75", "p95")},
             **{f"games_per_player_{k}": (r["games_per_player"] or {}).get(k) for k in ("mean", "p25", "median", "p75")},
             **{f"black_share_{k}": (r["black_share_per_player"] or {}).get(k) for k in ("p05", "median", "p95")},
             **{f"same_color_ge_{n}": r["players_same_color_at_least"][n] for n in r["players_same_color_at_least"]},
             **{f"black_ge_{R1_CANDIDATE_GAMES}_plus_{n}": r["players_black_at_least_candidates_plus_n"][n]
                for n in r["players_black_at_least_candidates_plus_n"]}}
            for r in summary["by_level"]]
    files = ["eda_by_level.csv", "game_length_hist.csv", "first_moves.csv", "eda_summary.json"]
    _write_csv(out_dir / files[0], rows, list(rows[0]))
    bins = sorted({int(b) for r in summary["by_level"] for b in r["game_length_hist"]})
    _write_csv(out_dir / files[1], [{"level": r["level"], **{str(b): r["game_length_hist"].get(str(b), 0) for b in bins}}
                                    for r in summary["by_level"]], ["level", *map(str, bins)])
    pts = [m["point"] for m in summary["overall"]["first_moves_top"]]
    _write_csv(out_dir / files[2], [{"level": r["level"], **{pt: r["first_move_share"].get(pt) for pt in pts}}
                                    for r in summary["by_level"]], ["level", *pts])
    written = files[:3] + (eda_figures(summary, out_dir) if figures else [])
    summary["outputs"] = written + ["eda_summary.json"]
    with (out_dir / files[3]).open("x", encoding="utf-8") as fh:
        fh.write(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    return summary["outputs"]


def _cmd_eda(args: argparse.Namespace) -> int:
    if args.limit_per_file is not None and args.limit_per_file <= 0:
        print(json.dumps({"error": "--limit-per-file 必須是正整數"}, ensure_ascii=False), file=sys.stderr)
        return 1
    try:
        out_dir = Path(args.out_dir)
        check_out_dir(out_dir)
        files = resolve_inputs(args.input)
        summary = eda(files, data_kind=args.data_kind, limit_per_file=args.limit_per_file, workers=args.workers,
                      split_dirs=args.split_dir)
        check_out_dir(out_dir)
        outputs = _eda_write(summary, out_dir, figures=not args.no_figures)
    except AuditInputError as exc:
        print(json.dumps({"error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 1
    except OSError as exc:
        print(json.dumps({"error": f"寫入 EDA 失敗：{exc}"}, ensure_ascii=False), file=sys.stderr)
        return 1
    print(json.dumps({"out_dir": str(out_dir), "rows_read": summary["rows_read"], "data_hash": summary["data_hash"],
                      "sampling": summary["sampling"]["method"], "outputs": outputs}, ensure_ascii=False))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="AI CUP 2026 資料稽核")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("audit-train", help="訓練集 Schema／去重／洩漏稽核")
    p.add_argument("--input", nargs="+", required=True, help="train_*.csv 檔案或所在目錄")
    p.add_argument("--data-kind", choices=("real", "synthetic"), required=True)
    p.add_argument("--limit-per-file", type=int, default=None)
    p.add_argument("--max-examples", type=int, default=20)
    p.add_argument("--out")
    p.add_argument("--strict", action="store_true", help="有 Schema／解析問題時以退出碼 3 結束")

    p = sub.add_parser("make-split", help="以玩家為單位的切分與 Manifest")
    p.add_argument("--input", nargs="+", required=True, help="train_*.csv 檔案或所在目錄")
    p.add_argument("--data-kind", choices=("real", "synthetic"), required=True)
    p.add_argument("--task", choices=("r1", "r2"), required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--fractions", required=True, help="例：train=0.8,validation=0.1,holdout=0.1")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--stratify", choices=("rank", "none"), default=None,
                   help="預設：r2 依等級分層，r1 不分層")
    p.add_argument("--allow-schema-issues", action="store_true")
    p.add_argument("--reserve", default=None,
                   help="R1：先保留合格玩家給評估切分，例：validation=400,holdout=400（沒有預設，由 R1 作者決定）")
    p.add_argument("--reserve-min-black-games", type=int, default=None,
                   help="R1：合格門檻＝執黑不同棋局數（官方題型 100 盤參考＋最多 20 局查詢＝120）；須與 --reserve 同時給")

    p = sub.add_parser("make-sample", help="依等級抽玩家，產生真實小樣本子集（玩家整批帶走）")
    p.add_argument("--input", nargs="+", required=True, help="train_*.csv 檔案或所在目錄")
    p.add_argument("--data-kind", choices=("real", "synthetic"), required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--players-per-level", type=int, required=True)
    p.add_argument("--min-games", type=int, default=1, help="玩家至少要有幾局才可被抽中")
    p.add_argument("--out-dir", required=True)

    p = sub.add_parser("make-questions", help="依官方題型，從某一個切分出本機評估題")
    p.add_argument("--split-dir", required=True, help="make-split 的輸出目錄")
    p.add_argument("--partition", required=True, help="從哪個切分出題（例：validation、pilot）")
    p.add_argument("--input", nargs="+", required=True, help="建立切分時用的同一批 train_*.csv")
    p.add_argument("--data-kind", choices=("real", "synthetic"), required=True)
    p.add_argument("--task", choices=("r1", "r2"), required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--num-games", default=",".join(map(str, OFFICIAL_NUM_GAMES)),
                   help="每題局數（預設官方 5,10,15,20；改動會在 Manifest 標為非官方題型）")
    p.add_argument("--max-questions-per-player", type=int, default=1)
    p.add_argument("--n-questions", type=int, help="R2：總題數（須為題型數的倍數）")
    p.add_argument("--level-balance", choices=LEVEL_BALANCES, help="R2：等級比例（必填，沒有預設）")
    p.add_argument("--n-pools", type=int, default=1, help="R1：互斥候選池數")
    p.add_argument("--pool-size", type=int, default=R1_POOL_SIZE)
    p.add_argument("--candidate-games", type=int, default=R1_CANDIDATE_GAMES)
    p.add_argument("--questions-per-pool", type=int, default=None, help="R1：每池題數（預設＝池大小）")
    p.add_argument("--workers", type=workers_arg, default=0, help="解析棋局的程序數（0＝自動；只影響速度，不影響題目）")
    p.add_argument("--approval", help="--partition holdout 時必填：批准 ID（approves 含 holdout；出題不計開封次數）")
    p.add_argument("--mode", choices=("R1", "R2", "JOINT"), help="批准所在命名空間（預設與 --task 相同）")
    p.add_argument("--project-root", default=str(PROJECT_ROOT), help="讀寫紀錄的專案根目錄（測試用）")
    p = sub.add_parser("eda", help="依等級彙整手數、玩家局數、執色、SGF 屬性與首手分布（只輸出聚合）")
    p.add_argument("--input", nargs="+", required=True, help="train_*.csv 檔案或所在目錄")
    p.add_argument("--data-kind", choices=("real", "synthetic"), required=True)
    p.add_argument("--out-dir", required=True, help="必須不存在或為空（不覆寫）")
    p.add_argument("--limit-per-file", type=int, default=None, help="只取每檔前 N 列（head 抽樣，報告會標明）")
    p.add_argument("--split-dir", action="append", default=[], help="另彙整這個切分的切分 × 等級（可重複）")
    p.add_argument("--workers", type=workers_arg, default=0, help="解析棋局的程序數（0＝自動；只影響速度，不影響結果）")
    p.add_argument("--no-figures", action="store_true", help="不畫圖（只寫聚合）")
    args = ap.parse_args(argv)

    if args.cmd == "eda":
        return _cmd_eda(args)
    if args.cmd == "make-split":
        return _cmd_make_split(args)
    if args.cmd == "make-questions":
        return _cmd_make_questions(args)
    if args.cmd == "make-sample":
        return _cmd_make_sample(args)

    if args.limit_per_file is not None and args.limit_per_file <= 0:
        print(json.dumps({"error": "--limit-per-file 必須是正整數"}, ensure_ascii=False), file=sys.stderr)
        return 1
    try:
        files = resolve_inputs(args.input)
        if args.out:
            ensure_out_not_input(Path(args.out), files)
        report = audit_train(files, args.data_kind, args.limit_per_file, args.max_examples)
    except AuditInputError as exc:
        print(json.dumps({"error": str(exc)}, ensure_ascii=False, indent=2), file=sys.stderr)
        return 1

    text = json.dumps(report, ensure_ascii=False, indent=2)
    if args.out:
        try:
            Path(args.out).write_text(text, encoding="utf-8")
        except OSError as exc:
            print(json.dumps({"error": f"無法寫入 {args.out}：{exc}"}, ensure_ascii=False), file=sys.stderr)
            return 1
        print(f"已寫入 {args.out}")
    else:
        print(text)

    if args.strict:
        fails = strict_failures(report)
        if fails:
            print(json.dumps({"strict_failures": fails}, ensure_ascii=False), file=sys.stderr)
            return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
