"""跨作者紀錄同步：把本機 `exp/<ns>/` 的小型權威紀錄匯出到進 Git 的 `records/<ns>/`（APR-20261013-04）。
R1、R2 是不同作者、不同電腦，只能透過 GitHub（private repo）溝通。`exp/` 不進 Git——Session 進行中
所以改成：
* **收工時匯出**：只匯出**自己模式**的命名空間（單一 Writer），內容是 tasks／activity／registry／submissions、
  審查五件套與收工報告。大型或含官方 ID 的檔案（Checkpoint、Run 預測、R2→R1 Artifact）不在此列，走 GitHub Release。
* **ID 一律遮蔽**：匯出的副本把訓練集 `player_id`（與真實 8,007 位玩家清單比對）、官方 `game_id`（`g_` + 7 位數字）、
  雜湊型測試集候選玩家 ID（`pub_p_`／`priv_p_` 後接 ≥ 8 位十六進位）換成 ``<player_id>`` 等佔位字並計數。
  工具日誌難免帶到 ID，整批拒絕不可行；本機原始證據不動，只遮蔽副本。
* **棋譜拒絕（整批、不寫任何檔）**：≥ ``MIN_SGF_MOVES`` 個落子記號密集出現（相鄰間距 ≤ ``SGF_MAX_GAP`` 字元，
  中間夾任何屬性或空白都算）即視為棋譜原文；
  無法乾淨遮蔽。審查紀錄常引用 1～2 手的合成片段（如 ``(;SZ[19];B[aa])``），所以設門檻；官方棋局最少 100 手。
  遮蔽後若在 JSON 字串解碼後仍出現 ID（例如被跳脫），也拒絕。候選 ID 的實際格式待 2026-11-04 測試集發布後核對。
* **防的是意外外洩，不是刻意規避**：本檢查不是沙箱。
* **其他檢查**：
  - JSONL 只能追加：`records/` 既有內容必須是新內容的前綴；
  - 其他既有檔案不得改寫（審查紀錄與收工報告寫定後就是歷史）。
本模組不呼叫 git；commit／push 由作者批准後自行執行（§9.2）。
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable

RECORDS_VERSION = "records.v1"

# 模式 → 本機命名空間目錄 → records 目錄（相對專案根）
NAMESPACES: dict[str, tuple[str, str]] = {
    "W1": ("exp/common/week1", "records/common/week1"),
    "R1": ("exp/t1", "records/t1"),
    "R2": ("exp/t2", "records/t2"),
    "JOINT": ("exp/joint", "records/joint"),
}

# 匯出的檔案（相對命名空間）。glob 樣式；不在清單內的一律不匯出。
# Job ID 與審查結論已在審查紀錄檔，Guard 讀的是本機 exp/ 的原始 log。已匯出的舊檔不受影響。
EXPORT_PATTERNS: tuple[str, ...] = (
    "tasks.jsonl", "activity.jsonl", "registry.jsonl", "submissions.jsonl",
    "CHANGELOG.md", "lessons.md",
    "reviews/*/review_request.md", "reviews/*/codex_result.md", "reviews/*/review_decision.json",
    "reviews/*/verification.json", "reviews/*/gate_result.json",
    "sessions/*/start_check.json", "sessions/*/end_check.json", "sessions/*/end_report.md",
)

MIN_SGF_MOVES = 10

# 節點間允許空白／換行（合法 SGF 排版），否則排版過的整盤棋會漏抓。
# 落子記號：B／W 後接 0～2 個座標字母的中括號，前面不能緊貼英文字母（避免把 `LB[`、`AB[` 當落子）。
# 判定「棋譜」不靠逐一列舉 SGF 屬性語法（註解、多值屬性……），而是看落子記號是否**密集出現**：
# 連續 MIN_SGF_MOVES 個落子、彼此相距都不超過 SGF_MAX_GAP 個字元。
_MOVE = re.compile(r"(?<![A-Za-z])[BW]\s*\[[a-s]{0,2}\]")
SGF_MAX_GAP = 300

# 只能追加的檔：事件 JSONL 與累積型筆記。其餘（審查紀錄、收工報告）寫定後不可改寫。
APPEND_ONLY_NAMES = frozenset({"CHANGELOG.md", "lessons.md"})
# 邊界不用 \b：底線與中文都算「字元」，`player_<id>`、`玩家<id>的` 會漏抓。改以「前後不是英數／十六進位」界定。
_GAME_ID = re.compile(r"(?<![0-9A-Za-z])g_\d{7}(?!\d)")
_CANDIDATE_ID = re.compile(r"(?<![0-9A-Za-z])(?:pub|priv)_p_[0-9a-f]{8,}(?![0-9a-f])")
_HEX16 = re.compile(r"(?<![0-9a-fA-F])[0-9a-f]{16}(?![0-9a-fA-F])")


class RecordsError(RuntimeError):
    """匯出被拒（洩漏、改寫歷史、設定錯誤）。"""


@dataclass
class ExportPlan:
    mode: str
    files: list[tuple[Path, Path, bytes]] = field(default_factory=list)   # (來源, 目的, 遮蔽後內容)
    redactions: dict[str, int] = field(default_factory=dict)
    unchanged: list[str] = field(default_factory=list)
    problems: list[str] = field(default_factory=list)


def load_training_player_ids(training_dir: str | Path) -> set[str]:
    """讀官方訓練集的 player_id 集合（只讀第一欄）。找不到檔案即拋例外——不可在沒有檢查依據時放行。"""
    files = sorted(Path(training_dir).glob("train_*.csv"))
    if not files:
        raise RecordsError(f"{training_dir} 底下沒有 train_*.csv，無法檢查紀錄是否含官方 player_id")
    csv.field_size_limit(1 << 30)
    ids: set[str] = set()
    for f in files:
        with f.open(encoding="utf-8", newline="") as fh:
            reader = csv.reader(fh)
            header = next(reader)
            col = header.index("player_id")
            for row in reader:
                ids.add(row[col])
    return ids


def _json_strings(obj: object) -> list[str]:
    if isinstance(obj, str):
        return [obj]
    if isinstance(obj, dict):
        return [s for k, v in obj.items() for s in _json_strings(k) + _json_strings(v)]
    if isinstance(obj, list):
        return [s for v in obj for s in _json_strings(v)]
    return []


def _decoded_views(text: str) -> list[str]:
    """JSON／JSONL 內的字串值解碼後的內容：序列化會把換行變成 ``\\n``，不解碼就會漏抓排版過的棋譜。"""
    views: list[str] = []
    try:
        views += _json_strings(json.loads(text))
    except (json.JSONDecodeError, ValueError):
        for line in text.splitlines():
            try:
                views += _json_strings(json.loads(line))
            except (json.JSONDecodeError, ValueError):
                continue
    return views


def scan_text(text: str, player_ids: set[str]) -> list[str]:
    """回傳洩漏種類（不回傳內容本身，避免把洩漏的 ID 再寫進錯誤訊息或紀錄）。

    原文與 JSON 字串值解碼後的內容都會檢查。
    """
    hits: list[str] = []
    for view in [text] + _decoded_views(text):
        for h in _scan_one(view, player_ids):
            if h not in hits:
                hits.append(h)
    return hits


def _has_sgf_run(text: str) -> bool:
    run, last = 0, None
    for m in _MOVE.finditer(text):
        run = run + 1 if last is not None and m.start() - last <= SGF_MAX_GAP else 1
        if run >= MIN_SGF_MOVES:
            return True
        last = m.end()
    return False


def redact(text: str, player_ids: set[str]) -> tuple[str, dict[str, int]]:
    """把 ID 換成佔位字，回傳 (遮蔽後文字, 各類計數)。"""
    counts = {"player_id": 0, "game_id": 0, "candidate_id": 0}

    def _pid(m: re.Match[str]) -> str:
        if m.group(0) in player_ids:
            counts["player_id"] += 1
            return "<player_id>"
        return m.group(0)

    def _sub(kind: str, rx: re.Pattern[str], t: str) -> str:
        new, n = rx.subn(f"<{kind}>", t)
        counts[kind] += n
        return new

    text = _HEX16.sub(_pid, text)
    text = _sub("game_id", _GAME_ID, text)
    text = _sub("candidate_id", _CANDIDATE_ID, text)
    return text, counts


def _scan_one(text: str, player_ids: set[str]) -> list[str]:
    hits = []
    if _has_sgf_run(text):
        hits.append("棋譜原文")
    if _GAME_ID.search(text):
        hits.append("官方 game_id")
    if _CANDIDATE_ID.search(text):
        hits.append("測試集候選玩家 ID")
    if any(tok in player_ids for tok in _HEX16.findall(text)):
        hits.append("訓練集 player_id")
    return hits


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def plan_export(root: str | Path, mode: str, player_ids: set[str]) -> ExportPlan:
    """計算要匯出哪些檔，並做全部檢查。有任何問題時 ``problems`` 非空，呼叫端不得寫檔。"""
    if mode not in NAMESPACES:
        raise RecordsError(f"未知模式 {mode!r}；只有 {sorted(NAMESPACES)}")
    root = Path(root)
    src_rel, dst_rel = NAMESPACES[mode]
    src_dir, dst_dir = root / src_rel, root / dst_rel
    plan = ExportPlan(mode)
    plan.redactions = {"player_id": 0, "game_id": 0, "candidate_id": 0}
    if not src_dir.is_dir():
        plan.problems.append(f"{src_rel} 不存在，沒有可匯出的紀錄")
        return plan
    seen: set[Path] = set()
    for pat in EXPORT_PATTERNS:
        for src in sorted(src_dir.glob(pat)):
            if not src.is_file() or src.is_symlink() or src in seen:
                continue
            seen.add(src)
            rel = src.relative_to(src_dir)
            dst = dst_dir / rel
            try:
                text = src.read_text(encoding="utf-8")
            except UnicodeDecodeError:
                plan.problems.append(f"{src_rel}/{rel}：不是 UTF-8 文字檔")
                continue
            red, counts = redact(text, player_ids)
            leaks = scan_text(red, player_ids)           # 遮蔽後仍有（棋譜、或跳脫後才現形的 ID）→ 拒絕
            if leaks:
                plan.problems.append(f"{src_rel}/{rel}：含 {'、'.join(leaks)}，拒絕匯出")
                continue
            for k, v in counts.items():
                plan.redactions[k] += v
            new = red.encode("utf-8")
            if dst.exists():
                old = dst.read_bytes()
                if old == new:
                    plan.unchanged.append(str(rel))
                    continue
                if src.suffix == ".jsonl" or src.name in APPEND_ONLY_NAMES:
                    if not new.startswith(old):
                        plan.problems.append(f"{src_rel}/{rel}：與 {dst_rel}/{rel} 不是追加關係（歷史被改寫或刪除），拒絕匯出")
                        continue
                else:
                    plan.problems.append(f"{dst_rel}/{rel} 已存在且內容不同；審查紀錄與報告寫定後不得改寫")
                    continue
            plan.files.append((src, dst, new))
    return plan


def export(root: str | Path, mode: str, player_ids: set[str]) -> ExportPlan:
    """執行匯出。檢查不過整批拒絕（不寫任何檔）。"""
    plan = plan_export(root, mode, player_ids)
    if plan.problems:
        raise RecordsError("；".join(plan.problems))
    for _src, dst, data in plan.files:
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(dst.name + ".tmp")
        tmp.write_bytes(data)
        tmp.replace(dst)
    return plan


def check_texts(items: Iterable[tuple[str, bytes]], player_ids: set[str]) -> list[str]:
    """檢查 ``(標籤, 內容)``；標籤例如 ``records/t1/tasks.jsonl（index）``。"""
    out = []
    for label, data in items:
        try:
            leaks = scan_text(data.decode("utf-8"), player_ids)
        except UnicodeDecodeError:
            leaks = ["非 UTF-8 內容"]
        if leaks:
            out.append(f"{label}：{'、'.join(leaks)}")
    return out


def check_tracked(root: str | Path, paths: Iterable[str], player_ids: set[str]) -> list[str]:
    """檢查工作樹中這些檔案的內容（缺檔略過；暫存區內容由呼叫端另以 ``check_texts`` 檢查）。"""
    root = Path(root)
    return check_texts(((rel, (root / rel).read_bytes()) for rel in paths if (root / rel).is_file()), player_ids)
