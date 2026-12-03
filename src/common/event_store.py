"""權威事件紀錄：單一 Writer、追加式、跨機去重。

依 PROJECT_PLAN.md §2.3 / §7.2：
  * 任務狀態、活動紀錄、模型數值、提交紀錄在**事件發生時**寫入。
  * 歷史 JSONL 事件**只能追加**，不得覆寫舊分數。
  * 跨機匯入時按 ``event_id`` 去重；遇相同 ID 不同內容**隔離衝突**。
  * 摘要（snapshot / summary / TODO）只能從這些來源重建，不可手動改寫。

本模組是唯一的 JSONL 寫入點。不要在其他地方手寫 ``open(..., 'a')``。
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import socket
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Iterator

# --- 命名空間 ---------------------------------------------------------------
# W1 工程紀錄與各任務研究紀錄分開，互不污染（§2.3）。
NAMESPACES = {
    "W1": "common/week1",
    "R1": "t1",
    "R2": "t2",
    "JOINT": "joint",
}

# --- 受控字彙 ---------------------------------------------------------------
# 工作狀態與驗收狀態是**兩個分開的欄位**（§0.4），不可互相替代。
TASK_STATUSES = frozenset(
    {"not_started", "in_progress", "review_pending", "completed", "blocked", "failed"}
)
VERIFICATION_STATUSES = frozenset({"PASS", "WARN", "FAIL", "UNVERIFIED"})
EVIDENCE_LEVELS = frozenset({"L0", "L1", "L2", "L3", "Official", "mock", "example_only"})
# registry 只收**真實評估**的模型數值（§2.3：真正完成該次評估並有對應預測及版本證據後）。
# L0/L1 是骨架與合成測試，mock/example_only 更不用說——都不是模型績效。
REGISTRY_EVIDENCE = frozenset({"L2", "L3", "Official"})
# §2.4：所有實驗都要記這些來源欄位；來源未知時填 null 並標原因，不編造。
REGISTRY_PROVENANCE_KEYS = (
    "run_id", "metric_version", "data_hash", "split_hash", "config_hash", "seed",
)

# 只屬於「這一筆事件」的欄位，不沿用到 Task 現況。
EVENT_SCOPED_KEYS = frozenset({
    "event_id", "timestamp", "action", "status", "actor", "source_host",
    "mode", "project_task_id", "claude_task_id", "claude_session_id",
})

ACTIVITY_REQUIRED = ("event_id", "timestamp", "source_host", "actor", "mode", "action")

# 錯誤的「已解決」以**另一筆追加事件**表示，絕不改寫原錯誤事件（§2.3 只能追加）。
# 解決事件的 action 本身含 "error"，判定錯誤事件時必須排除它，否則每次解決都會產生一筆新的「錯誤」。
ERROR_RESOLVED_ACTION = "error_resolved"
ERROR_RESOLVED_REQUIRED = ("resolves_event_id", "resolution", "evidence_ref")


def is_error_action(action: Any) -> bool:
    """activity 事件是否代表一筆錯誤（action 含 error 或 failed，解決事件除外）。"""
    a = str(action or "")
    return a != ERROR_RESOLVED_ACTION and ("error" in a or "failed" in a)
TASK_REQUIRED = ("event_id", "timestamp", "source_host", "actor", "mode", "action",
                 "project_task_id", "status")

_STREAMS = {
    "activity": "activity.jsonl",
    "tasks": "tasks.jsonl",
    "registry": "registry.jsonl",
    "submissions": "submissions.jsonl",
}


class EventStoreError(RuntimeError):
    """事件寫入違反紀律時拋出；絕不默默放行。"""


@dataclass
class AppendResult:
    """一次寫入嘗試的結果。``appended`` 為 False 時代表去重或衝突隔離。"""

    status: str  # appended | duplicate_ignored | conflict_isolated
    event_id: str
    stream: str
    content_hash: str
    appended: bool
    detail: str = ""
    conflict_path: str | None = None


@dataclass
class ImportReceipt:
    """多機 activity.partial.jsonl 匯入收據（§4.3）。"""

    source: str
    total: int = 0
    appended: int = 0
    duplicate_ignored: int = 0
    conflict_isolated: int = 0
    rejected: int = 0
    conflicts: list[str] = field(default_factory=list)
    rejections: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "total": self.total,
            "appended": self.appended,
            "duplicate_ignored": self.duplicate_ignored,
            "conflict_isolated": self.conflict_isolated,
            "rejected": self.rejected,
            "conflicts": self.conflicts,
            "rejections": self.rejections,
            "imported_at": utc_now(),
            "source_host": socket.gethostname(),
        }


# --- 小工具 -----------------------------------------------------------------

def utc_now() -> str:
    """ISO8601 UTC 時間字串（毫秒精度）。所有事件用同一個時間來源。

    用毫秒而非秒：同一秒內連續寫入的事件若時間戳相同，排序就得靠別的鍵，
    而唯一可靠的次序是「追加順序」（見 rebuild_task_states 的穩定排序）。
    """
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def _parse_ts(value: Any) -> datetime | None:
    """事件時間戳 → 帶時區的 datetime；無法解析回傳 None（沒有時區視為 UTC）。"""
    try:
        dt = datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    except ValueError:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def _strictly_after(ts: str, existing: list[dict[str, Any]]) -> str:
    """``ts`` 不晚於事件流中已有的最大時間戳時，改為「最大值＋1 毫秒」；否則原樣回傳。

    WSL2 的牆鐘在負載下會往回跳（實測約每 32 秒退 0.85 秒，CR-20261018-02）：不夾住的話，
    1 秒內連續寫入的兩筆事件可能時間戳倒退，``rebuild_task_states`` 依時間戳排序就會重建出錯的狀態。
    """
    latest = max((t for t in (_parse_ts(e.get("timestamp")) for e in existing) if t is not None), default=None)
    cur = _parse_ts(ts)
    if latest is None or cur is None or cur > latest:
        return ts
    return (latest + timedelta(milliseconds=1)).astimezone(timezone.utc).isoformat(
        timespec="milliseconds").replace("+00:00", "Z")


def new_event_id(prefix: str = "EVT") -> str:
    """產生全域唯一事件 ID。跨機不碰撞，所以可直接用於去重。"""
    return f"{prefix}-{uuid.uuid4().hex[:16]}"


def canonical_hash(event: dict[str, Any]) -> str:
    """事件內容的正規化 SHA-256。同 ID 不同 Hash 即為衝突。"""
    payload = json.dumps(event, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@contextmanager
def _exclusive_lock(lock_path: Path) -> Iterator[None]:
    """跨程序單一 Writer 鎖。用 flock，不用自製 PID 檔。"""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o644)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    out: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise EventStoreError(f"{path}:{lineno} 不是合法 JSON：{exc}") from exc
    return out


# --- 主體 -------------------------------------------------------------------

class EventStore:
    """單一命名空間（W1 / R1 / R2 / JOINT）的權威事件存取。"""

    def __init__(self, mode: str, project_root: str | os.PathLike[str] | None = None):
        if mode not in NAMESPACES:
            raise EventStoreError(
                f"未知模式 {mode!r}；合法值：{sorted(NAMESPACES)}"
            )
        self.mode = mode
        root = Path(project_root) if project_root is not None else Path(__file__).resolve().parents[2]
        self.project_root = root
        self.base = root / "exp" / NAMESPACES[mode]
        self.base.mkdir(parents=True, exist_ok=True)

    # -- 路徑 --
    def stream_path(self, stream: str) -> Path:
        if stream not in _STREAMS:
            raise EventStoreError(f"未知事件流 {stream!r}；合法值：{sorted(_STREAMS)}")
        return self.base / _STREAMS[stream]

    @property
    def conflicts_dir(self) -> Path:
        return self.base / "conflicts"

    @property
    def receipts_path(self) -> Path:
        return self.base / "merge_receipts.jsonl"

    # -- 驗證 --
    def _validate(self, stream: str, event: dict[str, Any]) -> None:
        required = TASK_REQUIRED if stream == "tasks" else ACTIVITY_REQUIRED
        missing = [k for k in required if event.get(k) in (None, "")]
        if missing:
            raise EventStoreError(f"{stream} 事件缺少必填欄位：{missing}")

        if event["mode"] != self.mode:
            raise EventStoreError(
                f"事件 mode={event['mode']!r} 與本 store mode={self.mode!r} 不符；"
                "R1／R2 資料不得寫入彼此或 W1 的命名空間"
            )

        if stream != "activity" and event.get("action") == ERROR_RESOLVED_ACTION:
            raise EventStoreError(f"{ERROR_RESOLVED_ACTION} 只能寫入 activity 串流")
        if stream == "activity" and event["action"] == ERROR_RESOLVED_ACTION:
            missing_res = [k for k in ERROR_RESOLVED_REQUIRED
                           if not isinstance(event.get(k), str) or not event[k].strip()]
            if missing_res:
                raise EventStoreError(
                    f"{ERROR_RESOLVED_ACTION} 事件缺少 {missing_res}：解決錯誤必須指明是哪一筆、"
                    "為什麼算解決、證據在哪，不可只寫一句「已解決」"
                )

        if stream == "tasks" and event["status"] not in TASK_STATUSES:
            raise EventStoreError(
                f"非法工作狀態 {event['status']!r}；合法值：{sorted(TASK_STATUSES)}"
            )

        vs = event.get("verification_status")
        if vs is not None and vs not in VERIFICATION_STATUSES:
            raise EventStoreError(
                f"非法驗收狀態 {vs!r}；合法值：{sorted(VERIFICATION_STATUSES)}"
            )

        lvl = event.get("evidence_level")
        if lvl is not None and lvl not in EVIDENCE_LEVELS:
            raise EventStoreError(
                f"非法證據層級 {lvl!r}；合法值：{sorted(EVIDENCE_LEVELS)}"
            )

        # 只有真實評估結果能進 registry（§2.3／§7.2）。
        if stream == "registry":
            if lvl not in REGISTRY_EVIDENCE:
                raise EventStoreError(
                    f"evidence_level={lvl!r} 不得寫入 registry.jsonl。"
                    f"registry 只收真實評估（{sorted(REGISTRY_EVIDENCE)}）："
                    "L0／L1 是骨架與合成測試、mock／example_only 是示例，都不是模型績效。"
                    "合成結果請寫 activity.jsonl 並標明層級。"
                )
            missing_prov = [k for k in REGISTRY_PROVENANCE_KEYS if k not in event]
            if missing_prov:
                raise EventStoreError(
                    f"registry 事件缺少來源欄位 {missing_prov}（§2.4）。"
                    "這些欄位必須存在；確實未知時填 null 並在 provenance_note 說明原因，不得省略。"
                )
            nulls = [k for k in REGISTRY_PROVENANCE_KEYS if event.get(k) is None]
            if nulls and not event.get("provenance_note"):
                raise EventStoreError(
                    f"registry 事件的 {nulls} 為 null，必須在 provenance_note 說明原因（§2.4："
                    "來源未知時填 null 並標原因，不編造 Hash）"
                )

        # 標成 completed 必須同時有驗收證據（§0.4：符合層級且附證據才算完成）。
        if stream == "tasks" and event["status"] == "completed":
            if event.get("verification_status") != "PASS":
                raise EventStoreError(
                    "status=completed 需要 verification_status=PASS；"
                    f"目前為 {event.get('verification_status')!r}"
                )
            if not event.get("evidence_refs"):
                raise EventStoreError("status=completed 需要非空的 evidence_refs")

    # -- 寫入 --
    def append(self, stream: str, event: dict[str, Any]) -> AppendResult:
        """追加一筆事件。相同 ``event_id`` 內容相同→去重；內容不同→隔離衝突。

        **冪等的前提是傳入完整事件**：缺 ``timestamp``／``source_host`` 時本方法會以
        「現在」補上，於是同一筆事件重送兩次會得到不同的內容雜湊，被判為衝突而非重複。
        要重送（例如多機匯入、重試）請傳回**先前寫入的那一筆完整事件**；
        ``import_partial()`` 正是因此拒收缺這些欄位的匯入資料。

        本方法代填的時間戳會夾到「晚於事件流已有的最大時間戳」（見 ``_strictly_after``）；呼叫端自帶的時間戳不改。
        """
        return self._append(stream, event, monotonic=False)

    def _append(self, stream: str, event: dict[str, Any], *, monotonic: bool) -> AppendResult:
        """``monotonic=True``：時間戳是本模組產生的（``log_*``），寫入時保證嚴格遞增。"""
        path = self.stream_path(stream)
        event = dict(event)
        # 記住哪些欄位是我們代填的。重送既有 event_id 時，代填會讓內容雜湊隨時鐘變動，
        # 導致「重複」或「衝突」由運氣決定——那是不可接受的不確定性。
        server_filled = [k for k in ("timestamp", "source_host") if not event.get(k)]
        event.setdefault("timestamp", utc_now())
        event.setdefault("source_host", socket.gethostname())
        event.setdefault("mode", self.mode)
        self._validate(stream, event)
        # 只調整本模組產生的時間戳：匯入與冪等重送的事件必須保持原內容，否則去重會變成衝突。
        adjustable = monotonic or "timestamp" in server_filled

        chash = canonical_hash(event)
        eid = event["event_id"]

        with _exclusive_lock(self.base / ".writer.lock"):
            rows = _read_jsonl(path)
            existing = {e.get("event_id"): e for e in rows}
            prior = existing.get(eid)
            if prior is not None:
                if server_filled:
                    # 確定性行為：event_id 已存在，而這筆缺了 timestamp／source_host。
                    # 不比對雜湊（那會讓結果取決於是否落在同一毫秒），一律隔離。
                    cpath = self._isolate_conflict(stream, eid, prior, event)
                    return AppendResult(
                        "conflict_isolated", eid, stream, chash, False,
                        f"event_id 已存在，但這筆缺少 {server_filled}，由本機代填。"
                        "無法判定是否為同一事件，已隔離；要冪等重送請附上原始完整事件。",
                        conflict_path=str(cpath),
                    )
                if canonical_hash(prior) == chash:
                    return AppendResult(
                        "duplicate_ignored", eid, stream, chash, False,
                        "相同 event_id 與相同內容，冪等忽略",
                    )
                cpath = self._isolate_conflict(stream, eid, prior, event)
                return AppendResult(
                    "conflict_isolated", eid, stream, chash, False,
                    "相同 event_id 但內容不同；已隔離，未寫入主事件流",
                    conflict_path=str(cpath),
                )
            if adjustable:
                event["timestamp"] = _strictly_after(event["timestamp"], rows)
                chash = canonical_hash(event)
            with path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(event, ensure_ascii=False, sort_keys=True) + "\n")
        return AppendResult("appended", eid, stream, chash, True)

    def _isolate_conflict(
        self, stream: str, event_id: str, existing: dict[str, Any], incoming: dict[str, Any]
    ) -> Path:
        self.conflicts_dir.mkdir(parents=True, exist_ok=True)
        stamp = utc_now().replace(":", "").replace("-", "")
        cpath = self.conflicts_dir / f"{stream}__{event_id}__{stamp}.json"
        cpath.write_text(
            json.dumps(
                {
                    "reason": "same_event_id_different_content",
                    "stream": stream,
                    "event_id": event_id,
                    "detected_at": utc_now(),
                    "detected_on_host": socket.gethostname(),
                    "existing": existing,
                    "existing_hash": canonical_hash(existing),
                    "incoming": incoming,
                    "incoming_hash": canonical_hash(incoming),
                },
                ensure_ascii=False,
                indent=2,
                sort_keys=True,
            ),
            encoding="utf-8",
        )
        return cpath

    # 常用捷徑
    def log_activity(self, action: str, **fields: Any) -> AppendResult:
        auto_ts = "timestamp" not in fields
        event = {
            "event_id": fields.pop("event_id", new_event_id("ACT")),
            "timestamp": utc_now(),
            "actor": fields.pop("actor", "claude"),
            "mode": self.mode,
            "action": action,
        }
        event.update(fields)
        return self._append("activity", event, monotonic=auto_ts)

    def log_task(self, project_task_id: str, action: str, status: str, **fields: Any) -> AppendResult:
        auto_ts = "timestamp" not in fields
        event = {
            "event_id": fields.pop("event_id", new_event_id("TSK")),
            "timestamp": utc_now(),
            "actor": fields.pop("actor", "claude"),
            "mode": self.mode,
            "action": action,
            "project_task_id": project_task_id,
            "status": status,
        }
        event.update(fields)
        return self._append("tasks", event, monotonic=auto_ts)

    def resolve_error(self, error_event_id: str, resolution: str, evidence_ref: str,
                      **fields: Any) -> AppendResult:
        """把一筆既有錯誤標為已解決（追加 ``error_resolved`` 事件，不改寫原事件）。

        只接受**本命名空間 activity 裡確實存在的錯誤事件**：引用打錯或指向非錯誤事件，
        會讓錯誤清單看似乾淨而實際什麼都沒解決，所以直接拒絕。
        （跨機匯入的解決事件不經過這裡；其目標若不存在，重建時只會被列為 unmatched，不會隱藏任何錯誤。）
        """
        target = next((e for e in self.read("activity") if e.get("event_id") == error_event_id), None)
        if target is None:
            raise EventStoreError(f"找不到 event_id={error_event_id!r} 的 activity 事件，無從標記已解決")
        if not is_error_action(target.get("action")):
            raise EventStoreError(
                f"event_id={error_event_id!r} 的 action={target.get('action')!r} 不是錯誤事件，不能標記已解決")
        if target.get("mode") != self.mode:   # pragma: no cover - _validate 已保證同命名空間
            raise EventStoreError("不得解決其他命名空間的錯誤")
        return self.log_activity(
            ERROR_RESOLVED_ACTION,
            resolves_event_id=error_event_id,
            resolution=resolution,
            evidence_ref=evidence_ref,
            project_task_id=fields.pop("project_task_id", target.get("project_task_id")),
            **fields,
        )

    # -- 讀取與重建 --
    def read(self, stream: str) -> list[dict[str, Any]]:
        return _read_jsonl(self.stream_path(stream))

    def rebuild_task_states(self) -> dict[str, dict[str, Any]]:
        """從追加式事件重建每個 Task 的現況（§2.3：摘要只能從來源重建）。"""
        states: dict[str, dict[str, Any]] = {}
        # 穩定排序：主鍵是時間戳，同時間戳則**保留追加順序**。本機寫入的時間戳嚴格遞增（``_strictly_after``），
        # 所以牆鐘往回跳也不會讓同一台電腦先後寫的事件顛倒；跨機匯入的事件保留原時間戳。
        # 絕不可用 event_id 當次序鍵——它是隨機 UUID，會把 task_created 排到狀態事件之後。
        for ev in sorted(self.read("tasks"), key=lambda e: e.get("timestamp", "")):
            tid = ev["project_task_id"]
            cur = states.setdefault(
                tid,
                {
                    "project_task_id": tid,
                    "status": "not_started",
                    "verification_status": "UNVERIFIED",
                    "evidence_level": None,
                    "evidence_refs": [],
                    "claude_task_ids": [],
                    "claude_task_mappings": [],
                    "allowed_paths": [],
                    "history": [],
                },
            )
            cur["status"] = ev["status"]
            # 欄位沿用採**反向排除**：除了「屬於單一事件本身」的欄位以外，
            # 其他欄位最後一次出現的值都會沿用到現況。
            #
            # 原本用白名單，結果同一類 bug 連續出現三次（approval_id、goal、
            # requires_approval 都因為沒列進白名單而在重建時消失，其中 approval_id
            # 會讓 Guard 靜默忽略人工批准證據）。新增欄位時不該還要記得改這裡。
            for key, val in ev.items():
                if key in EVENT_SCOPED_KEYS or val in (None, "", []):
                    continue
                cur[key] = val
            ctid = ev.get("claude_task_id")
            if ctid:
                if ctid not in cur["claude_task_ids"]:
                    cur["claude_task_ids"].append(ctid)
                # §5.4：映射的鍵是 (claude_session_id, claude_task_id)，不是單獨的 task_id。
                pair = {"claude_session_id": ev.get("claude_session_id"),
                        "claude_task_id": ctid}
                if pair not in cur["claude_task_mappings"]:
                    cur["claude_task_mappings"].append(pair)
            cur["history"].append(
                {
                    "timestamp": ev.get("timestamp"),
                    "action": ev.get("action"),
                    "status": ev["status"],
                    "event_id": ev.get("event_id"),
                }
            )
        return states

    def resolve_claude_task_id(
        self, claude_task_id: str, claude_session_id: str | None = None
    ) -> list[str]:
        """(claude_session_id, claude_task_id) → 專案 Task ID（§5.4）。

        ``claude_task_id`` 絕不等於專案 Task ID，而且**同一個 task_id 可能在不同
        session 被重複使用**；只比對 task_id 會把舊 Task 的舊審查證據套到新工作上。
        傳入 ``claude_session_id`` 時只接受同時匹配的映射；建立映射時沒記
        session id 的舊資料**不會**被匹配（fail-closed）。
        """
        hits = []
        for tid, st in self.rebuild_task_states().items():
            if claude_session_id is None:
                if claude_task_id in st["claude_task_ids"]:
                    hits.append(tid)
                continue
            for m in st.get("claude_task_mappings", []):
                if (m.get("claude_task_id") == claude_task_id
                        and m.get("claude_session_id") == claude_session_id):
                    hits.append(tid)
                    break
        return hits

    # -- 從權威事件重建摘要（§2.3：摘要只能從來源重建，不可手動改寫） --
    def rebuild_snapshot(self) -> dict[str, Any]:
        """產生 progress_snapshot 的內容。純函式性質：同樣的事件得同樣的快照。"""
        tasks = self.rebuild_task_states()
        activity = self.read("activity")
        by_status: dict[str, list[str]] = {}
        for tid, st in tasks.items():
            by_status.setdefault(st["status"], []).append(tid)

        resolutions: dict[str, dict[str, Any]] = {}
        for e in activity:
            if e.get("action") == ERROR_RESOLVED_ACTION and e.get("resolves_event_id"):
                # 同一錯誤被解決多次時保留最早那筆（後續只是重複聲明）。
                resolutions.setdefault(e["resolves_event_id"], e)
        error_ids = {e.get("event_id") for e in activity if is_error_action(e.get("action"))}

        def _err(e: dict[str, Any]) -> dict[str, Any]:
            return {
                "timestamp": e.get("timestamp"),
                "action": e.get("action"),
                "project_task_id": e.get("project_task_id"),
                "detail": e.get("note") or e.get("summary") or e.get("error"),
                "event_id": e.get("event_id"),
            }

        open_errors = [_err(e) for e in activity
                       if is_error_action(e.get("action")) and e.get("event_id") not in resolutions]
        resolved_errors = [
            {**_err(e),
             "resolved_by": resolutions[e["event_id"]].get("event_id"),
             "resolved_at": resolutions[e["event_id"]].get("timestamp"),
             "resolution": resolutions[e["event_id"]].get("resolution"),
             "resolution_evidence": resolutions[e["event_id"]].get("evidence_ref")}
            for e in activity
            if is_error_action(e.get("action")) and e.get("event_id") in resolutions
        ]
        # 指向不存在或非錯誤事件的解決紀錄：不隱藏任何東西，但要讓人看得到。
        unmatched_resolutions = sorted(
            r.get("event_id") for rid, r in resolutions.items() if rid not in error_ids)
        for tid, st in tasks.items():
            if st["status"] in ("blocked", "failed"):
                open_errors.append({
                    "timestamp": st["history"][-1]["timestamp"] if st["history"] else None,
                    "action": f"task_{st['status']}",
                    "project_task_id": tid,
                    "detail": st.get("blocker") or st.get("note"),
                    "event_id": st["history"][-1]["event_id"] if st["history"] else None,
                })

        return {
            "generated_at": utc_now(),
            "generated_on_host": socket.gethostname(),
            "mode": self.mode,
            "namespace": NAMESPACES[self.mode],
            "rebuilt_from": {
                "tasks.jsonl": len(self.read("tasks")),
                "activity.jsonl": len(activity),
                "registry.jsonl": len(self.read("registry")),
                "submissions.jsonl": len(self.read("submissions")),
            },
            "task_counts": {k: len(v) for k, v in sorted(by_status.items())},
            "tasks": {tid: {k: v for k, v in st.items() if k != "history"}
                      for tid, st in sorted(tasks.items())},
            "open_errors": open_errors,
            "resolved_errors": resolved_errors,
            "unmatched_resolutions": unmatched_resolutions,
            "note": "本檔由 event_store.rebuild_snapshot() 從權威事件重建；請勿手動編輯。",
        }

    def write_summaries(self) -> dict[str, Path]:
        """重建 progress_snapshot.json / progress_summary.md / TODO.md / errors_open.md。"""
        snap = self.rebuild_snapshot()
        written: dict[str, Path] = {}

        p = self.base / "progress_snapshot.json"
        p.write_text(json.dumps(snap, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8")
        written["progress_snapshot.json"] = p

        header = (
            f"<!-- 自動產生：event_store.write_summaries()｜請勿手動編輯 -->\n"
            f"<!-- 重建時間 {snap['generated_at']}｜來源 exp/{snap['namespace']}/ -->\n\n"
        )

        lines = [header, f"# {self.mode} 進度摘要\n"]
        lines.append(f"事件來源：tasks {snap['rebuilt_from']['tasks.jsonl']} 筆、"
                     f"activity {snap['rebuilt_from']['activity.jsonl']} 筆、"
                     f"registry {snap['rebuilt_from']['registry.jsonl']} 筆。\n")
        lines.append("## 工作狀態統計\n")
        for k, v in snap["task_counts"].items():
            lines.append(f"- `{k}`：{v}")
        lines.append("\n## 逐項狀態\n")
        lines.append("| Task | 狀態 | 驗收 | 層級 | 證據數 |")
        lines.append("|---|---|---|---|---|")
        for tid, st in snap["tasks"].items():
            lines.append(
                f"| `{tid}` | {st['status']} | {st['verification_status']} | "
                f"{st.get('evidence_level') or '-'} | {len(st.get('evidence_refs') or [])} |"
            )
        if snap["rebuilt_from"]["registry.jsonl"] == 0:
            lines.append("\n**研究分數：尚未實測**（registry.jsonl 無任何真實評估紀錄）。")
        p = self.base / "progress_summary.md"
        p.write_text("\n".join(lines) + "\n", encoding="utf-8")
        written["progress_summary.md"] = p

        todo = [header, f"# {self.mode} 待辦（未完成的 Task）\n"]
        pending = {t: st for t, st in snap["tasks"].items() if st["status"] != "completed"}
        if not pending:
            todo.append("目前沒有未完成的 Task。")
        for status in ("blocked", "failed", "review_pending", "in_progress", "not_started"):
            group = {t: st for t, st in pending.items() if st["status"] == status}
            if not group:
                continue
            todo.append(f"\n## {status}\n")
            for tid, st in group.items():
                todo.append(f"- [ ] **{tid}** — {st.get('goal') or st.get('note') or ''}")
                if st.get("blocker"):
                    todo.append(f"      - 阻塞：{st['blocker']}")
                if st.get("next_action"):
                    todo.append(f"      - 下一步：{st['next_action']}")
                if st.get("owner"):
                    todo.append(f"      - Owner：{st['owner']}")
        p = self.base / "TODO.md"
        p.write_text("\n".join(todo) + "\n", encoding="utf-8")
        written["TODO.md"] = p

        errs = [header, f"# {self.mode} 未解錯誤與阻塞\n"]
        if not snap["open_errors"]:
            errs.append("目前沒有記錄在案的未解錯誤。")
        if snap["resolved_errors"]:
            errs.append(f"（另有 {len(snap['resolved_errors'])} 筆已解決，"
                        "明細見 progress_snapshot.json 的 resolved_errors。）\n")
        if snap["unmatched_resolutions"]:
            errs.append(f"**注意**：{len(snap['unmatched_resolutions'])} 筆 error_resolved 事件指向"
                        f"不存在或非錯誤的事件：{snap['unmatched_resolutions']}\n")
        for e in snap["open_errors"]:
            errs.append(f"- `{e['action']}`｜{e['timestamp']}｜Task `{e['project_task_id']}`")
            if e.get("detail"):
                errs.append(f"      - {e['detail']}")
            errs.append(f"      - event_id: `{e['event_id']}`")
        p = self.base / "errors_open.md"
        p.write_text("\n".join(errs) + "\n", encoding="utf-8")
        written["errors_open.md"] = p
        return written

    # -- 多機匯入 --
    def import_partial(self, partial_path: str | os.PathLike[str], stream: str = "activity") -> ImportReceipt:
        """匯入某台機器 Run 目錄下的 ``activity.partial.jsonl``，按 event_id 去重。"""
        p = Path(partial_path)
        if not p.exists():
            raise EventStoreError(f"找不到待匯入檔案：{p}")
        receipt = ImportReceipt(source=str(p))
        for ev in _read_jsonl(p):
            receipt.total += 1
            # 匯入的是**別台機器的歷史事件**。缺 timestamp／source_host 就拒收，
            # 絕不自行補值：補了會讓同一事件的內容雜湊改變，被誤判成衝突，
            # 而真正的歷史時間也被我們編造掉了。
            missing = [k for k in ("event_id", "timestamp", "source_host") if not ev.get(k)]
            if missing:
                receipt.rejected += 1
                receipt.rejections.append(
                    f"event_id={ev.get('event_id')!r} 缺少 {missing}；不得代為補值"
                )
                continue
            res = self.append(stream, ev)
            if res.status == "appended":
                receipt.appended += 1
            elif res.status == "duplicate_ignored":
                receipt.duplicate_ignored += 1
            else:
                receipt.conflict_isolated += 1
                if res.conflict_path:
                    receipt.conflicts.append(res.conflict_path)
        with _exclusive_lock(self.base / ".writer.lock"):
            with self.receipts_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(receipt.as_dict(), ensure_ascii=False, sort_keys=True) + "\n")
        return receipt
