"""玩家辨識與檢索的共用函式：load（載入模組）、norm（L2 正規化）、cv_questions（評估集 6,000 題：Calibration 2,000＋Validation 4,000，
各題的棋局 (source, row) 與執色）、dist_from（top-k 相似度的 softmax 加權等級分布）、topk。
由 d1r.py、export_tokens.py、se_tokens.py、tactic.py、oo_eval2.py、iso_tokens.py、make_rows.py、extract_eval.py、a_joint.py 載入。"""
import csv, importlib.util, json
from pathlib import Path
import numpy as np
from scipy.special import logsumexp
csv.field_size_limit(1 << 30)
OUT = Path("exp/t2/analysis/pid_20261110")
TOP, EPS = 50, 0.2


def load(n, p):
    s = importlib.util.spec_from_file_location(n, p); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


def norm(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True).clip(1e-9)


def cv_questions():
    """合併評估 6,000 題（Calibration 2,000＋Validation 4,000，與 evalset_20261203/evalset.npz 同序）：每題 (遊戲 (source,row) 清單, 執色 0/1)。"""
    out = []
    for part in ("calibration", "validation"):
        q = Path(f"data/splits/r2/questions_{part}")
        for l_ in (q / "answer_key.jsonl").read_text(encoding="utf-8").splitlines():
            if l_:
                a = json.loads(l_); out.append(([(g["source"], int(g["row"])) for g in a["games"]], 0 if a["color"].strip().upper() == "B" else 1))
    return out


def dist_from(sims_top, lev_top, beta):
    w = np.exp(beta * (sims_top - sims_top.max(-1, keepdims=True))); w /= w.sum(-1, keepdims=True)
    D = np.zeros(sims_top.shape[:-1] + (10,))
    for k in range(10):
        D[..., k] = (w * (lev_top == k)).sum(-1)
    return D


def topk(S, k):
    idx = np.argpartition(-S, k, axis=1)[:, :k]
    v = np.take_along_axis(S, idx, 1); o = np.argsort(-v, 1)
    return np.take_along_axis(v, o, 1), np.take_along_axis(idx, o, 1)
