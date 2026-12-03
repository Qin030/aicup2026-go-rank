"""R2-11/step-238 合併候選的正式 token 與測試前置檢查（筆電 GPU）。
OO＝Ens3 對手方嵌入、庫 Train＋Pilot 全部局對手方；TT＝E 目標方嵌入、庫 Train 全部局目標方。Train 查詢排除本人；評估／測試不需排除（玩家不在庫）。
輸出：train_tokens_se_ooc.npz（53＋OO 12＋TT 12＝77；只含 Train，可上 H200）、eval_tokens_se_ooc.npz（只留筆電）、
不含 TT 的 train_tokens_se_ooep.npz／eval_tokens_se_ooep.npz（65 維）、ooc_presence.json。"""
import importlib.util, json, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path.cwd())); sys.path.insert(0, "exp/t2/analysis/oo_20261116")
import oo_tokens as O
from src.t2_strength import r2_11_trainfit as T
SRC, OUT, SE = O.SRC, O.OUT, Path("exp/t2/analysis/se_20261114")
s_ = importlib.util.spec_from_file_location("pidj", SRC / "judge.py"); J = importlib.util.module_from_spec(s_); s_.loader.exec_module(J)
M = np.load(SRC / "meta.npz", allow_pickle=True); parts = list(M["parts"]); part, player, rank, color = M["part"], M["player"], M["rank"].astype(int), M["color"].astype(int)
sources = list(M["sources"]); gidx = {(sources[s], int(r)): i for i, (s, r) in enumerate(zip(M["src"], M["row"]))}
tf, _ = T.load_config(Path("configs/experiments/R2-11-trainfit-b3.yaml")); tr = T._train_tables(tf)
gi = np.array([gidx[(s, int(r))] for s, r in zip(tr["source"], tr["row"])]); grp = player[gi].astype(np.int64)
games_tab = pd.read_parquet("exp/t2/runs/RUN-R2-04-decode-tta-20x256-s1/scores/calibration_partition_games.parquet")
ci = np.array([gidx[(s, int(r))] for s, r in zip(games_tab["source"], games_tab["row"])]); vi = np.array([gidx[k] for gs, _ in J.cv_questions()[2000:] for k in gs]); tcol_t = M["t_color"].astype(int)
zt = dict(np.load(SE / "train_tokens_se.npz")); ze = dict(np.load(SE / "eval_tokens_se.npz", allow_pickle=True)); assert (zt["player"] == grp).all() and len(ze["Xc"]) == len(ci) and len(ze["Xv"]) == len(vi) and len(ze["Xt"]) == len(tcol_t)
assert all(((ze[f"X{k}"][:, 22:28].argmax(1) % 2) == c_).all() for k, c_ in (("c", color[ci]), ("v", color[vi]), ("t", tcol_t)))
none = lambda n: np.full(n, -1, np.int64); allv = lambda i: np.ones_like(i, bool)


def run(embf, tembf, bank_parts):
    E = np.load(SRC / embf, mmap_mode="r"); TE = np.load(SRC / tembf).astype(np.float32); bi = np.flatnonzero(np.isin(part, [parts.index(p) for p in bank_parts]))
    B = np.asarray(E[bi]); bcol, bpl, blev = color[bi], player[bi].astype(np.int64), rank[bi]; out = {}
    for name, Q, qc, qp in (("tr", np.asarray(E[gi]), color[gi], grp), ("c", np.asarray(E[ci]), color[ci], none(len(ci))), ("v", np.asarray(E[vi]), color[vi], none(len(vi))), ("t", TE, tcol_t, none(len(TE)))):
        i_, c_ = O.neighbours(Q, qc, qp, B, bcol, bpl); out[name] = O.feats(i_, c_, blev, allv(i_))[0]
    return out


oo = run("emb_Ens3_opp.npy", "temb_Ens3_opp.npy", ["train", "pilot"]); tt = run("emb_E_tgt.npy", "temb_E_tgt.npy", ["train"])
a = dict(zt); a["X"] = np.concatenate([zt["X"], oo["tr"], tt["tr"]], 1).astype(np.float32); np.savez_compressed(OUT / "train_tokens_se_ooc.npz", **a)
a["X"] = a["X"][:, :65]; np.savez_compressed(OUT / "train_tokens_se_ooep.npz", **a)
b, b2 = dict(ze), dict(ze)
for k in "cvt":
    b[f"X{k}"] = np.concatenate([ze[f"X{k}"], oo[k], tt[k]], 1).astype(np.float32); b2[f"X{k}"] = b[f"X{k}"][:, :65]
np.savez_compressed(OUT / "eval_tokens_se_ooc.npz", **b); np.savez_compressed(OUT / "eval_tokens_se_ooep.npz", **b2)
iso = np.load(OUT / "iso_tokens_se_ooc.npz"); fold = iso["fold"]; pres = {}
for nm, col, F in (("oo_ens3_pilot", 63, oo), ("tt", 75, tt)):
    held = np.concatenate([iso[f"X{f}"][fold == f, col] for f in range(5)]); th = {q: float(np.percentile(held, q)) for q in (50, 90, 99)}; ev = np.concatenate([F["c"][:, 10], F["v"][:, 10]])
    d = {"train_heldout_q": {str(q): round(t, 4) for q, t in th.items()}}
    for k, v in (("train_selfexcl", F["tr"][:, 10]), ("cal", F["c"][:, 10]), ("val", F["v"][:, 10]), ("test", F["t"][:, 10])):
        d[k] = {"n": int(len(v)), "q": [round(float(x), 4) for x in np.percentile(v, [10, 50, 90, 99])], **{f"frac_ge_q{q}": round(float((v >= t).mean()), 4) for q, t in th.items()}}
    d["ratio_test_over_eval"] = {f"q{q}": round(float((F["t"][:, 10] >= t).mean() / max((ev >= t).mean(), 1e-9)), 3) for q, t in th.items()}; d["precheck_pass"] = bool(d["ratio_test_over_eval"]["q50"] >= 0.5); pres[nm] = d
(OUT / "ooc_presence.json").write_text(json.dumps(pres, ensure_ascii=False, indent=1))
for nm, d in pres.items():
    print(nm, "Train 留出門檻", d["train_heldout_q"], "| 超過比例 cal", [d["cal"][f"frac_ge_q{q}"] for q in (50, 90, 99)], "val", [d["val"][f"frac_ge_q{q}"] for q in (50, 90, 99)], "test", [d["test"][f"frac_ge_q{q}"] for q in (50, 90, 99)], "| 測試／評估", d["ratio_test_over_eval"], "通過", d["precheck_pass"], flush=True)
