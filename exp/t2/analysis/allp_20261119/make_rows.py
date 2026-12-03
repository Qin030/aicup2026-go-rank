"""R2-11/step-291：評估／測試題局清單（不含任何正解），列序同 eval_tokens_se_ooep 的 c／v／t（同 kwr_20261117/extract_eval.rows）。
輸出 seq_rows.npz：part、src、row（c／v＝官方訓練檔的來源與列號；t＝-1）、color（b／w）、sgf_t（只有 t 列有棋譜）、gc／gv／gt（題→列）。
只讀 answer_key 的『局與執色』，不寫出等級。用法（repo 根目錄、筆電）：python exp/t2/analysis/allp_20261119/make_rows.py"""
import csv, importlib.util, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path.cwd())); csv.field_size_limit(1 << 30)
def load(n, p):
    s = importlib.util.spec_from_file_location(n, p); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
J = load("pidj", "exp/t2/analysis/pid_20261110/judge.py")
M = np.load("exp/t2/analysis/pid_20261110/meta.npz", allow_pickle=True); src = list(M["sources"]); gidx = {(src[s], int(r)): i for i, (s, r) in enumerate(zip(M["src"], M["row"]))}
col = M["color"].astype(int)
gt_ = pd.read_parquet("exp/t2/runs/RUN-R2-04-decode-tta-20x256-s1/scores/calibration_partition_games.parquet")
ck = [(s, int(r)) for s, r in zip(gt_["source"], gt_["row"])]; vk = [k for gs, _ in J.cv_questions()[2000:] for k in gs]
part, S, R, C, T = [], [], [], [], []
for p, ks in (("c", ck), ("v", vk)):
    for k in ks:
        part.append(p); S.append(k[0]); R.append(k[1]); C.append("b" if col[gidx[k]] == 0 else "w"); T.append("")
tq = {r["question_id"]: r for r in csv.DictReader(open("exp/t2/test_20261104/q/questions.csv", encoding="utf-8", newline=""))}
for i, (q, g) in enumerate(zip(M["t_q"], M["t_g"])):
    r = tq[str(M["t_qids"][q])]; c = r[f"color_{g + 1}"].strip().lower(); assert (0 if c == "b" else 1) == int(M["t_color"][i])
    part.append("t"); S.append(""); R.append(-1); C.append(c); T.append(r[f"sgf_{g + 1}"])
z = np.load("exp/t2/analysis/oo_20261116/eval_tokens_se_ooep.npz", allow_pickle=True)
part = np.array(part); assert (part == "c").sum() == len(z["Xc"]) and (part == "v").sum() == len(z["Xv"]) and (part == "t").sum() == len(z["Xt"])
np.savez_compressed("exp/t2/analysis/allp_20261119/seq_rows.npz", part=part, src=np.array(S), row=np.array(R, np.int64), color=np.array(C), sgf_t=np.array(T, dtype=object),
                    gc=z["gc"], gv=z["gv"], gt=z["gt"])
print({p: int((part == p).sum()) for p in "cvt"})
