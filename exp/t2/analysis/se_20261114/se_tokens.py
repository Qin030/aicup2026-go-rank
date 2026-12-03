"""R2-04/step-193（事前登錄見 activity）：SET-SE token（筆電）。每局 OOF SE（step-19 的 SE_A／SE_B s1）的 se_mean、se_std，依打分模型分別以該模型在 Train 的分數平均／標準差標準化
（A、B 兩模型分數尺度不同：平均 −16.76 vs +2.71），缺值（Train b3 第 3 批、或任何未打分局）補 0 並設旗標 1 → 接在 50 維後（53 維）。
輸出 train_tokens_se.npz（只含 Train，可上 H200）與 eval_tokens_se.npz（只留筆電）。用法：python exp/t2/analysis/se_20261114/se_tokens.py"""
import importlib.util, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path.cwd()))
from src.t2_strength import r2_11_trainfit as T
O = Path("exp/t2/analysis/oofse_20261106"); D = Path("exp/t2/analysis/oppset_20261114"); OUT = Path("exp/t2/analysis/se_20261114")
s = importlib.util.spec_from_file_location("pidj", "exp/t2/analysis/pid_20261110/judge.py"); J = importlib.util.module_from_spec(s); s.loader.exec_module(J)
rd = lambda n: pd.read_parquet(O / f"{n}.parquet")
tr_by = {"A": rd("train_byA"), "B": rd("train_byB")}
stat = {m: (float(d["se_mean"].mean()), float(d["se_mean"].std()), float(d["se_std"].mean()), float(d["se_std"].std())) for m, d in tr_by.items()}
print("各打分模型 Train 統計（平均、SD、std 平均、std SD）", {m: [round(x, 3) for x in v] for m, v in stat.items()})


def table(names):
    rows = {}
    for n in names:
        m = n[-1]; d = rd(n); a, b, c, e = stat[m]
        for k1, k2, sm, ss in zip(d["k1"], d["k2"], d["se_mean"], d["se_std"]):
            rows[(str(k1), int(k2))] = ((sm - a) / b, (ss - c) / e)
    return rows


def feats(keys, rows):
    F = np.zeros((len(keys), 3), np.float32); miss = 0
    for i, k in enumerate(keys):
        v = rows.get(k)
        if v is None or not np.isfinite(v[0]):
            F[i, 2] = 1; miss += 1
        else:
            F[i, 0], F[i, 1] = v[0], (v[1] if np.isfinite(v[1]) else 0.0)
    return F, miss


def main():
    tf, _ = T.load_config(Path("configs/experiments/R2-11-trainfit-b3.yaml")); tr = T._train_tables(tf)
    ktr = [(str(s_), int(r)) for s_, r in zip(tr["source"], tr["row"])]
    Ftr, mtr = feats(ktr, table(["train_byA", "train_byB"]))
    z = dict(np.load(D / "train_tokens.npz")); assert len(z["X"]) == len(ktr)
    z["X"] = np.concatenate([z["X"], Ftr], 1); np.savez_compressed(OUT / "train_tokens_se.npz", **z)
    games_tab = pd.read_parquet("exp/t2/runs/RUN-R2-04-decode-tta-20x256-s1/scores/calibration_partition_games.parquet")
    kc = [(str(a), int(b)) for a, b in zip(games_tab["source"], games_tab["row"])]
    Q = J.cv_questions(); kv = [(str(a), int(b)) for gs, _ in Q[2000:] for a, b in gs]
    M = np.load("exp/t2/analysis/pid_20261110/meta.npz", allow_pickle=True); kt = [(str(M["t_qids"][q]), int(g) + 1) for q, g in zip(M["t_q"], M["t_g"])]
    Fc, mc = feats(kc, table(["calibration_byA", "calibration_byB"])); Fv, mv = feats(kv, table(["validation_byA", "validation_byB"])); Ft, mt = feats(kt, table(["test_byA", "test_byB"]))
    ze = dict(np.load(D / "eval_tokens.npz", allow_pickle=True)); assert len(ze["Xc"]) == len(kc) and len(ze["Xv"]) == len(kv) and len(ze["Xt"]) == len(kt)
    for k, F in (("c", Fc), ("v", Fv), ("t", Ft)):
        ze[f"X{k}"] = np.concatenate([ze[f"X{k}"], F], 1)
    np.savez_compressed(OUT / "eval_tokens_se.npz", **ze)
    print("缺值局數 Train", mtr, "/", len(ktr), "Calibration", mc, "/", len(kc), "Validation", mv, "/", len(kv), "測試", mt, "/", len(kt))
    print("標準化後 se_mean 平均（Train／Cal／Val／Test，非缺值）", [round(float(F[F[:, 2] == 0, 0].mean()), 3) for F in (Ftr, Fc, Fv, Ft)])


if __name__ == "__main__":
    main()
