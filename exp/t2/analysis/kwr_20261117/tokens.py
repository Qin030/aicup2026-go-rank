"""R2-11/step-253 token 組裝：CE 基底 iso_tokens_se.npz（53 維，同 step-233／252 的 TACctrl）後接一組特徵
（全部 Train 有效局的平均／標準差標準化、缺值補 0＋缺值旗標；不用任何標籤）。各折 X_f 接同一組欄位（KataGo 凍結、無訓練）。
用法（H200）：python tokens.py R|W|RW [來源 parquet，預設 kwr_train.parquet]"""
import sys
from pathlib import Path
import numpy as np, pandas as pd

HERE = Path(__file__).resolve().parent
RF = ["r_win", "r_lead", "r_last"]
WF = ["w_wr_after", "w_wr_loss", "w_wr_loss_q90", "w_score_loss", "w_gt2", "w_gt5", "w_abs_lead"]
SETS = {"R": [RF], "W": [WF], "RW": [RF, WF]}


def block(d, cols):
    V = d[cols].to_numpy(np.float64); miss = np.isnan(V).any(1)
    mu, sd = V[~miss].mean(0), V[~miss].std(0) + 1e-9
    return np.c_[np.where(miss[:, None], 0.0, (V - mu) / sd), miss.astype(np.float64)], int(miss.sum())


def tokens_k():
    """K：依讓子數貼目重訓的 HSL-SE（/mnt/aicup/hslse_k，A 打 B、B 打 A），接法與 fox.py tokens_hse 逐行相同（依打分模型以其 Train 統計標準化＋缺值旗標）。"""
    HC = Path("/mnt/aicup/hslse_k")
    g = pd.read_parquet(HERE.parent / "hslse_20261114" / "games.parquet"); F = np.zeros((len(g), 3), np.float32); F[:, 2] = 1
    for name in ("score_A_on_B.parquet", "score_B_on_A.parquet"):
        s = pd.read_parquet(HC / name); gi = s["game"].to_numpy()
        F[gi, 0] = ((s["mean"] - s["mean"].mean()) / s["mean"].std()).to_numpy(); F[gi, 1] = np.nan_to_num(((s["std"] - s["std"].mean()) / s["std"].std()).to_numpy()); F[gi, 2] = 0
    iso = dict(np.load(HERE.parent / "tactic_20261115" / "iso_tokens_se.npz")); assert len(iso["X0"]) == len(g)
    for f in range(5):
        iso[f"X{f}"] = np.concatenate([iso[f"X{f}"], F], 1).astype(np.float32)
    np.savez(HERE / "iso_tokens_K.npz", **iso); print("iso_tokens_K.npz 維度", iso["X0"].shape, "缺值", int(F[:, 2].sum()), flush=True)


def main():
    name = sys.argv[1]; src = sys.argv[2] if len(sys.argv) > 2 else "kwr_train.parquet"
    if name == "K":
        return tokens_k()
    d = pd.read_parquet(HERE / src).sort_values("game").reset_index(drop=True)
    assert (d["game"].to_numpy() == np.arange(len(d))).all()
    iso = dict(np.load(HERE.parent / "tactic_20261115" / "iso_tokens_se.npz")); assert len(iso["X0"]) == len(d)
    parts = [block(d, c) for c in SETS[name]]; F = np.concatenate([p[0] for p in parts], 1).astype(np.float32)
    for f in range(5):
        iso[f"X{f}"] = np.concatenate([iso[f"X{f}"], F], 1).astype(np.float32)
    np.savez(HERE / f"iso_tokens_{name}.npz", **iso)
    print(f"iso_tokens_{name}.npz 維度 {iso['X0'].shape} 缺值 {[p[1] for p in parts]}", flush=True)


if __name__ == "__main__":
    main()
