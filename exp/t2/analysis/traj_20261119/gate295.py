"""組裝逐手勝率軌跡的 Train 特徵，接在隔離檢索 token 後方（H200）。
基底為 oo_20261116/iso_ef_oo3.npz 的 65 欄；輸入為 traj_train{,_hd0}_{0,1}.parquet 與 hslse_20261114/games.parquet。
新增 23 欄：CH 9（所有讓子類型）＋LV 4×〔HD0〕＋LV 4×〔HD1 黑〕＋LV 4×〔HD1 白〕＋旗標 is_hd1、is_hd2。
HD≥2 的 LV 必須為 NaN；組裝時缺值補 0。
輸出 iso_traj_{Z,T,S,T1,T0}.npz，各含 X0～X4 與 fold：
Z 的新欄全 0；T 保留新欄；S 在讓子類別×執色×本方手數三分位層內打亂新欄；T1 將 HD≥2 的新欄歸零，T0 將 HD0 的新欄歸零。
用法（exp/t2/analysis/oppset_20261114 目錄下）：python ../traj_20261119/gate295.py tokens"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; OS = HERE.parent / "oppset_20261114"
sys.path.insert(0, str(OS))
CH = ["own_wl_mean", "own_wl_q90", "own_sl_mean", "own_sl_gt2", "own_sl_gt5", "opp_sl_mean", "opp_sl_gt5", "own_sl_early", "own_sl_late"]; LV = ["lv_w10", "lv_wmean", "lv_rwin", "lv_rlead"]


def tokens():
    d = pd.concat([pd.read_parquet(HERE / f"traj_train{h}_{k}.parquet") for h in ("", "_hd0") for k in (0, 1)]).sort_values("row"); g = pd.read_parquet(OS.parent / "hslse_20261114" / "games.parquet")
    n = len(g); assert d["row"].is_unique and len(d) == n, (len(d), n); r = d["row"].to_numpy(); hd = np.zeros(n, int); hd[r] = d["hd"].to_numpy()
    col = (g["color"].str.strip().str.lower() == "w").to_numpy().astype(int); F = np.zeros((n, 23), np.float32)
    F[r, :9] = np.nan_to_num(d[CH].to_numpy(np.float32)); lv = np.nan_to_num(d[LV].to_numpy(np.float32)); h_ = d["hd"].to_numpy(); c_ = col[r]
    for k, m in enumerate([h_ == 0, (h_ == 1) & (c_ == 0), (h_ == 1) & (c_ == 1)]):
        F[r[m], 9 + 4 * k:13 + 4 * k] = lv[m]
    F[r[h_ == 1], 21] = 1; F[r[h_ >= 2], 22] = 1
    assert np.isnan(d.loc[d["hd"] >= 2, LV].to_numpy()).all(), "HD≥2 不應有 LV"
    iso = dict(np.load(OS.parent / "oo_20261116" / "iso_ef_oo3.npz")); assert len(iso["X0"]) == n
    nmv = np.zeros(n); nmv[r] = d["n_own"].to_numpy(); cls = np.clip(hd, 0, 2); tert = np.zeros(n, int)
    for k in range(3):
        ix = np.flatnonzero(cls == k); tert[ix] = np.digitize(nmv[ix], np.quantile(nmv[ix], [1 / 3, 2 / 3]))
    Fs = F.copy(); rng = np.random.default_rng(2026111950)
    for k in range(3):
        for c in (0, 1):
            for t in range(3):
                ix = np.flatnonzero((cls == k) & (col == c) & (tert == t))
                if len(ix) > 1:
                    Fs[ix] = F[rng.permutation(ix)]
    F1 = F.copy(); F1[hd >= 2] = 0; F0 = F.copy(); F0[hd == 0] = 0
    for a, blk in (("Z", np.zeros_like(F)), ("T", F), ("S", Fs), ("T1", F1), ("T0", F0)):
        out = {"fold": iso["fold"], **{f"X{f}": np.concatenate([iso[f"X{f}"], blk], 1).astype(np.float32) for f in range(5)}}
        tmp = HERE / f"iso_traj_{a}.tmp.npz"; np.savez(tmp, **out); tmp.replace(HERE / f"iso_traj_{a}.npz")
    print(json.dumps({"rows": n, "hd0": int((hd == 0).sum()), "hd1": int((hd == 1).sum()), "hd2": int((hd >= 2).sum()), "dims": int(out["X0"].shape[1]),
                      "nan_rows": int(d[CH].isna().any(axis=1).sum()), "nan_rows_hd0": int(d.loc[d["hd"] == 0, CH].isna().any(axis=1).sum()),
                      "col_mean": [round(float(x), 4) for x in F.mean(0)]}), flush=True)


if __name__ == "__main__":
    {"tokens": tokens}[sys.argv[1]]()
