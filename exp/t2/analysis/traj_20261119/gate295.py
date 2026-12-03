"""R2-11/step-295（事前登錄 ACT-2129cc750dd64742）：讓子 ≥1 局每手勝率軌跡的 Train 隔離前關（H200）。
基底＝EFoo3（oo_20261116/iso_ef_oo3.npz 65 維＋iso_ef_E.npz），--hd-mode origc（留出題只含 HD≤1）、--fold-from-iso（玩家折號沿用隔離檔）。
修訂（最終欄位另行登錄）：新欄 23＝CH 9（所有局：HD0＋HD1＋HD≥2）＋LV 4×〔HD0〕＋LV 4×〔讓一子黑〕＋LV 4×〔讓一子白〕＋旗標 2（is_hd1、is_hd2）；
  HD≥2 不給 LV；局 <12 手（未送 KataGo）＝NaN→0。標準化由 train_oof 在各折訓練側做。
臂：C295（原 65 維）、Z295（＋23 全 0）、T295（候選）、S295（T 的新欄在〔HD0／HD1／HD≥2〕×執色×類內本方手數三分位層內跨列打亂，種子 2026111950）、
  T1295（HD≥2 列新欄全 0；描述）、T0295（HD0 列新欄全 0＝只有讓子局的原設計；描述，不影響判讀）。
初關種子 1～3、qseed 202611195010；複驗（只在初關通過時）種子 4～6、qseed 202611195030，臂 C、Z、T、S（tag 加 r）。
判讀（S_C＝每級四分箱 ρ_priv 33.5／32.25／19.25／15%、十級等權；分箱＝留出題讓先比例 q_h1；S_0＝tune.cmp）：
  初關：T 對 C 與 Z 都 ΔS_C≥+0.003、五折 ≥4 正、NLL 不惡化、ΔS_0≥−0.0005，且 T−S（S_C）≥+0.002 → 通過；複驗：T 對 C、Z ΔS_C>0 且 ≥4/5。
用法（H200，exp/t2/analysis/oppset_20261114 目錄下執行）：python ../traj_20261119/gate295.py tokens｜worker [r]｜judge [r]"""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
HERE = Path(__file__).resolve().parent; OS = HERE.parent / "oppset_20261114"
sys.path.insert(0, str(OS))
import tune as TU
CH = ["own_wl_mean", "own_wl_q90", "own_sl_mean", "own_sl_gt2", "own_sl_gt5", "opp_sl_mean", "opp_sl_gt5", "own_sl_early", "own_sl_late"]; LV = ["lv_w10", "lv_wmean", "lv_rwin", "lv_rlead"]
RHO = np.array([0.335, 0.3225, 0.1925, 0.15]); KEYS = ("q_pool", "q_fold", "q_n", "pool_player", "pool_color", "pool_level")
BASE = ["--iso-e", "../oo_20261116/iso_ef_E.npz", "--hd-mode", "origc", "--fold-from-iso"]
R_ = "r" in sys.argv[2:]; QS = "202611195030" if R_ else "202611195010"; SEEDS = (4, 5, 6) if R_ else (1, 2, 3)
ARMS = ["C", "Z", "T", "S"] + ([] if R_ else ["T1", "T0"])
TOKF = {"C": "../oo_20261116/iso_ef_oo3.npz", **{a: f"../traj_20261119/iso_traj_{a}.npz" for a in ("Z", "T", "S", "T1", "T0")}}
tag = lambda a: f"{a}295{'r' if R_ else ''}"
CFG = {a: {"tag": tag(a), "args": ["--iso", TOKF[a]] + BASE + ["--qseed", QS]} for a in ARMS}
P = lambda t, s: TU.OUT / f"oof_SET{t}_s{s}_lp.npz"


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


def claim(a, s):
    c = CFG[a]
    if P(c["tag"], s).is_file():
        return
    try:
        (TU.TD / f"lock_{c['tag']}_s{s}").mkdir()
    except FileExistsError:
        return
    try:
        TU.run(c, s)
    except Exception as e:
        (TU.TD / f"fail_{c['tag']}_s{s}").write_text(repr(e)); raise


def avg(t):
    zs = [np.load(P(t, s)) for s in SEEDS]; z0 = {k: zs[0][k] for k in KEYS}
    for z in zs[1:]:
        assert all(np.array_equal(z[k], z0[k]) for k in KEYS), f"{t} 各種子留出題不同"
    z0["q_lp"] = np.log(np.mean([np.exp(z["q_lp"].astype(np.float64)) for z in zs], 0)); z0["q_h1"] = zs[0]["q_h1"]
    out = TU.TD / f"avg295_{t}.npz"; np.savez_compressed(out, **z0); return out


def s_c(o, yq, bins, mask):
    out = []
    for c in range(10):
        cells = [(b, o[mask & (yq == c) & (bins == b)]) for b in range(4)]; ok = [(b, v) for b, v in cells if len(v)]
        rr = np.array([RHO[b] for b, _ in ok]); out.append(float(sum(r * v.mean() for r, (_, v) in zip(rr / rr.sum(), ok))))
    return float(np.mean(out))


def judge():
    miss = [(a, s) for a in ARMS for s in SEEDS if not P(tag(a), s).is_file()]; fails = sorted(f.name for f in TU.TD.glob(f"fail_*295{'r' if R_ else ''}_s*"))
    if miss or fails:
        raise SystemExit(f"尚缺 {miss}；失敗 {fails}")
    av = {a: avg(tag(a)) for a in ARMS}; za = {a: np.load(p) for a, p in av.items()}
    for a in ARMS:
        assert all(np.array_equal(za[a][k], za["C"][k]) for k in KEYS), f"留出題不同 {a}"
    yq = za["C"]["pool_level"][za["C"]["q_pool"]].astype(int); fq = za["C"]["q_fold"]; bins = np.digitize(za["C"]["q_h1"], [1e-12, 0.2 + 1e-12, 0.5 + 1e-12])
    sc = {a: TU.score(p) for a, p in av.items()}; allm = np.ones(len(yq), bool); res = {"rule": "step-295" + ("r" if R_ else ""), "qseed": QS, "seeds": SEEDS}
    for a, b in [("T", "C"), ("T", "Z"), ("T", "S"), ("Z", "C"), ("S", "C")] + ([] if R_ else [("T1", "C"), ("T", "T1"), ("T0", "C"), ("T", "T0")]):
        m = TU.cmp(sc[a], sc[b]); dsc = s_c(sc[a]["o"], yq, bins, allm) - s_c(sc[b]["o"], yq, bins, allm)
        res[f"{a}_vs_{b}"] = {"dS_C": round(dsc, 5), "S_C_folds": [round(s_c(sc[a]["o"], yq, bins, fq == f) - s_c(sc[b]["o"], yq, bins, fq == f), 5) for f in range(5)],
                              "dS_0": m["delta"], "S_0_folds": m["folds"], "ci_S0": m["ci"], "nll": m["nll"], "nll_base": m["nll_base"],
                              "bin_delta": [round(float(np.mean([sc[a]["o"][(yq == c) & (bins == k)].mean() - sc[b]["o"][(yq == c) & (bins == k)].mean() for c in range(10) if ((yq == c) & (bins == k)).any()])), 5) for k in range(4)]}
        print(f"{a} vs {b}", json.dumps(res[f"{a}_vs_{b}"], ensure_ascii=False), flush=True)
    ok = lambda r, th: r["dS_C"] >= th and sum(x > 0 for x in r["S_C_folds"]) >= 4
    if R_:
        res["pass"] = bool(ok(res["T_vs_C"], 1e-12) and ok(res["T_vs_Z"], 1e-12))
    else:
        res["pass"] = bool(all(ok(res[k], 0.003) and res[k]["nll"] <= res[k]["nll_base"] and res[k]["dS_0"] >= -0.0005 for k in ("T_vs_C", "T_vs_Z")) and res["T_vs_S"]["dS_C"] >= 0.002)
    (TU.TD / f"gate295{'r' if R_ else ''}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1)); print("pass", res["pass"], flush=True)


if __name__ == "__main__":
    {"tokens": tokens, "worker": lambda: [claim(a, s) for s in SEEDS for a in ARMS], "judge": judge}[sys.argv[1]]()
