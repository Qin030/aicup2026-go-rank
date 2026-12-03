"""R2-11/step-243（事前登錄 ACT-66cbf4b90b4e4f77、ACT-8b78017815314a85）：完全隔離的多編碼器 OO token（H200 GPU；只用 Train）。
折 f 的 OO 相似度＝多個折內隔離編碼器（EF_f、EFtac_f、EFbig_f；訓練時都沒看過折 f 玩家）各自 cos 的平均（單位向量串接後除以 sqrt(k)）。
其餘完全同 EFoo：前 53 維沿用 iso_ef_base（原檢索用 EF_f）、庫只用 Train、先排除折 f 玩家與查詢本人、同目標執色、前 50、β20；注意力嵌入仍用 iso_ef_E（EF_f）。
輸出 iso_ef_oo3.npz（EF＋EFtac＋EFbig，主比較）、iso_ef_oo2b.npz（EF＋EFbig，只描述）、iso_ef_oo2t.npz（EF＋EFtac，只描述）、iso_ens3_diag.json。
自我檢查：只用 EF_f 一個編碼器時必須重現 iso_ef_oo.npz 的 OO 12 維。用法（容器）：python exp/t2/analysis/oo_20261116/iso_ens3.py"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import iso_ef as I
SRC, OUT, gi, grp, tcol, tri, fold, y = I.SRC, I.OUT, I.gi, I.grp, I.tcol, I.tri, I.fold, I.y
SETS = {"oo3": ("EF", "EFtac", "EFbig"), "oo2b": ("EF", "EFbig"), "oo2t": ("EF", "EFtac")}


def oo(tags, f):
    Es = [np.load(SRC / f"emb_{t}{f}_opp.npy", mmap_mode="r") for t in tags]; s = 1.0 if len(tags) == 1 else 1.0 / np.sqrt(len(tags))
    cat = lambda ix: np.concatenate([np.asarray(E[ix]).astype(np.float32) for E in Es], 1) * s if len(tags) > 1 else np.ascontiguousarray(Es[0][ix])
    Q, B = cat(gi), cat(tri); bex = I.pfold[I.player[tri]] == f
    i2, c2 = I.search(Q, tcol, grp, B, I.color[tri], I.player[tri], bex); return I.f12(c2, I.rank[tri][i2])


def main():
    base = np.load(OUT / "iso_ef_base.npz"); ref = np.load(OUT / "iso_ef_oo.npz"); out = {k: {"fold": fold} for k in SETS}; diag = {}; c = lambda a, b: round(float(np.corrcoef(a, b)[0, 1]), 4)
    if "--smoke" in sys.argv:                                              # 煙霧測試：同一個編碼器串接兩次，平均 cos 應等於單編碼器
        r = ref["X0"][:, 53:]; F = oo(("EF", "EF"), 0); print("煙霧：EF＋EF 對 EFoo 平均差", float(np.abs(F - r).mean()), "最大差", float(np.abs(F - r).max()), "單編碼器最大差", float(np.abs(oo(("EF",), 0) - r).max()), flush=True); return
    for f in range(5):
        h = fold == f; r = ref[f"X{f}"][:, 53:]; chk = oo(("EF",), f); d = float(np.abs(chk - r).max()); md = float(np.abs(chk - r).mean()); assert md < 1e-3, f"折 {f}：單編碼器未重現 EFoo（平均差 {md}、最大差 {d}）"
        diag[f] = {"single_repro_maxdiff": d, "EFoo_ev_truth": c(I.ev(r[h]), y[h]), "EFoo_top1": round(float(np.median(r[h, 10])), 4)}
        for k, tags in SETS.items():
            F = oo(tags, f); out[k][f"X{f}"] = np.concatenate([base[f"X{f}"], F], 1).astype(np.float32)
            diag[f][k] = {"ev_truth": c(I.ev(F[h]), y[h]), "vs_EFoo": c(I.ev(F[h]), I.ev(r[h])), "top1_cos_median": round(float(np.median(F[h, 10])), 4)}
        print("折", f, json.dumps(diag[f], ensure_ascii=False), flush=True)
    for k in SETS:
        assert out[k]["X0"].shape[1] == 65; np.savez(OUT / f"iso_ef_{k}.npz", **out[k])
    (OUT / "iso_ens3_diag.json").write_text(json.dumps(diag, ensure_ascii=False, indent=1)); print("完成", flush=True)


if __name__ == "__main__":
    main()
