"""分支二的合併：模型預測項目（items_m/<名>.npz 的 6,000 題十級 log 機率、items/<名>_test.npz 的官方測試 800 題）以非負 log-linear 融合，
權重在評估集 6,000 題（evalset_20261203）上以類別等權 NLL 擬合；再加讓子偏移：偏移組 G＝[1, 題內讓子局比例, 讓子比例×目標方執白]，
每組一組 10 維級別偏移（類別等權 NLL＋L2 0.01）。輸出 deploy_<名稱>/：probs_test.npz（lp、w、qids、bias）、submission_rank.csv（期望分數解碼）、deploy.json。
擬合函式同 mzse_20261120/tl_h200.py 的 fit_core／fit_bias（torch 執行緒 2）。
用法（repo 根目錄）：python exp/t2/analysis/cvmerge_20261108/deploy.py --items d1r_XD,SETSEOOEPALLXD --name P16XDXD"""
import csv, importlib.util, json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.special import logsumexp
sys.path.insert(0, str(Path.cwd()))
from src.common.schema import LEVELS
from src.t2_strength import r2_07_ensemble as E, r2_07_final as F
from tools.dataset_audit import file_sha256


def load(n, p):
    s = importlib.util.spec_from_file_location(n, p); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


MT = load("tl_h200", "exp/t2/analysis/mzse_20261120/tl_h200.py")
ES = load("evalset", "exp/t2/analysis/evalset_20261203/evalset.py")
OUT = Path("exp/t2/analysis/cvmerge_20261108"); POOL = Path("exp/t2/analysis/pool_20261108")
TQ = Path("exp/t2/test_20261104/q/questions.csv")


def main():
    items = sys.argv[sys.argv.index("--items") + 1].split(","); name = sys.argv[sys.argv.index("--name") + 1]
    csv.field_size_limit(1 << 30)
    with TQ.open(encoding="utf-8", newline="") as fh:
        trows = list(csv.DictReader(fh))
    qids = [r["question_id"] for r in trows]; assert len(qids) == 800
    ev = ES.load(); y = ev["y"]
    parts_all, parts_t = [], []
    for n in items:
        im = np.load(POOL / "items_m" / f"{n}.npz", allow_pickle=True); itt = np.load(POOL / "items" / f"{n}_test.npz", allow_pickle=True)
        assert str(im["kind"]) == "add" and im["l"].shape == (len(y), 10) and itt["l"].shape == (800, 10) and list(itt["qids"]) == qids
        parts_all.append(im["l"]); parts_t.append(itt["l"].astype(np.float64))
    w = MT.fit_core(parts_all, y)
    z = sum(wi * p for wi, p in zip(w, parts_t)); lp = z - logsumexp(z, axis=1, keepdims=True)
    za = sum(wi * p for wi, p in zip(w, parts_all)); base_all = za - logsumexp(za, axis=1, keepdims=True)
    hdf_a = np.array([(h >= 1).mean() for h in ev["hd_q"]]); G_a = np.stack([np.ones(len(y)), hdf_a, hdf_a * ev["white"]], 1)
    hdf_t = np.array([np.mean([F._hd_of(r[f"sgf_{k}"]) >= 1 for k in range(1, int(r["num_games"]) + 1)]) for r in trows])
    wh_t = np.array([r["color_1"].strip().lower() == "w" for r in trows], float); G_t = np.stack([np.ones(800), hdf_t, hdf_t * wh_t], 1)
    Bm = MT.fit_bias(base_all, y, G_a); bias = Bm.reshape(-1)
    lp = lp + G_t @ Bm; lp = lp - logsumexp(lp, axis=1, keepdims=True)
    _, pred = E.decode_rows(qids, np.exp(lp), "expected_score")
    sub = OUT / f"deploy_{name}"; sub.mkdir(exist_ok=True)
    pd.DataFrame({"question_id": qids, "pred_rank": [LEVELS[int(k)] for k in pred]}).to_csv(sub / "submission_rank.csv", index=False)
    np.savez_compressed(sub / "probs_test.npz", lp=lp, w=w, qids=np.array(qids), bias=bias)
    info = {"items": items, "weights": [round(float(x), 4) for x in w], "class_bias": [round(float(x), 3) for x in bias],
            "pred_dist": np.bincount(pred, minlength=10).tolist(), "sha256": file_sha256(sub / "submission_rank.csv")}
    (sub / "deploy.json").write_text(json.dumps(info, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(info, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
