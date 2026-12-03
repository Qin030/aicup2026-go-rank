"""R2-11/step-190、191（事前登錄見 activity）：SET 調參衝刺，只用 Train（H200）。
每個設定以 train_oof.py（Train 玩家 5 折、seed 20261115 分折、每折其餘 4 折訓練、留出玩家每池 8 題，同種子下各設定題目完全相同）產生 OOF；
指標＝十級偏移以 Train 折交叉擬合後的 expected_score 官方分數（十級等權），對基準 C0 做逐題配對差（玩家 bootstrap CI）。
第一階段：全部設定種子 1；第二階段：第一階段 Δ 前 3 名＋C0 再跑種子 2、3，以 3 種子平均 Δ 選唯一設定（平均 Δ≤0 則不選）。
用法：python exp/t2/analysis/oppset_20261114/tune.py <設定 json> <輸出名>"""
import json, math, subprocess, sys
from pathlib import Path
import numpy as np, torch
import torch.nn.functional as TF
HERE = Path(__file__).resolve().parent; OUT = Path(__import__("os").environ.get("OPPSET_OUT", "/mnt/aicup/oppset")); TD = OUT / "tune"; TD.mkdir(parents=True, exist_ok=True)
K = np.where(np.abs(np.arange(10)[:, None] - np.arange(10)[None]) == 0, 1.0, np.where(np.abs(np.arange(10)[:, None] - np.arange(10)[None]) == 1, math.exp(-1), 0.0))


def run(cfg, seed):
    f = OUT / f"oof_SET{cfg['tag']}_s{seed}_lp.npz"
    if not f.is_file():
        cmd = [sys.executable, str(HERE / "train_oof.py"), "--arm", "SET", "--seed", str(seed), "--nq", "8", "--save-lp", "--tag", cfg["tag"]] + cfg["args"]
        with open(TD / f"log_{cfg['tag']}_s{seed}.txt", "w") as fh:
            subprocess.run(cmd, check=True, stdout=fh, stderr=subprocess.STDOUT)
    return f


def score(path):
    z = np.load(path); lp = z["q_lp"].astype(np.float64); fq = z["q_fold"]; y = z["pool_level"][z["q_pool"]].astype(int); pl = z["pool_player"][z["q_pool"]]
    cnt = np.bincount(y, minlength=10); w = (1.0 / (10 * cnt))[y]; lpb = np.zeros_like(lp)
    for f in range(5):                                                     # 11/15 第二十一組：偏移擬合的類別權重只用該折訓練側（舊版用全部 OOF）
        tr, te = fq != f, fq == f; ctr = np.bincount(y[tr], minlength=10); X = torch.tensor(lp[tr]); t = torch.tensor(y[tr]); ww = torch.tensor((1.0 / (10 * np.maximum(ctr, 1)))[y[tr]]); b = torch.zeros(10, dtype=torch.float64, requires_grad=True)
        opt = torch.optim.LBFGS([b], max_iter=200, line_search_fn="strong_wolfe")
        def cl():
            opt.zero_grad(); l = (TF.cross_entropy(X + b, t, reduction="none") * ww).sum() / ww.sum() + 1e-4 * (b ** 2).sum(); l.backward(); return l
        opt.step(cl); lpb[te] = lp[te] + b.detach().numpy()
    lpb = lpb - np.log(np.exp(lpb).sum(1, keepdims=True)); p = np.exp(lpb); pr = (p @ K).argmax(1)
    o = np.where(pr == y, 1.0, np.where(np.abs(pr - y) == 1, math.exp(-1), 0.0))
    return {"o": o, "y": y, "pl": pl, "fq": fq, "nll": float(-(w * lpb[np.arange(len(y)), y]).sum() / w.sum())}


def cmp(a, b):
    y = a["y"]; d = a["o"] - b["o"]; sc = lambda v, s: float(np.mean([v[s & (y == c)].mean() for c in range(10)]))
    allm = np.ones(len(y), bool); ups = np.unique(a["pl"]); byp = {q: np.flatnonzero(a["pl"] == q) for q in ups}; rng = np.random.default_rng(0); bs = []
    for _ in range(300):
        ix = np.concatenate([byp[q] for q in rng.choice(ups, len(ups))]); yy = y[ix]; bs.append(np.mean([d[ix][yy == c].mean() for c in range(10)]))
    return {"delta": round(sc(d, allm), 5), "ci": [round(float(x), 5) for x in np.percentile(bs, [2.5, 97.5])], "folds": [round(sc(d, a["fq"] == f), 5) for f in range(5)],
            "score": round(sc(a["o"], allm), 5), "nll": round(a["nll"], 5), "nll_base": round(b["nll"], 5)}


def main():
    cfgs = json.loads(Path(sys.argv[1]).read_text()); name = sys.argv[2]; res = {"stage1": {}, "stage2": {}}
    base = score(run(cfgs[0], 1)); res["stage1"][cfgs[0]["tag"]] = {"score": None}
    for c in cfgs[1:]:
        r = cmp(score(run(c, 1)), base); res["stage1"][c["tag"]] = r; print("第一階段", c["tag"], json.dumps(r, ensure_ascii=False), flush=True)
        (TD / f"{name}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    top = sorted([c for c in cfgs[1:]], key=lambda c: -res["stage1"][c["tag"]]["delta"])[:3]
    for c in top:
        ds = [res["stage1"][c["tag"]]["delta"]]
        for seed in (2, 3):
            r = cmp(score(run(c, seed)), score(run(cfgs[0], seed))); ds.append(r["delta"]); res["stage2"].setdefault(c["tag"], {})[f"s{seed}"] = r
        res["stage2"][c["tag"]]["mean_delta"] = round(float(np.mean(ds)), 5); print("第二階段", c["tag"], ds, flush=True)
        (TD / f"{name}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1))
    best = max(top, key=lambda c: res["stage2"][c["tag"]]["mean_delta"])
    res["selected"] = best if res["stage2"][best["tag"]]["mean_delta"] > 0 else None
    (TD / f"{name}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1)); print("選定", json.dumps(res["selected"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
