"""分支二的項目封裝與合併、十級機率轉提交格式。repo 根目錄執行。
子指令：
  topq <npz> <lp 鍵> <題號鍵|-> <輸出 parquet>：測試 800 題對數機率 → parquet（question_id、pred_rank〔期望分數解碼〕、num_games、p_D…p_6D）；
      題號鍵為 - 時以 exp/t2/test_20261104/q/questions.csv 列序。
  p16items XD：把擴大版 Set Transformer（mzse_20261120/item_SETSEOOEPALLXD.npz）與對手辨識模型（item_D1r_XD.npz）寫成合併程式的項目
      SETSEOOEPALLXD、d1r_XD（pool_20261108/items_m/*.npz、items/*_test.npz）；6,000 題中含 HD≥2 局的題（非測試型）沿用 b3 版
      SETSEOOEPALL／d1r_E 的值（擴大版的 token 不含 HD≥2 局）。
  p16deploy <名稱> <X 項目> <D1r 項目>：cvmerge_20261108/deploy.py --items <D1r>,<X> --name <名稱> → deploy_<名稱>/test_<名稱>.parquet。
用法：python exp/t2/analysis/mzse_20261120/make_blend_sub.py <子指令> …"""
import csv, importlib.util, subprocess, sys
from pathlib import Path
import numpy as np, pandas as pd
LV = ["D", "C", "B", "A", "1D", "2D", "3D", "4D", "5D", "6D"]; K = np.array([[1.0 if i == j else (np.exp(-1) if abs(i - j) == 1 else 0.0) for j in range(10)] for i in range(10)])
D = Path("exp/t2/analysis/mzse_20261120"); CV = Path("exp/t2/analysis/cvmerge_20261108"); POOL = Path("exp/t2/analysis/pool_20261108"); TQ = Path("exp/t2/test_20261104/q/questions.csv")
csv.field_size_limit(1 << 30); TROWS = list(csv.DictReader(open(TQ, encoding="utf-8", newline=""))); QIDS = [r["question_id"] for r in TROWS]; NG = {r["question_id"]: int(r["num_games"]) for r in TROWS}


def topq(npz, key, qkey, out):
    z = np.load(npz, allow_pickle=True); lp = z[key].astype(np.float64); assert lp.shape == (800, 10) and np.isfinite(lp).all()
    q = [str(x) for x in z[qkey]] if qkey != "-" else QIDS; assert q == QIDS, "題序與 questions.csv 不同"
    p = np.exp(lp); p = p / p.sum(1, keepdims=True); pr = [LV[i] for i in (p @ K).argmax(1)]
    df = pd.DataFrame({"question_id": q, "pred_rank": pr, "num_games": [NG[x] for x in q], **{f"p_{l}": p[:, k] for k, l in enumerate(LV)}})
    Path(out).parent.mkdir(parents=True, exist_ok=True); df.to_parquet(out, index=False); print("寫出", out, flush=True); return df


def p16items(v="XD"):
    assert v == "XD"
    s = importlib.util.spec_from_file_location("evalset", "exp/t2/analysis/evalset_20261203/evalset.py"); ES = importlib.util.module_from_spec(s); s.loader.exec_module(ES)
    m = ES.load()["tl"]
    (POOL / "items_m").mkdir(parents=True, exist_ok=True); (POOL / "items").mkdir(parents=True, exist_ok=True)
    for new, src_new, old in ((f"SETSEOOEPALL{v}", D / f"item_SETSEOOEPALL{v}.npz", "SETSEOOEPALL"), (f"d1r_{v}", D / f"item_D1r_{v}.npz", "d1r_E")):
        zn = np.load(src_new); zo = np.load(POOL / "items_m" / f"{old}.npz", allow_pickle=True); l = np.where(m[:, None], zn["l"], zo["l"]); assert l.shape == (6000, 10) and np.isfinite(l).all()
        np.savez_compressed(POOL / "items_m" / f"{new}.npz", l=l, kind=np.array("add")); np.savez_compressed(POOL / "items" / f"{new}_test.npz", l=zn["l_test"].astype(np.float64), qids=np.array(QIDS))
        print("寫出項目", new, "非測試型題沿用 b3 版", int((~m).sum()), "題", flush=True)


def p16deploy(name, xitem, ditem):
    subprocess.run([sys.executable, str(CV / "deploy.py"), "--items", f"{ditem},{xitem}", "--name", name], check=True)
    return topq(CV / f"deploy_{name}" / "probs_test.npz", "lp", "qids", CV / f"deploy_{name}" / f"test_{name}.parquet")


if __name__ == "__main__":
    c = sys.argv[1] if len(sys.argv) > 1 else ""
    if c == "topq":
        topq(*sys.argv[2:6])
    elif c == "p16items":
        p16items(*sys.argv[2:3])
    elif c == "p16deploy":
        p16deploy(*sys.argv[2:5])
    else:
        raise SystemExit(__doc__)
