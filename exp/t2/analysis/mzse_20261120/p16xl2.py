"""組裝與推論使用部署版檢索特徵的 Set Transformer：
擴大版 X 的對手檢索 R（第 0～21 欄）／OO（第 53～64 欄）改用部署版（ret_full_dep.npz＝build_full_ret_dep.py；與現行 X 的 b3 訓練 token、評估／測試 token 同定義），
其餘 token 欄位維持不變。擬合與推論以字串替換後執行 p16x_sources.py、predict_p16x.py 的程式，
每處替換須恰好命中預期次數。
子指令（筆電 repo 根目錄）：
  assemble：pulled/train_tokens_full.npz 的 0～21、53～64 欄換成 pulled/ret_full_dep.npz 的 R → pulled/train_tokens_full_dep.npz、pulled/xtok50_dep.npz（其餘欄須逐位相同）
  fit --train <xtok50_dep> --d1r-only：p16x_sources.py fit --d1r-only → item_D1r_XD.npz
  verify-rows：核對部署版 token 與 b3 token 的列序、標籤及非檢索欄。
  predict：predict_p16x.py（含既有 SETSEOOEPALL 自我核對）的 X 換成 SETSEOOEPALLXD（p16x_models、token 須為 train_tokens_full_dep）→ item_SETSEOOEPALLXD.npz
用法：python exp/t2/analysis/mzse_20261120/p16xl2.py <子指令> …"""
import os, sys
from pathlib import Path
import numpy as np
D = Path("exp/t2/analysis/mzse_20261120"); P = D / "pulled"


def src(fn, rpl, cut=True):
    s = open(D / fn, encoding="utf-8").read()
    if cut:
        s = s[:s.index('\nif __name__ == "__main__":')]
    for a, b, n in rpl:
        assert s.count(a) == n, f"{fn} 找到 {s.count(a)} 處（應 {n}）：{a}"; s = s.replace(a, b)
    return compile(s, f"{fn}(p16xl2)", "exec")


def assemble():
    o1, o2 = P / "train_tokens_full_dep.npz", P / "xtok50_dep.npz"; assert not o1.exists() and not o2.exists(), "已存在"
    z = dict(np.load(P / "train_tokens_full.npz")); R = np.load(P / "ret_full_dep.npz")["R"]; X0 = z["X"]; assert R.shape == (len(X0), 34) and X0.shape == (818685, 92) and np.isfinite(R).all()
    X = X0.copy(); X[:, 0:22] = R[:, :22]; X[:, 53:65] = R[:, 22:]; rc = list(range(0, 22)) + list(range(53, 65)); oc = [c for c in range(92) if c not in rc]
    assert np.array_equal(X[:, oc], X0[:, oc]) and X.dtype == X0.dtype
    ch = float((np.abs(X[:, rc] - X0[:, rc]) > 1e-6).any(1).mean()); flip = float((X[:, 11:21].argmax(1) != X0[:, 11:21].argmax(1)).mean())
    print("assemble：檢索欄有變的列比例", round(ch, 4), "R 最近鄰等級互換", round(flip, 4), flush=True)
    z["X"] = X; np.savez(P / "train_tokens_full_dep.tmp.npz", **z); os.replace(P / "train_tokens_full_dep.tmp.npz", o1)
    np.savez(P / "xtok50_dep.tmp.npz", X=X[:, :50].astype(np.float32), y=z["y"], player=z["player"]); os.replace(P / "xtok50_dep.tmp.npz", o2); print("完成", o1, o2, flush=True)


def run(fn, rpl, call=None, cut=True):                                              # 各原檔在獨立命名空間執行（不覆寫本檔名稱）
    ns = {"__name__": f"{fn}(p16xl2)", "__builtins__": __builtins__}; exec(src(fn, rpl, cut), ns)
    if call:
        ns[call]()


def fit():
    assert "--d1r-only" in sys.argv and "xtok50_dep" in sys.argv[sys.argv.index("--train") + 1], "須 --train …xtok50_dep… --d1r-only"
    assert not (D / "item_D1r_XD.npz").exists(), "item_D1r_XD.npz 已存在"
    run("p16x_sources.py", [('D / "item_D1r_X.npz"', 'D / "item_D1r_XD.npz"', 1)], "fit")


def predict():
    assert not (D / "item_SETSEOOEPALLXD.npz").exists(), "item_SETSEOOEPALLXD.npz 已存在"
    verify_rows()
    run("predict_p16x.py", [('ck("SETSEOOEPALLX", D / "p16x_models"', 'ck("SETSEOOEPALLXD", D / "p16x_models"', 1),
                            ('"train_tokens_full" in cf["tokens"]', '"train_tokens_full_dep" in cf["tokens"]', 1),
                            ('save("SETSEOOEPALLX",', 'save("SETSEOOEPALLXD",', 1), ('{"name": "SETSEOOEPALLX",', '{"name": "SETSEOOEPALLXD",', 1)], "main")


def verify_rows():
    import pandas as pd
    gf = Path("exp/t2/mzse_full_local/games_full.parquet")
    M = np.load("exp/t2/analysis/pid_20261110/meta.npz", allow_pickle=True); src_ = list(M["sources"]); gidx = {(src_[s_], int(r_)): i for i, (s_, r_) in enumerate(zip(M["src"], M["row"]))}
    g = pd.read_parquet(gf, columns=["source", "row"]); mi = np.array([gidx[(s_, int(r_))] for s_, r_ in zip(g["source"], g["row"])])
    tok = np.load("exp/t2/analysis/oo_20261116/train_tokens_se_ooep_ALL.npz"); tgi = np.load("exp/t2/analysis/oo_20261116/tok_gi.npy"); tpos = {int(m_): i for i, m_ in enumerate(tgi)}
    b3 = np.array([tpos.get(int(m_), -1) for m_ in mi]); bi = np.flatnonzero(b3 >= 0); z = np.load(P / "train_tokens_full_dep.npz"); X = z["X"][bi].astype(np.float64); O = tok["X"][b3[bi]].astype(np.float64)
    assert (z["y"][bi] == tok["y"][b3[bi]]).all() and (z["player"][bi] == tok["player"][b3[bi]]).all(), "b3 局的標籤／玩家與現行 token 不同（列序錯）"
    rc = list(range(0, 22)) + list(range(53, 65)); oc = [c for c in range(92) if c not in rc]; d = np.abs(X - O)
    out = {"b3_rows": int(len(bi)), "nonret_maxabs": float(d[:, oc].max()), "ret_col_meanabs_max": float(d[:, rc].mean(0).max()), "top1_flip_R": float((X[:, 11:21].argmax(1) != O[:, 11:21].argmax(1)).mean())}
    print("列序核對", out, flush=True); assert out["nonret_maxabs"] < 1e-3 and out["ret_col_meanabs_max"] < 1e-3 and out["top1_flip_R"] < 0.005, out


if __name__ == "__main__":
    {"assemble": assemble, "fit": fit, "predict": predict, "verify-rows": verify_rows}[sys.argv[1]]()
