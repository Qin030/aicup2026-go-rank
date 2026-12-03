"""P16X（事前登錄 ACT-ce0417f7ba514826；APR-20261120-02）：擴大資料重訓的 X 候選 item_SETSEOOEPALLX（oppset_train SET、tag SEOOEPALLX、token train_tokens_full.npz、種子 1～5；
評估 token eval_tokens_se_ooep_ALL）。由 comp_20261119/predict_all301.py 複製：自我核對改為以既有 SETSEOOEPALL 檢查點重算須等於 comp_20261119/item_SETSEOOEPALL.npz。
用法（repo 根目錄、筆電）：python exp/t2/analysis/mzse_20261120/predict_p16x.py → mzse_20261120/item_SETSEOOEPALLX.npz"""
import hashlib, importlib.util, json, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path.cwd())); sys.path.insert(0, "exp/t2/analysis/oppset_20261114")
import oppset_lib as L
from src.t2_strength import r2_07_ensemble as E
D = Path("exp/t2/analysis/mzse_20261120"); DC = Path("exp/t2/analysis/comp_20261119"); DA = Path("exp/t2/analysis/allp_20261119"); TOK = Path("exp/t2/analysis/oo_20261116/eval_tokens_se_ooep.npz"); torch.set_num_threads(4)


def load(n, p):
    s = importlib.util.spec_from_file_location(n, p); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


J2 = load("oppset_judge2", "exp/t2/analysis/oppset_20261114/oppset_judge2.py")


def sha(f):
    h = hashlib.sha256()
    with open(f, "rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


Z = np.load(TOK, allow_pickle=True)
PARTS = {"c": (Z["Xc"], Z["Ec"], Z["okc"], Z["gc"]), "v": (Z["Xv"], Z["Ev"], Z["okv"], Z["gv"]), "t": (Z["Xt"], Z["Et"], Z["okt"], Z["gt"])}
TOKA = Path("exp/t2/analysis/oo_20261116/eval_tokens_se_ooep_ALL.npz"); ZA = np.load(TOKA, allow_pickle=True)
PARTS_A = {"c": (ZA["Xc"], ZA["Ec"], ZA["okc"], ZA["gc"]), "v": (ZA["Xv"], ZA["Ev"], ZA["okv"], ZA["gv"]), "t": (ZA["Xt"], ZA["Et"], ZA["okt"], ZA["gt"])}


def run(ckpts, parts=("c", "v", "t"), P_=None):
    P_ = PARTS if P_ is None else P_
    """同 oppset_judge2.predict 的單模型推論；回傳 {part: [每種子 lp]}。"""
    outs = {p: [] for p in parts}
    for ck in ckpts:
        c = torch.load(ck, weights_only=False); om = (c.get("config") or {}).get("ordinal"); am = (c.get("config") or {}).get("aux")
        L.W = int((c.get("config") or {}).get("width", 128))                  # step-299：依 checkpoint 寬度建模與推論
        net = L.make_ord("SET", om, int(c.get("d_in", 50))) if om else (L.make_aux("SET", am, int(c.get("d_in", 50))) if am else L.make("SET", int(c.get("d_in", 50))))
        net.load_state_dict(c["state"]); net.eval()
        for part in parts:
            X, Ee, ok, g = P_[part]; x, e, m, nh = J2.tensors(((X - c["mu"]) / c["sd"]).astype(np.float32), Ee, ok, g)
            with torch.no_grad():
                lp = torch.cat([torch.log_softmax(net(torch.from_numpy(x[i:i + 500]), torch.from_numpy(m[i:i + 500]), torch.from_numpy(e[i:i + 500]), torch.from_numpy(nh[i:i + 500])), 1)
                                for i in range(0, len(x), 500)]).numpy().astype(np.float64)
            outs[part].append(lp)
    L.W = 128
    return outs


def ck(prefix, d, seeds):
    p = [d / f"{prefix}_s{s}.pt" for s in seeds]; miss = [str(x) for x in p if not x.is_file()]
    if miss:
        raise SystemExit(f"缺 checkpoint {miss}")
    return p


def save(name, l, lt, spec):
    assert l.shape == (6000, 10) and lt.shape == (800, 10) and np.isfinite(l).all() and np.isfinite(lt).all()
    np.savez_compressed(D / f"item_{name}.npz", l=l, l_test=lt, spec=np.array(json.dumps(spec, sort_keys=True))); print("完成", name, flush=True)


def main():
    S = 5
    ref = np.load(DC / "item_SETSEOOEPALL.npz"); o = run(ck("SETSEOOEPALL", DC / "models", range(1, S + 1)), P_=PARTS_A)
    l5 = np.concatenate([E._mean_log(o["c"]), E._mean_log(o["v"])]); d5 = max(np.abs(l5 - ref["l"]).max(), np.abs(E._mean_log(o["t"]) - ref["l_test"]).max())
    print("自我核對 SETSEOOEPALL s1–5 最大差", d5, flush=True); assert d5 < 1e-9, d5
    cks = ck("SETSEOOEPALLX", D / "p16x_models", range(1, S + 1))
    for p in cks:
        c_ = torch.load(p, weights_only=False); cf = c_["config"]; assert cf.get("width") == 64 and abs(cf["lr"] - 1e-4) < 1e-12 and int(c_["d_in"]) == 92 and cf.get("n20_sub") == 0.5 and "train_tokens_full" in cf["tokens"], (p, cf)
    o = run(cks, P_=PARTS_A)
    save("SETSEOOEPALLX", np.concatenate([E._mean_log(o["c"]), E._mean_log(o["v"])]), E._mean_log(o["t"]),
         {"name": "SETSEOOEPALLX", "seeds": list(range(1, S + 1)), "tokens_eval": str(TOKA), "tokens_eval_sha256": sha(TOKA), "ckpt_sha256": [sha(c) for c in cks], "aggregate": "mean_prob_then_log", "width": 64, "lr": 1e-4, "n20_sub": 0.5})


if __name__ == "__main__":
    main()
