"""b3 版 Set Transformer 的推論：comp_20261119/models/SETSEOOEPALL_s{1..5}.pt（oppset_train --arms SET --tag SEOOEPALL --tokens ../oo_20261116/train_tokens_se_ooep_ALL.npz
--lr 1e-4 --width 64 --n20-sub 0.5）套到評估 token oo_20261116/eval_tokens_se_ooep_ALL.npz（Calibration、Validation、測試題），每種子 log_softmax 後以 E._mean_log 平均。
依 checkpoint config 的 width 設 oppset_lib.W（推論期間保持，結束還原 128）；checkpoint 須 config.width==64、lr==1e-4、d_in==92。
用法（repo 根目錄）：python exp/t2/analysis/comp_20261119/predict_all301.py
輸出 exp/t2/analysis/comp_20261119/item_SETSEOOEPALL.npz（l 6,000×10、l_test 800×10、spec＝模型 SHA-256）。"""
import hashlib, importlib.util, json, sys
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path.cwd())); sys.path.insert(0, "exp/t2/analysis/oppset_20261114")
import oppset_lib as L
from src.t2_strength import r2_07_ensemble as E
D = Path("exp/t2/analysis/comp_20261119"); DA = Path("exp/t2/analysis/allp_20261119"); TOK = Path("exp/t2/analysis/oo_20261116/eval_tokens_se_ooep.npz"); torch.set_num_threads(4)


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
    cks = ck("SETSEOOEPALL", D / "models", range(1, S + 1))
    for p in cks:
        c_ = torch.load(p, weights_only=False); cf = c_["config"]; assert cf.get("width") == 64 and abs(cf["lr"] - 1e-4) < 1e-12 and int(c_["d_in"]) == 92, (p, cf)
    o = run(cks, P_=PARTS_A)
    save("SETSEOOEPALL", np.concatenate([E._mean_log(o["c"]), E._mean_log(o["v"])]), E._mean_log(o["t"]),
         {"name": "SETSEOOEPALL", "seeds": list(range(1, S + 1)), "tokens": str(TOKA), "tokens_sha256": sha(TOKA), "ckpt_sha256": [sha(c) for c in cks], "aggregate": "mean_prob_then_log", "width": 64, "lr": 1e-4, "n20_sub": 0.5})


if __name__ == "__main__":
    main()
