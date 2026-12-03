"""分支一：官方 MiniZero（MZO）局分數＋題目層分類頭（HEAD_SR）的部署推論。H200、repo 根目錄執行。
R2_H_R34=iso → MZOH5h（Train 側每局檢索特徵 ret_b3.npy）；dep → MZOH5Dh（/mnt/aicup/mzse/ret_b3_dep.npy）；其餘完全相同。
Train 側每局向量（174,180 局，hslse_20261114/games.parquet 列序；157 欄）：MZO 目標方／對手方局分數（A 半模型打 B 半、B 打 A 半，各以該打分模型的目標方分數
平均／SD 標準化）、局面分數 SD（同尺度）、log 局面數、XF 82 欄（目標方，同 make_sgf.py）、HD×執色 one-hot 6、
HumanSL 主幹表徵（自己＋對手 768＋768 → 標準化 → PCA 64，無標籤擬合；缺值→0＋旗標）。
題目頭：逐局 MLP（→64）→ 題內遮罩 mean＋std → ＋N one-hot → MLP → 十級；損失＝類別等權 CE＋（1 − 期望官方分數 Σ_k p_k K[y,k]）。
訓練：Train 偽題（tsf_20261119 的 train_ok，去掉含 HD≥2 局與 MZO 分數缺值的題），種子 1～5 各訓一個頭（各留 10% 玩家當 dev 早停：
dev 類別等權官方分數、patience 4、最多 40 輪；Adam 1e-3、wd 1e-4、批 512 題）。
評估端（Calibration 2,000＋Validation 4,000＋測試 800 題）每局向量同 Train 定義（PCA 投影沿用 Train 擬合），MZO 欄改用 v1 半邊模型
A（weight_iter_3000）、B（weight_iter_4000）在評估集的打分，各以評估集全體目標方分數平均／SD 標準化（不用標籤）；十級機率在 2 模型×5 頭上平均。
輸入：/mnt/aicup/mzse/score_MZO_{A_on_B,B_on_A}{,_opp}.parquet、emb_MZO_*.npz、eval/evalscore_MZO_{v1A3000,v1B4000}.parquet 等（見 README 5.9）。
輸出：/mnt/aicup/mzse/eval/qhead_deploy5h_<iso|dep>_lp.npz（lp6000、lp_test、test_qids、norm）。
用法：R2_H_R34=iso|dep python exp/t2/analysis/mzse_20261120/qhead_deploy5h.py"""
import csv, importlib.util, json, os, re, sys
from pathlib import Path
import numpy as np, pandas as pd, torch, torch.nn as nn
sys.path.insert(0, ".")
R34 = os.environ["R2_H_R34"]; assert R34 in ("iso", "dep")
EA, EB = "/mnt/aicup/mzse/eval/evalscore_MZO_v1A3000.parquet", "/mnt/aicup/mzse/eval/evalscore_MZO_v1B4000.parquet"; assert Path(EA).exists() and Path(EB).exists()
OUTH = Path(f"/mnt/aicup/mzse/eval/qhead_deploy5h_{R34}_lp.npz"); assert not OUTH.exists(), f"{OUTH} 已存在"


def load(n, p):
    s = importlib.util.spec_from_file_location(n, p); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


T = load("tsf", "exp/t2/analysis/tsf_20261119/tsf.py"); torch.set_num_threads(6)                    # CPU 執行緒數同原執行
M = load("mzse", "exp/t2/analysis/mzse_20261120/mzse.py"); csv.field_size_limit(1 << 30)
META = pd.read_parquet("exp/t2/analysis/hslse_20261114/games.parquet"); N = len(META); HALF = META["half"].to_numpy()
HD = pd.read_parquet("exp/t2/analysis/kwr_20261117/kwr_train.parquet")["hd"].to_numpy(); assert len(HD) == N
O_ = Path("/mnt/aicup/mzse"); RET = M.OUT / "ret_b3.npy" if R34 == "iso" else O_ / "ret_b3_dep.npy"
y, qn, qg = T.y, T.qn, T.qg; ok = T.train_ok()
HD2Q = np.array([(HD[qg[i, :qn[i]]] >= 2).any() for i in range(len(qn))]); ok = ok & ~HD2Q
f_ = lambda a, h, o, sfx="": O_ / f"score_{a}_{h}_on_{o}{sfx}.parquet"; P2 = lambda a: ((f_(a, "A", "B"), f_(a, "B", "A")), (f_(a, "A", "B", "_opp"), f_(a, "B", "A", "_opp")))
dev = "cuda"; torch.manual_seed(1); _d = np.abs(np.arange(10)[:, None] - np.arange(10)[None]); KM = torch.tensor(T.SM, dtype=torch.float32, device=dev)


def raw(f, who):                                                                   # 打分檔：局唯一、恰為另一半全部局、分數有限、SD>0
    d = pd.read_parquet(f); gi = d["game"].to_numpy(); v = d["mean"].to_numpy(np.float64).copy()
    assert len(np.unique(gi)) == len(gi) and set(gi.tolist()) == set(np.flatnonzero(HALF == who).tolist()), f"{f.name}：局集合不是 {who} 半全部局"
    assert np.isfinite(v).all() and v.std() > 0, f"{f.name}：分數非有限或 SD＝0"
    return gi, v


def game_scores2(own, opp):                                                         # (目標方, 對手方) 標準化局分數；對手方用同一打分模型目標方分數的平均／SD（同尺度）
    go, gp = np.full(N, np.nan), np.full(N, np.nan)
    for k, who in ((0, "B"), (1, "A")):
        gi, v = raw(own[k], who); pi, pv = raw(opp[k], who); assert np.array_equal(gi, pi); mu, sd = v.mean(), v.std()
        go[gi] = (v - mu) / sd; gp[gi] = (pv - mu) / sd
    return go, gp


# ---------- 每局向量 ----------
go, gp = game_scores2(*P2("MZO")); sdg = np.full(N, np.nan); npos = np.zeros(N)
for h, o in (("A", "B"), ("B", "A")):
    _, v = raw(f_("MZO", h, o), o); e = np.load(O_ / f"emb_MZO_{h}_on_{o}.npz"); assert (e["game"] == np.flatnonzero(HALF == o)).all()
    sdg[e["game"]] = e["sd"] / v.std(); npos[e["game"]] = e["n"]
kw = pd.read_parquet("exp/t2/analysis/kwr_20261117/kwr_train.parquet"); miss = kw["r_win"].isna().to_numpy(); rw, rl, rlast = (np.nan_to_num(kw[c].to_numpy()) for c in ("r_win", "r_lead", "r_last"))
X0 = np.load("exp/t2/analysis/traj_20261119/iso_traj_T.npz")["X0"]; T23 = X0[:, 65:88].astype(np.float64); zz = np.load(M.OUT / "movenum.npz"); gl = np.log(np.clip(zz["glen"].astype(np.float64), 1, 320)) / 6
XF = np.concatenate([np.stack([rw, rl / 30, rlast, miss.astype(float)], 1), gl[:, None], (T23 - T23.mean(0)) / (T23.std(0) + 1e-9), M.s_feats(X0[:, 29:49], "own"), M.r_feats(np.load(RET))], 1)
white = META["color"].str.strip().str.lower().eq("w").to_numpy(); HC = np.zeros((N, 6)); HC[np.arange(N), np.clip(HD, 0, 2) * 2 + white.astype(int)] = 1
key = {(s, int(r)): i for i, (s, r) in enumerate(zip(META["source"], META["row"]))}; EM = np.zeros((N, 1536), np.float32); hasE = np.zeros(N, bool)
for k_, nm in ((0, "own"), (1, "opponent")):
    z = np.load(f"exp/t2/analysis/hslpt_20261107/emb_train_{nm}.npz", allow_pickle=True); zE, zn, zk = z["emb"], z["n"], z["keys"]   # 只讀一次（npz 每次取鍵都會重讀整個陣列）
    for j, d in enumerate(map(json.loads, zk)):
        i = key.get((d["source"], int(d["row"])))
        if i is not None and zn[j] > 0:
            EM[i, 768 * k_:768 * (k_ + 1)] = zE[j]; hasE[i] |= k_ == 0
mu_, sd_ = EM[hasE].mean(0), EM[hasE].std(0) + 1e-6; _, _, vt = np.linalg.svd(((EM[hasE] - mu_) / sd_)[np.random.default_rng(0).choice(int(hasE.sum()), min(40000, int(hasE.sum())), replace=False)], full_matrices=False)
PC = np.where(hasE[:, None], ((EM - mu_) / sd_) @ vt[:64].T, 0.0) / 10
G = np.concatenate([np.c_[np.nan_to_num(go), np.nan_to_num(gp), np.nan_to_num(sdg), np.log(np.maximum(npos, 1)) / 6], XF, HC, PC, (~hasE)[:, None].astype(float)], 1).astype(np.float32); D = G.shape[1]
okg = np.isfinite(go) & np.isfinite(gp); ok = ok & np.array([okg[qg[i, :qn[i]]].all() for i in range(len(qn))]); print("每局向量", G.shape, "題數", int(ok.sum()), flush=True)
Q = len(qn); XI = np.zeros((Q, 20), np.int64); MK = np.zeros((Q, 20), np.float32); NH = np.zeros((Q, 4), np.float32)
for i in range(Q):
    XI[i, :qn[i]] = qg[i, :qn[i]]; MK[i, :qn[i]] = 1; NH[i, [5, 10, 15, 20].index(int(qn[i]))] = 1
KP = KM - torch.tensor(0.5 * np.maximum(0, _d - 1), dtype=torch.float32, device=dev)   # 答錯懲罰分數表（差 2 級 −0.5、差 3 級 −1.0…）
Gt = torch.from_numpy(G).to(dev); XIt, MKt, NHt, Yt = (torch.from_numpy(a).to(dev) for a in (XI, MK, NH, y.astype(np.int64)))


class QHead(nn.Module):
    def __init__(self, d):
        super().__init__(); self.phi = nn.Sequential(nn.Linear(d, 128), nn.ReLU(), nn.Linear(128, 64), nn.ReLU()); self.rho = nn.Sequential(nn.Linear(132, 64), nn.ReLU(), nn.Linear(64, 10))
    def forward(self, ix):
        h = self.phi(Gt[XIt[ix]]); m = MKt[ix][:, :, None]; c = m.sum(1); mu = (h * m).sum(1) / c; sd = (((h - mu[:, None]) ** 2) * m).sum(1).div(c).clamp_min(1e-6).sqrt()
        return self.rho(torch.cat([mu, sd, NHt[ix]], 1))


def official_np(lp, yy):
    return T.MT.official(lp, yy)


def train_fold(trq, teq, sr, seed=1):                                                 # sr：None＝CE、"sr"＝評分規則、"srp"＝評分規則＋答錯懲罰
    rng = np.random.default_rng(seed); torch.manual_seed(seed); pls = np.unique(T.qpl[trq]); dvp = set(rng.choice(pls, len(pls) // 10, replace=False).tolist())
    isdv = np.isin(T.qpl[trq], list(dvp)); tr_, dv_ = trq[~isdv], trq[isdv]; cnt = np.bincount(y[tr_], minlength=10); cw = torch.tensor(len(tr_) / (10 * cnt), dtype=torch.float32, device=dev)
    net = QHead(D).to(dev); opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-4); best, bad, state, hist = -1, 0, None, []
    def dev_eval():
        net.eval()
        with torch.no_grad():
            lp = torch.log_softmax(net(torch.from_numpy(dv_).to(dev)), 1).cpu().numpy()
        net.train(); o = official_np(lp, y[dv_]); p = np.exp(lp); conf = (p @ KM.cpu().numpy())[np.arange(len(lp)), [int(np.argmax(r @ KM.cpu().numpy())) for r in p]]
        return float(np.mean([o[y[dv_] == c].mean() for c in range(10)])), float(conf.mean()), float(o.mean())
    for ep in range(40):
        perm = rng.permutation(tr_)
        for s in range(0, len(perm), 512):
            ix = torch.from_numpy(perm[s:s + 512]).to(dev); lg = net(ix); yy = Yt[ix]; w = cw[yy]; lp = torch.log_softmax(lg, 1)
            loss = -(w * lp.gather(1, yy[:, None])[:, 0]).sum() / w.sum()
            if sr:
                es = (lp.exp() * (KP if sr == "srp" else KM)[yy]).sum(1); loss = loss + (w * (1 - es)).sum() / w.sum()
            opt.zero_grad(); loss.backward(); opt.step()
        sc, conf, act = dev_eval(); hist.append({"epoch": ep + 1, "dev_score_balanced": round(sc, 4), "dev_conf_mean": round(conf, 4), "dev_actual_mean": round(act, 4)})
        if sc > best + 1e-4:
            best, bad, state = sc, 0, {k: v.detach().clone() for k, v in net.state_dict().items()}
        else:
            bad += 1
            if bad >= 4:
                break
    net.load_state_dict(state); net.eval(); return net, hist


NETS = [train_fold(np.flatnonzero(ok), None, "sr", seed=s_) for s_ in (1, 2, 3, 4, 5)]; print("5 頭訓練完成", [h_[-1] for _, h_ in NETS], flush=True)

# ---------- 評估集每局向量 ----------
z = np.load("exp/t2/analysis/allp_20261119/seq_rows.npz", allow_pickle=True); part = z["part"]; n = len(part); ic, iv, it = (np.flatnonzero(part == p) for p in "cvt")
QE = [ic[np.array(g)] for g in z["gc"]] + [iv[np.array(g)] for g in z["gv"]] + [it[np.array(g)] for g in z["gt"]]; assert len(QE) == 6800
_EH = [pd.read_parquet(p_) for p_ in (EA, EB)]; assert all((e_["row"].to_numpy() == np.arange(n)).all() for e_ in _EH) and (_EH[0]["own_n"].to_numpy() == _EH[1]["own_n"].to_numpy()).all()
_ZH = [((e_["own"].to_numpy() - e_["own"].mean()) / e_["own"].std(), (e_["opp"].to_numpy() - e_["own"].mean()) / e_["own"].std(), e_["own_sd"].to_numpy() / e_["own"].std()) for e_ in _EH]
goE, gpE, sdgE = _ZH[0]; nposE = _EH[0]["own_n"].to_numpy(); mu_e, sd_e = np.array([e_["own"].mean() for e_ in _EH]), np.array([e_["own"].std() for e_ in _EH])   # 先以 A 組每局向量（B 另算）
hdE = np.load(M.EVD / "hd.npy").astype(int); kwE = pd.read_parquet("exp/t2/analysis/kwr_20261117/kwr_eval.parquet"); assert len(kwE) == n and (kwE["hd"].to_numpy() == hdE).all()
missE = kwE["r_win"].isna().to_numpy(); rwE, rlE, rlastE = (np.nan_to_num(kwE[c].to_numpy()) for c in ("r_win", "r_lead", "r_last"))
mvlen = np.array([len(re.findall(r";[BW]\[[a-s]{2}\]", l)) for l in open("/mnt/aicup/mzo/eval_own.sgf").read().splitlines()]); assert len(mvlen) == n
TE = np.load(M.EVD / "traj_eval.npy").astype(np.float64); tmu, tsd = M.t_stats()
XFE = np.concatenate([np.stack([rwE, rlE / 30, rlastE, missE.astype(float)], 1), (np.log(np.clip(mvlen.astype(np.float64), 1, 320)) / 6)[:, None], (TE - tmu) / tsd,
                      M.s_feats(np.load(M.EVD / "hsl_eval.npy"), "own"), M.r_feats(np.load(M.EVD / "ret_eval.npy"))], 1)
assert XFE.shape == (n, 82) and np.isfinite(XFE).all()
whiteE = np.char.lower(z["color"].astype(str)) == "w"; HCE = np.zeros((n, 6)); HCE[np.arange(n), np.clip(hdE, 0, 2) * 2 + whiteE.astype(int)] = 1
vq = [r["question_id"] for r in csv.DictReader(open("data/splits/r2/questions_validation/questions.csv", encoding="utf-8"))]; tq = [r["question_id"] for r in csv.DictReader(open("/mnt/aicup/mzo/test_q/questions.csv", encoding="utf-8"))]
rowof = {("c", str(z["src"][i]), int(z["row"][i])): int(i) for i in ic}
for qid, g in zip(vq, z["gv"]):
    for k, r in enumerate(g, start=1):
        rowof[("q", qid, k)] = int(iv[int(r)])
for qid, g in zip(tq, z["gt"]):
    for k, r in enumerate(g, start=1):
        rowof[("q", qid, k)] = int(it[int(r)])
EME = np.zeros((n, 1536), np.float32); hasEE = np.zeros(n, bool)
for k_, side in ((0, "own"), (1, "opponent")):
    for nm in ("calibration", "validation", "test"):
        zz = np.load(f"exp/t2/analysis/hslpt_20261107/emb_{nm}_{side}.npz", allow_pickle=True); zE, zn, zk = zz["emb"], zz["n"], zz["keys"]
        for j, d in enumerate(map(json.loads, zk)):
            kk = ("c", d["source"], int(d["row"])) if nm == "calibration" else ("q", d["question_id"], int(d["game"])); i = rowof.get(kk)
            if i is not None and zn[j] > 0:
                EME[i, 768 * k_:768 * (k_ + 1)] = zE[j]; hasEE[i] |= k_ == 0
PCE = np.where(hasEE[:, None], ((EME - mu_) / sd_) @ vt[:64].T, 0.0) / 10
GE = np.concatenate([np.c_[goE, gpE, sdgE, np.log(np.maximum(nposE, 1)) / 6], XFE, HCE, PCE, (~hasEE)[:, None].astype(float)], 1).astype(np.float32); assert GE.shape[1] == D and np.isfinite(GE).all()
print("評估局向量", GE.shape, "HumanSL 表徵覆蓋", round(float(hasEE.mean()), 4), flush=True)
XIE = np.zeros((6800, 20), np.int64); MKE = np.zeros((6800, 20), np.float32); NHE = np.zeros((6800, 4), np.float32)
for i, r in enumerate(QE):
    XIE[i, :len(r)] = r; MKE[i, :len(r)] = 1; NHE[i, [5, 10, 15, 20].index(len(r))] = 1
XIt, MKt, NHt = (torch.from_numpy(a).to(dev) for a in (XIE, MKE, NHE)); assert not any(n_.training for n_, _ in NETS)


def predict(G_):                                                                    # 5 個頭在每局向量 G_ 上的十級機率（5 頭平均）
    global Gt
    Gt = torch.from_numpy(G_.astype(np.float32)).to(dev)
    with torch.no_grad():
        return np.mean([torch.softmax(n_(torch.arange(6800, device=dev)).double(), 1).cpu().numpy() for n_, _ in NETS], 0)


GEA = GE.copy(); GEB = GE.copy(); GEB[:, 0], GEB[:, 1], GEB[:, 2] = _ZH[1]; assert np.allclose(GEB[:, 3:], GE[:, 3:]), "A／B 只應差 MZO 前 3 欄"
pA, pB = predict(GEA), predict(GEB); lpH = np.log((pA + pB) / 2)
np.savez_compressed(OUTH, lp6000=lpH[:6000], lp_test=lpH[6000:], test_qids=np.array(tq), norm=np.array([mu_e, sd_e]))
_tr = np.isfinite(G[:, 0]) & np.isfinite(G[:, 1])
_mom = lambda X_: [round(float(X_[:, j].mean()), 4) for j in range(3)] + [round(float(X_[:, j].std()), 4) for j in range(3)]
print("分布檢查（go、gp、sdg 平均；SD）Train", _mom(G[_tr]), "評估 A", _mom(GEA), "評估 B", _mom(GEB),
      "A／B 相關（go）", round(float(np.corrcoef(GEA[:, 0], GEB[:, 0])[0, 1]), 4), flush=True)
print("完成", OUTH, "測試預測分布", np.bincount(lpH[6000:].argmax(1), minlength=10).tolist(), flush=True)
