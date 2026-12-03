"""R2-11/step-154 前置（資料準備，非判定）：Train 內部交叉擬合的玩家難度標記（H200；只讀 train_tokens.npz＝只含 Train）。
Train 玩家（b3 token 的玩家）依固定種子分 5 折；每折以其餘 4 折訓練 --arm（設定同 oppset_train.py：dev 早停玩家＝訓練側玩家的 10%），
再對留出折的每個（玩家, 執色）池抽 --nq 題（N 依池大小在 {5,10,15,20} 中均勻、局不重複），記錄每題期望等級、argmax、官方分數。
輸出 /mnt/aicup/oppset/oof_<arm>_s<seed>.npz：pool_player、pool_color、pool_level、q_pool、q_n、q_ev（期望等級）、q_pred、q_score。
用法：python exp/t2/analysis/oppset_20261114/train_oof.py --arm POOL --seed 1 [--nq 8]"""
import math, sys, time
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).resolve().parent))
import oppset_lib as L
import torch.nn.functional as TF
NUM, BS, MAXS, EVERY, PAT = [5, 10, 15, 20], 256, 30000, 500, 8
OUT = Path(__import__("os").environ.get("OPPSET_OUT", "/mnt/aicup/oppset")); OUT.mkdir(parents=True, exist_ok=True)   # 11/15：可用 OPPSET_OUT 改到筆電
K = np.where(np.abs(np.arange(10)[:, None] - np.arange(10)[None]) == 0, 1.0, np.where(np.abs(np.arange(10)[:, None] - np.arange(10)[None]) == 1, math.exp(-1), 0.0))


class STWrap(torch.nn.Module):
    """step-200：SoftTriple 多中心分類頭（Qian 等 2019 縮減版）。Head.rho 最後線性層換成 Identity，取 128 維 h；每級 K 個 L2 正規化中心，
    a_kr＝softmax_r(h·c_kr/γ)、s_k＝Σ_r a_kr h·c_kr、logit＝λ(s_k − δ·1[k=y])（margin 只用於訓練），γ 0.1、λ 20、δ 0.01；中心距離正則 0.02（按中心對數正規化，K=1 為 0）。"""
    def __init__(self, base, K):
        super().__init__(); self.base, self.K = base, K; self.C = torch.nn.Parameter(torch.randn(10, K, 128) * 0.1)

    def forward(self, x, m, e, nh, y=None):
        h = TF.normalize(self.base(x, m, e, nh), dim=-1); C = TF.normalize(self.C, dim=-1)
        sim = torch.einsum("bd,krd->bkr", h, C); a = torch.softmax(sim / 0.1, 2); s = (a * sim).sum(2)
        if y is not None:
            s = s - 0.01 * TF.one_hot(y, 10).float()
        return 20.0 * s

    def reg(self):
        if self.K == 1:
            return torch.zeros((), device=self.C.device)
        C = TF.normalize(self.C, dim=-1); g = torch.einsum("krd,ksd->krs", C, C); iu = torch.triu_indices(self.K, self.K, 1)
        return 0.02 * torch.sqrt((2.0 + 1e-6 - 2.0 * g[:, iu[0], iu[1]]).clamp_min(1e-6)).mean()


class PairNet(torch.nn.Module):
    """step-203：小型 POOL（逐局 MLP 寬 64、mean/std 池化＋N one-hot）→ 兩個二元輸出 [logit P(D|D 或 C), logit P(6D|5D 或 6D)]。"""
    def __init__(self, d_in):
        super().__init__(); self.phi = torch.nn.Sequential(torch.nn.Linear(d_in, 64), torch.nn.ReLU(), torch.nn.Dropout(0.2), torch.nn.Linear(64, 64), torch.nn.ReLU())
        self.rho = torch.nn.Sequential(torch.nn.Linear(128 + 4, 64), torch.nn.ReLU(), torch.nn.Dropout(0.2), torch.nn.Linear(64, 2))

    def forward(self, x, m, e, nh):
        return self.rho(torch.cat([L.pool(self.phi(x), m), nh], 1))


def train_pair_expert(batch, trk, dvk, pools, y, d_in, dev, seed):
    """左頭只在真實 D／C 題包、右頭只在 5D／6D 題包算 BCE；每批兩端各半、類內先均勻抽玩家再抽執色池。AdamW 1e-3、wd 0.01、batch 256、最多 3,000 步、每 100 步 dev BCE、patience 5。"""
    lvl = lambda k: int(y[pools[k][0]])
    def by_player(ks, levels):
        d = {}
        for k in ks:
            if lvl(k) in levels:
                d.setdefault((lvl(k), k[0]), []).append(k)
        out = {lv: [v for (l_, _), v in d.items() if l_ == lv] for lv in levels}; return out
    tr = {"L": by_player(trk, (0, 1)), "R": by_player(trk, (8, 9))}; dv = {"L": [k for k in dvk if lvl(k) in (0, 1)], "R": [k for k in dvk if lvl(k) in (8, 9)]}
    rng = np.random.default_rng(7000 + seed); torch.manual_seed(7000 + seed); net = PairNet(d_in).to(dev); opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-2)
    def sample(side, n):
        g = tr[side]; lvs = list(g); out = []
        for _ in range(n):
            pl = g[lvs[rng.integers(len(lvs))]]; ks = pl[rng.integers(len(pl))]; out.append(ks[rng.integers(len(ks))])
        return out
    def loss_of(xb, side, yy):
        z = net(*xb[:4])[:, 0 if side == "L" else 1]; t = (yy == (0 if side == "L" else 9)).float(); return TF.binary_cross_entropy_with_logits(z, t)
    vb = {sd: [batch(None, np.random.default_rng(77 + i), fixed=[dv[sd][j] for j in np.random.default_rng(88 + i).integers(0, len(dv[sd]), 256)]) for i in range(8)] for sd in ("L", "R")}
    best, best_state, bad = float("inf"), None, 0
    for step in range(1, 3001):
        net.train(); loss = 0
        for sd in ("L", "R"):
            xb = batch(None, rng, fixed=sample(sd, 128)); loss = loss + loss_of(xb, sd, xb[4])
        opt.zero_grad(); loss.backward(); opt.step()
        if step % 100 == 0:
            net.eval()
            with torch.no_grad():
                vl = float(np.mean([loss_of(b, sd, b[4]).item() for sd in ("L", "R") for b in vb[sd]]))
            if vl < best - 1e-4:
                best, best_state, bad = vl, {k: v.detach().clone() for k, v in net.state_dict().items()}, 0
            else:
                bad += 1
            if bad >= 5:
                break
    net.load_state_dict(best_state); net.eval(); print(f"  兩端專家 停於 {step}、dev BCE {best:.4f}", flush=True); return net


def main():
    arg = lambda k, d: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d
    arm, seed, nq = arg("--arm", "POOL"), int(arg("--seed", "1")), int(arg("--nq", "8"))
    LR, WD, DROP, LS = float(arg("--lr", "3e-4")), float(arg("--wd", "1e-2")), float(arg("--drop", "0.2")), float(arg("--ls", "0"))     # step-190：調參
    EVERY_, PAT_, TOKF, TAG = int(arg("--every", str(EVERY))), int(arg("--pat", str(PAT))), arg("--tokens", "train_tokens.npz"), arg("--tag", "")
    ISO = arg("--iso", "")                                                   # step-197：隔離 token（折 f 用 X_f，標準化只用訓練側）
    MIX_A = float(arg("--mixup", "0"))                                       # step-198 A：池化後 manifold mixup 的 Beta(α,α)；0＝關閉
    ETA = float(arg("--balance", "0"))                                       # step-198 B：十級→玩家→執色平衡抽樣的混合比例 η
    EMA_START, EMA_B = int(arg("--ema-start", "0")), float(arg("--ema-beta", "0.99"))   # step-198 D：延遲啟動短記憶 EMA；0＝關閉
    RDROP = float(arg("--rdrop", "-1"))                                      # step-200：R-Drop 對稱 KL 係數 α（≥0 啟用雙前向；-1＝關閉）
    STK = int(arg("--softtriple", "0"))                                      # step-200：SoftTriple 每級中心數 K（0＝關閉）
    PX = "--pairexpert" in sys.argv                                          # step-203：兩端條件二元專家（D|C、5D|6D），與 SET 同折同題輸出 q_L、q_R
    if LS > 0 and (MIX_A > 0 or RDROP >= 0 or STK > 0):
        raise SystemExit("--ls 與 --mixup／--rdrop／--softtriple 併用時 LS 不會生效（11/15 第二十一組）：不支援此組合")
    FSTD = "--fold-std" in sys.argv                                         # 11/15 第二十一組：非隔離版也只用各折訓練側標準化（預設關＝重現舊結果）
    QSEED = int(arg("--qseed", "-1"))                                        # step-211：留出題目抽樣種子與訓練種子分離（所有臂與種子共用同一份留出題）；-1＝舊行為
    AUXM = arg("--aux", "")                                                  # step-228：輔助段級尺度頭 true|unif（推論只用 CE 頭）
    ORDM = arg("--ordinal", "")                                              # step-226：序數區間頭 free|prior|het（空＝原分類頭）
    SOFT = arg("--softlab", "")                                              # step-229：固定非等距／等距鄰類軟標籤 true|unif（ε 0.05；dev 仍用硬 CE）
    if SOFT and (LS > 0 or MIX_A > 0 or RDROP >= 0 or STK > 0 or PX or ORDM or AUXM):
        raise SystemExit("--softlab 不與 ls／mixup／rdrop／softtriple／pairexpert／ordinal／aux 併用")
    ZC = [int(c) for part in arg("--zero-cols", "").split(",") if part for c in (range(int(part.split("-")[0]), int(part.split("-")[1]) + 1) if "-" in part else [int(part)])]   # step-274：特徵群消融（標準化後設 0＝常數，含頭尾）
    WIDTH = int(arg("--width", "128"))                                       # step-299：SetNet 寬度（預設 128＝原模型）
    if WIDTH != 128:
        assert WIDTH % L.HEADS == 0; L.W = WIDTH
    BS_, HEADS_ = int(arg("--bs", str(BS))), int(arg("--heads", str(L.HEADS)))   # step-311：訓練批次大小、注意力頭數（預設 256／4＝原模型；設 oppset_lib.HEADS，只影響本程序）
    if HEADS_ != L.HEADS:
        assert L.W % HEADS_ == 0; L.HEADS = HEADS_
    FIXN = int(arg("--fixed-n", "0"))                                       # step-312：N 專家（移植 step-289）——訓練與 dev 題包一律 N＝FIXN、池少於 FIXN 局者不用；留出題不變（0＝關）
    assert FIXN in (0, 5, 10, 15, 20), "--fixed-n 只能是 5／10／15／20"
    NOCOS, NBLK, REF = "--no-cos" in sys.argv, int(arg("--blocks", "2")), "--refine" in sys.argv   # step-274 拿掉對手 cosine 注意力；step-275 層數；step-276 兩次思考（預設皆關、原路徑不變）
    if REF and (NBLK != 2 or NOCOS or "--oe3" in sys.argv or MIX_A > 0 or RDROP >= 0 or STK > 0 or PX or arg("--ordinal", "") or arg("--aux", "") or arg("--softlab", "") or LS > 0):
        raise SystemExit("--refine 只支援預設 SET（不與 blocks／no-cos／oe3／mixup／rdrop／softtriple／pairexpert／ordinal／aux／softlab／ls 併用）")
    WPOOL, COVB, COVSH = "--wpool" in sys.argv, "--cov" in sys.argv, "--cov-shuffle" in sys.argv   # step-278 加權統計池化；step-279 covariance 支路（--cov-shuffle＝洗牌對照）；預設關
    if (WPOOL or COVB) and (REF or NBLK != 2 or NOCOS or (WPOOL and COVB) or "--oe3" in sys.argv or MIX_A > 0 or RDROP >= 0 or STK > 0 or PX or arg("--ordinal", "") or arg("--aux", "")):
        raise SystemExit("--wpool／--cov 只支援預設 SET，兩者也不併用")
    assert not COVSH or COVB, "--cov-shuffle 須搭配 --cov"
    LSOFT, OE3 = "--levels-soft" in sys.argv, "--oe3" in sys.argv               # step-273：奇偶級擴大（① 全資料軟標籤；② 共用主幹三頭）；預設關、原路徑不變
    if (LSOFT or OE3) and (SOFT or LS > 0 or MIX_A > 0 or RDROP >= 0 or STK > 0 or PX or ORDM or AUXM or (LSOFT and OE3)):
        raise SystemExit("--levels-soft／--oe3 不與 softlab／ls／mixup／rdrop／softtriple／pairexpert／ordinal／aux 併用，兩者也不併用")
    if ORDM and (MIX_A > 0 or RDROP >= 0 or STK > 0 or PX):
        raise SystemExit("--ordinal 不與 mixup／rdrop／softtriple／pairexpert 併用")
    BASEN = int(arg("--base-rows", "0"))                                    # step-220：只有前 BASEN 列決定分折、dev 與留出題；之後的列只加進訓練側（0＝舊行為）
    EVTOK = arg("--eval-tokens", "")                                         # step-211：留出折預測改用另一份 token（同列序；以訓練 token 的 mu/sd 標準化）
    HDM_ARG = arg("--hd-mode", "")
    KDL, KDC, KDSH, SDEV = float(arg("--kd-aux", "0")), int(arg("--kd-cut", "-1")), "--kd-shuffle" in sys.argv, "--save-dev-lp" in sys.argv   # step-288：級段輔助頭 λ、t＝1[y≥cut]（-1＝關）、洗牌對照；另存 dev 題 log 機率（預設皆關、原路徑不變）
    if KDC >= 0 and (arm != "SET" or AUXM or ORDM or SOFT or LSOFT or OE3 or REF or WPOOL or COVB or NBLK != 2 or NOCOS or MIX_A > 0 or RDROP >= 0 or STK > 0 or PX or LS > 0 or EMA_START > 0):
        raise SystemExit("--kd-cut 只支援預設 SET")
    if (KDC >= 0) != (KDL > 0) or (KDSH and KDC < 0):
        raise SystemExit("--kd-aux 與 --kd-cut 須同時給；--kd-shuffle 須搭配 --kd-cut")
    dev = torch.device("cuda"); t0 = time.time()
    z = np.load(Path(__file__).resolve().parent / TOKF)
    X, y, player, color, E = z["X"], z["y"].astype(np.int64), z["player"], z["color"], z["E"]
    mu, sd = X.mean(0), X.std(0) + 1e-6; Xs = ((X - mu) / sd).astype(np.float32)
    XG = {"x": torch.from_numpy(Xs).to(dev)}; Eg = torch.from_numpy(E.astype(np.float16)).to(dev)
    Xev = None
    if EVTOK:
        assert not ISO, "--eval-tokens 不與 --iso 併用"
        zev = np.load(Path(__file__).resolve().parent / EVTOK); assert zev["X"].shape == X.shape and (zev["player"] == player).all() and (zev["y"] == z["y"]).all()
        Xev = torch.from_numpy(((zev["X"] - mu) / sd).astype(np.float32)).to(dev)
    hdg = (X[:, 24:28].sum(1) > 0).astype(np.float32)                         # 讓子局旗標（原始 token 的 HD≥1 one-hot）
    hd1 = X[:, 24:26].sum(1) > 0                                              # step-251：HD＝1 的局（第 22～27 欄＝clip(HD,0,2)×2＋執色；24、25＝HD1）
    CT = {"": None, "b": 0, "w": 1}[arg("--color-train", "")]                 # step-333：只用目標執黑（b）或執白（w）的池訓練與早停（留出題不變；預設關）
    H1M = arg("--hd1-mask", "")                                              # step-323：讓一子專用模型 nat|pure|rand（預設關）；step-332：natb／natw＝只留目標執黑／執白的 HD1 局
    H1C = {"natb": X[:, 24] > 0, "natw": X[:, 25] > 0}                        # 第 24 欄＝HD1×執黑、25＝HD1×執白（已以 token color 核對）
    H1RM = {}
    if H1M:
        assert H1M in ("nat", "pure", "rand", "natb", "natw"), "--hd1-mask 只能是 nat|pure|rand|natb|natw"
        assert TOKF == "train_tokens.npz" and not (EVTOK or BASEN or ETA > 0 or MIX_A > 0 or RDROP >= 0 or STK > 0 or PX or LS > 0 or EMA_START > 0 or arg("--offset", "") or arg("--pc-dir", "")
                                                   or arg("--resid", "") or arg("--ordinal", "") or arg("--aux", "") or arg("--softlab", "") or "--levels-soft" in sys.argv or "--oe3" in sys.argv
                                                   or "--refine" in sys.argv or "--wpool" in sys.argv or "--cov" in sys.argv or float(arg("--kd-aux", "0")) > 0 or int(arg("--fixed-n", "0"))
                                                   or "--hd-decor" in sys.argv or arg("--eval2", "") or float(arg("--hd1w-train", "1")) != 1 or float(arg("--hd1w-eval", "1")) != 1 or arg("--open-key", "")), \
            "--hd1-mask 只支援標準 SET 路徑（iso／iso-e／hd-mode／fold-from-iso／width／lr／n20-sub／qseed）"
        print(f"[hd1-mask {H1M}] HD1 局 {int(hd1.sum())}／{len(hd1)}", flush=True)
    HDW_TR, HDW_EV = float(arg("--hd1w-train", "1")), float(arg("--hd1w-eval", "1"))   # step-251：同玩家×執色池內不放回抽 N 局時 HD1 局的權重（1＝舊抽法、亂數消耗不變）
    EV2 = arg("--eval2", "")                                                 # step-251：同一模型另抽一份留出題 "<qseed>:<hd1w>:<檔名後綴>"
    DECOR = "--hd-decor" in sys.argv                                         # step-255 ①：訓練題包抽樣時每級×執色內讓子組成（HD0／HD1／HD≥2）去相關（預設關）
    hcat = np.where(X[:, 26:28].sum(1) > 0, 2, np.where(hd1, 1, 0))
    if DECOR and (TOKF != "train_tokens.npz" or HDW_TR != 1 or PX or HDM_ARG or ETA > 0 or MIX_A > 0):
        raise SystemExit("--hd-decor 只支援原始 token（HD 欄位），且不與 --hd1w-train／pairexpert／hd-mode／balance／mixup 併用")

    def decor_w(rows):
        """訓練側列 rows 上：w(類別｜等級, 執色)＝P(類別｜執色)／P(類別｜等級, 執色)；只用於池內加權不放回抽樣。"""
        w = np.ones(len(X))
        for c in (0, 1):
            rc = rows[color[rows] == c]; tgt = np.bincount(hcat[rc], minlength=3) / len(rc)
            for lv_ in range(10):
                rl = rc[y[rc] == lv_]; sh = np.bincount(hcat[rl], minlength=3) / max(len(rl), 1); sel = (y == lv_) & (color == c)
                for k_ in range(3):
                    if sh[k_] > 0:
                        w[sel & (hcat == k_)] = tgt[k_] / sh[k_]
        return w
    if (HDW_TR != 1 or HDW_EV != 1 or EV2) and (TOKF != "train_tokens.npz" or PX or HDM_ARG or ETA > 0 or MIX_A > 0):
        raise SystemExit("--hd1w-*／--eval2 只支援原始 token（HD 欄位）且不與 pairexpert／hd-mode／balance／mixup 併用")
    iso = np.load(Path(__file__).resolve().parent / ISO) if ISO else None
    RESID, RZC = arg("--resid", ""), [int(v) for v in arg("--resid-zero", "").split(",") if v != ""]   # step-317：凍結 ALL＋新欄 logit 殘差（預設關）
    if RESID:
        assert iso is not None, "--resid 須搭配 --iso"
        rz_ = np.load(Path(__file__).resolve().parent / RESID); d0_ = iso["X0"].shape[1]; RF = rz_["X0"][:, d0_:].astype(np.float64)
        for g_ in range(5):
            assert np.array_equal(rz_[f"X{g_}"][:, :d0_], iso[f"X{g_}"]) and np.array_equal(rz_[f"X{g_}"][:, d0_:], rz_["X0"][:, d0_:]), "殘差檔前段須與 --iso 相同、新欄各折相同"
        print(f"[resid] {RESID}：新欄 {RF.shape[1]}、對照設零 {RZC}", flush=True); del rz_
    ISOE = arg("--iso-e", "")                                               # step-241：各折用各自的對手嵌入 E{f}（折內隔離編碼器）作注意力偏置
    isoe = np.load(Path(__file__).resolve().parent / ISOE) if ISOE else None
    ISOCF = "--iso-cf" in sys.argv                                           # step-244：訓練側折 g≠f 的列改用 X_g／E_g（沒看過該列玩家的編碼器），留出列照舊用 X_f
    if ISOCF:
        assert iso is not None, "--iso-cf 須搭配 --iso"
    pools = {}
    for i, (p, c) in enumerate(zip(player, color)):
        pools.setdefault((int(p), int(c)), []).append(i)
    pools = {k: np.array(v) for k, v in pools.items() if len(v) >= 5}; keys = list(pools)
    if BASEN > 0:                                                            # step-220：基準列的池（與只用基準列的對照完全相同）
        PB = {}
        for i, (p, c) in enumerate(zip(player[:BASEN], color[:BASEN])):
            PB.setdefault((int(p), int(c)), []).append(i)
        PB = {k: np.array(v) for k, v in PB.items() if len(v) >= 5}
    else:
        PB = pools
    KB = list(PB)
    HDM = arg("--hd-mode", ""); CAP = {}                                     # step-230：origc|cs|clean（排除 HD≥2 的機制對照）；空＝舊行為
    if HDM:
        if BASEN > 0 or EVTOK or ETA > 0:
            raise SystemExit("--hd-mode 不與 --base-rows／--eval-tokens／--balance 併用")
        clean = X[:, 26:28].sum(1) == 0                                      # 原始 token 第 22～27 欄＝clip(HD,0,2)×2＋執色 one-hot；26、27＝HD≥2
        PC_ = {}
        for i in np.flatnonzero(clean):
            PC_.setdefault((int(player[i]), int(color[i])), []).append(i)
        PB = {k: np.array(v) for k, v in PC_.items() if len(v) >= 5}; KB = list(PB)   # 三臂共用：分折、dev、留出題只用 HD≤1 局
        if HDM == "cs":
            pools = {k: pools[k] for k in KB}; CAP = {k: len(PB[k]) for k in KB}      # 共同支援：同玩家×執色、N 上限同乾淨池，局仍從原池抽
        elif HDM == "clean":
            pools = dict(PB)
        elif HDM == "drop":                                                  # step-231 成分：只去掉乾淨局 <5 的池，不設 N 上限
            pools = {k: pools[k] for k in KB}
        elif HDM == "cap":                                                   # step-231 成分：保留所有池，只對乾淨支援池設 N 上限
            CAP = {k: len(PB[k]) for k in KB}
        elif HDM != "origc":
            raise SystemExit("--hd-mode 只能是 origc|cs|clean|drop|cap")
        keys = list(pools)
        print(f"[hd-mode {HDM}] 乾淨局 {int(clean.sum())}／{len(clean)}、留出用池 {len(PB)}、訓練池 {len(pools)}", flush=True)
    PCAP, MAXN = int(arg("--pool-cap", "0")), int(arg("--max-n", "0"))      # step-283：訓練池只留 PCAP 局（固定亂數）／訓練題包 N 上限 MAXN；留出與 dev 用完整池；預設關
    if PCAP or MAXN:
        assert BASEN == 0 and (not HDM or (HDM == "origc" and not PCAP)), "--pool-cap／--max-n 不與 --base-rows／--hd-mode 併用（step-298：--max-n 可配 --hd-mode origc）"
        if not HDM:                                                         # step-298：origc 時 PB 已是乾淨池（與 pools 不同物件），不覆寫
            PB = dict(pools); KB = list(PB)                                     # 另一個物件：batch 的『src is pools』只對訓練池成立，留出題與 dev 不受影響
        if PCAP:
            rr_ = np.random.default_rng(20261119); pools = {k: (np.sort(rr_.permutation(v)[:PCAP]) if len(v) > PCAP else v) for k, v in pools.items()}
        if MAXN:
            CAP = {k: min(MAXN, len(v)) for k, v in pools.items()}        # 池不足 MAXN 局時以池大小為上限
        print(f"[pool-cap {PCAP}／max-n {MAXN}] 訓練局 {sum(len(v) for v in pools.values())}、留出用池 {len(PB)}", flush=True)
    OKEY = arg("--open-key", ""); OKZ = np.load(Path(__file__).resolve().parent / OKEY)["train_key"] if OKEY else None   # step-306：題內開局重複率（預設關）
    NSUB, NSR = float(arg("--n20-sub", "0")), {}                             # step-298：訓練題包抽到 N=20 時以機率 NSUB 改抽 15 局（每折獨立亂數）；0＝關
    PFRAC = float(arg("--player-frac", "1"))                                 # step-234：非留出側（訓練、dev、標準化）只用保留玩家；1＝舊行為
    PKEEP = np.random.default_rng(20261116).random(8007) < PFRAC             # 巢狀：比例小的保留集合是比例大的子集
    ONECOL = "--one-color" in sys.argv                                       # step-281：訓練側每位玩家只留一種執色的池（每人局數約減半、池大小與題包 N 分布不變；預設關）
    CKEEP = np.random.default_rng(20261118).integers(0, 2, 8007)
    up = np.array(sorted({p for p, _ in KB})); pf = dict(zip(up, np.random.default_rng(20261115).permutation(len(up)) % 5))
    if "--fold-from-iso" in sys.argv:                                        # step-295：玩家折號強制沿用隔離檔（--hd-mode 等改變 KB 時，原排列會與隔離折不一致而洩漏）；預設關
        assert iso is not None, "--fold-from-iso 須搭配 --iso"
        fmap = {}
        for p_, f_ in zip(player.tolist(), iso["fold"].tolist()):
            assert fmap.setdefault(int(p_), int(f_)) == int(f_), "隔離檔同一玩家出現多個折號"
        pf = {p: fmap[int(p)] for p in up}
        print(f"[fold-from-iso] 玩家 {len(pf)} 人沿用隔離折號；各折人數 {np.bincount(list(pf.values()), minlength=5).tolist()}", flush=True)

    BAL = {}

    def batch(ks, rng, bs=BS_, fixed=None, src=None, hdw=1.0, gw=None, fn=0):
        is_tr = src is None and fixed is None                                 # step-298：只有訓練呼叫（無 src、無 fixed）
        src = pools if src is None else src
        if fixed is not None:
            sel = fixed
        elif ETA > 0 and ks is BAL.get("trk"):
            sel = []
            for _ in range(bs):
                if rng.random() < ETA:
                    lv = rng.integers(10); ps = BAL["players"][lv]; pk = ps[rng.integers(len(ps))]; ck = BAL["pools"][pk]; sel.append(ck[rng.integers(len(ck))])
                else:
                    sel.append(ks[rng.integers(len(ks))])
        else:
            sel = [ks[i] for i in rng.integers(0, len(ks), bs)]
        bs = len(sel)
        idx = np.zeros((bs, 20), np.int64); m = np.zeros((bs, 20), np.float32); nh = np.zeros((bs, 4), np.float32); yy = np.zeros(bs, np.int64); ns = np.zeros(bs, np.int64); hr = np.zeros(bs, np.float32)
        h1 = np.zeros(bs, np.float32)
        k1 = np.zeros(bs, np.int64)                                         # step-323：保留局數
        for b, k in enumerate(sel):
            pl = src[k]; lim = CAP.get(k, len(pl)) if src is pools else len(pl); cand = [q for q in NUM if q <= lim] if not fn else [fn]; n = cand[rng.integers(0, len(cand))]
            if NSUB > 0 and is_tr and n == 20 and NSR["r"].random() < NSUB:   # step-298
                n = 15
            if gw is not None:                                               # step-255 ①：每局權重（去相關）逐次加權不放回
                wv = gw[pl]; g = rng.choice(pl, n, replace=False, p=wv / wv.sum())
            elif hdw == 1.0:
                g = rng.choice(pl, n, replace=False)
            else:                                                            # step-251：逐次加權不放回（HD1 局權重 hdw、其他局 1）
                wv = np.where(hd1[pl], hdw, 1.0); g = rng.choice(pl, n, replace=False, p=wv / wv.sum())
            if H1M:                                                          # step-323：q_h1／hr 仍用原題；集合只留 HD1 局（pure 訓練改抽 HD1 池；rand 留同數隨機局）
                hr[b] = hdg[g].mean(); h1[b] = hd1[g].mean(); yy[b] = y[g[0]]; ns[b] = n
                if H1M == "pure" and is_tr:
                    p1 = pl[hd1[pl]]; g = rng.choice(p1, min(n, len(p1)), replace=False) if len(p1) else p1
                elif H1M == "rand":
                    g = g[np.sort(H1RM["r"].permutation(len(g))[:int(hd1[g].sum())])]
                else:
                    g = g[(H1C[H1M] if H1M in H1C else hd1)[g]]
                k1[b] = len(g)
                if len(g):
                    idx[b, :len(g)] = g; m[b, :len(g)] = 1
                else:
                    m[b, 0] = 1                                                  # 空題：放一個假局避免全遮罩；留出時輸出改成均勻
                continue
            idx[b, :n] = g; m[b, :n] = 1; nh[b, NUM.index(n)] = 1; yy[b] = y[g[0]]; ns[b] = n; hr[b] = hdg[g].mean(); h1[b] = hd1[g].mean()
        if H1M and fixed is None:                                           # step-323：訓練與 dev 丟掉沒有保留局的題
            kp = k1 > 0; sel = [s_ for s_, k_ in zip(sel, kp) if k_]; idx, m, nh, yy, ns, hr, h1, k1 = idx[kp], m[kp], nh[kp], yy[kp], ns[kp], hr[kp], h1[kp], k1[kp]
        BAL["last_k1"] = k1
        it = torch.from_numpy(idx).to(dev)
        BAL["last"] = (sel, hr); BAL["last_h1"] = h1
        BAL["last_idx"] = idx                                              # step-259：--dump-q 用（不影響亂數與輸出）
        xx = XG["x"][it]
        if OKZ is not None:                                                 # step-306：r_i＝同題其他局開局鍵相同（兩者皆有效）的比例；padding／無效／n≤1 為 0
            RR = np.zeros((len(idx), 20), np.float32)
            for b_ in range(len(idx)):
                n_ = int(m[b_].sum())
                if n_ > 1:
                    k_ = OKZ[idx[b_, :n_]]; v_ = k_ >= 0; eq_ = (k_[:, None] == k_[None, :]) & v_[:, None] & v_[None, :]; RR[b_, :n_] = (eq_.sum(1) - v_) / (n_ - 1)
            xx = torch.cat([xx, torch.from_numpy(RR).to(dev)[..., None]], -1)
        return xx, torch.from_numpy(m).to(dev), Eg[it], torch.from_numpy(nh).to(dev), torch.from_numpy(yy).to(dev), ns

    q_pool, q_n, q_ev, q_pred, q_score = [], [], [], [], []; q_lp, q_fold = [], []                # step-181：--save-lp 另存每題 log 機率與 Train 折
    q_px = []; q_h1 = []
    DEVLP, DEVY, DEVN, DEVF = [], [], [], []                                  # step-288：--save-dev-lp
    LEVS = {int(v) for v in arg("--levels", "").split(",") if v != ""}         # step-271：奇偶級模型（預設空＝全部等級）
    if LSOFT:                                                                 # step-273 ①：全部題包都訓練；非 LEVS 等級的標籤平分給 LEVS 內相鄰等級（兩端只有一個鄰居則全給它）
        assert LEVS, "--levels-soft 須搭配 --levels"
        TLS = np.zeros((10, 10), np.float32)
        for c_ in range(10):
            nb_ = [c_] if c_ in LEVS else [d_ for d_ in (c_ - 1, c_ + 1) if d_ in LEVS]
            TLS[c_, nb_] = 1.0 / len(nb_)
        TLS = torch.from_numpy(TLS).to(dev)
    OFFF, OFFW = arg("--offset", ""), [float(v) for v in arg("--offset-w", "0.4,0.06").split(",")]   # step-300：互補訓練偏移（預設關）
    if OFFF:
        assert not (MIX_A > 0 or RDROP >= 0 or STK > 0 or SOFT or LSOFT or OE3 or REF or ORDM or AUXM or LS > 0 or EMA_START > 0), "--offset 只支援標準 CE"
        OFZ = np.load(Path(__file__).resolve().parent / OFFF); OFS = {}
    PCD, PCW, PCL = arg("--pc-dir", ""), [float(v) for v in arg("--pc-w", "0,0,0,0").split(",")], float(arg("--pc-lam", "0.5"))   # step-321：部分互補訓練（預設關）
    if PCD:
        assert not OFFF and not RESID and not (MIX_A > 0 or RDROP >= 0 or STK > 0 or SOFT or LSOFT or OE3 or REF or ORDM or AUXM or LS > 0 or EMA_START > 0 or KDC >= 0), "--pc-dir 只支援標準 CE"
        sys.path.insert(0, str((Path(__file__).resolve().parent / PCD).resolve())); import pclib
        print(f"[pc] 偏移權重 A,D1r,S,pca＝{PCW}；λ＝{PCL}", flush=True)
    DUMPQ = "--dump-q" in sys.argv; QG = []                                    # step-259：另存主留出題每題的局索引（預設關，輸出不變）
    A0 = {"pool": q_pool, "n": q_n, "ev": q_ev, "pred": q_pred, "score": q_score, "lp": q_lp, "fold": q_fold, "h1": q_h1}
    A2 = {k_: [] for k_ in A0}
    if EV2:
        E2_QS, E2_W, E2_SFX = int(EV2.split(":")[0]), float(EV2.split(":")[1]), EV2.split(":")[2]
        assert E2_SFX and QSEED >= 0, "--eval2 須有檔名後綴，且主留出題須用 --qseed"
    for f in range(5):
        trk_all = [k for k in keys if pf.get(k[0], -1) != f]; tep = [k for k in KB if pf[k[0]] == f]
        H1RM["r"] = np.random.default_rng(2026112011 + 1000 * seed + f)        # step-323 rand：dev 題遮罩亂數（dev 題在訓練亂數之前建立）
        upf = np.array(sorted({p for p, _ in KB if pf[p] != f})); devp = set(np.random.default_rng(20261114 + f).choice(upf, len(upf) // 10, replace=False).tolist())
        if PFRAC < 1:
            trk_all = [k for k in trk_all if PKEEP[k[0]]]; devp = {p for p in devp if PKEEP[p]}
        if ONECOL:
            trk_all = [k for k in trk_all if k[1] == CKEEP[k[0]]]
        trk = [k for k in trk_all if k[0] not in devp]; dvk = [k for k in KB if pf[k[0]] != f and k[0] in devp]
        if ONECOL:
            dvk = [k for k in dvk if k[1] == CKEEP[k[0]]]
            if f == 0:
                print(f"[one-color] 折 0：訓練池 {len(trk)}、dev 池 {len(dvk)}、訓練局 {sum(len(pools[k]) for k in trk)}", flush=True)
        if LEVS and not LSOFT:                                                # step-271：只用指定等級的池訓練／早停（留出題不變；預設關）
            trk = [k for k in trk if int(y[pools[k][0]]) in LEVS]; dvk = [k for k in dvk if int(y[PB[k][0]]) in LEVS]
        if FIXN:                                                               # step-312：只用至少 FIXN 局的池
            trk = [k for k in trk if CAP.get(k, len(pools[k])) >= FIXN]; dvk = [k for k in dvk if len(PB[k]) >= FIXN]
            if f == 0:
                print(f"[fixed-n {FIXN}] 折 0：訓練池 {len(trk)}、dev 池 {len(dvk)}", flush=True)
        if CT is not None:
            trk = [k for k in trk if int(k[1]) == CT]; dvk = [k for k in dvk if int(k[1]) == CT]
            if f == 0:
                print(f"[color-train {CT}] 折 0：訓練池 {len(trk)}、dev 池 {len(dvk)}", flush=True)
        GW = decor_w(np.concatenate([pools[k] for k in trk])) if DECOR else None
        if DECOR and f == 0:
            print("[hd-decor] 折 0 權重範圍", round(float(GW.min()), 3), round(float(GW.max()), 3), flush=True)
        if PFRAC < 1 and f == 0:
            print(f"[player-frac {PFRAC}] 折 0：訓練玩家 {len({k[0] for k in trk})}、dev 玩家 {len({k[0] for k in dvk})}", flush=True)
        if FSTD and iso is None:
            rows = np.concatenate([pools[k] for k in trk_all]); muf, sdf = X[rows].mean(0), X[rows].std(0) + 1e-6
            XG["x"] = torch.from_numpy(((X - muf) / sdf).astype(np.float32)).to(dev)
            if Xev is not None:
                Xev = torch.from_numpy(((zev["X"] - muf) / sdf).astype(np.float32)).to(dev)
        if iso is not None:                                                    # 折 f：X_f，標準化只用訓練側（含 dev，皆為非留出玩家）
            Xf = iso[f"X{f}"]
            if ISOCF:
                Xf = Xf.copy(); rf_ = iso["fold"]
                for g_ in range(5):
                    if g_ != f:
                        Xf[rf_ == g_] = iso[f"X{g_}"][rf_ == g_]
            rows = np.concatenate([pools[k] for k in trk_all]); muf, sdf = Xf[rows].mean(0), Xf[rows].std(0) + 1e-6
            XG["x"] = torch.from_numpy(((Xf - muf) / sdf).astype(np.float32)).to(dev)
        if isoe is not None:
            Ef_ = isoe[f"E{f}"]
            if ISOCF:
                Ef_ = Ef_.copy(); rf_ = iso["fold"]
                for g_ in range(5):
                    if g_ != f:
                        Ef_[rf_ == g_] = isoe[f"E{g_}"][rf_ == g_]
            Eg = torch.from_numpy(Ef_.astype(np.float16)).to(dev)
        if ZC:                                                                 # step-274：每折標準化之後才設 0（訓練、dev、留出題同一份張量）
            XG["x"][:, ZC] = 0
            if f == 0:
                print(f"[zero-cols] {len(ZC)} 欄：{ZC}", flush=True)
        BAL["trk"] = trk; BAL["players"] = {lv: [] for lv in range(10)}; BAL["pools"] = {}
        for k in trk:
            BAL["pools"].setdefault(k[0], []).append(k)
        for pk, ck in BAL["pools"].items():
            BAL["players"][int(y[pools[ck[0]][0]])].append(pk)
        if OFFF:                                                               # step-300：外層折 f 的巢狀偏移；dev 批次逐批算偏移
            OFS["A"] = torch.from_numpy(OFZ[f"A_f{f}"].astype(np.float32)).to(dev); OFS["D"] = torch.from_numpy(OFZ[f"D_f{f}"].astype(np.float32)).to(dev)
            def off_of(idx, mm):
                it_ = torch.from_numpy(idx).to(dev); w_ = mm[..., None]; c_ = mm.sum(1, keepdim=True).clamp(min=1)
                la = torch.log_softmax((OFS["A"][it_] * w_).sum(1) / c_, 1); ld = torch.log_softmax((OFS["D"][it_] * w_).sum(1) / c_, 1)
                return OFFW[0] * la + OFFW[1] * ld
            vb, VOFF = [], []
            for i in range(30):
                vb.append(batch(dvk, np.random.default_rng(7 + i), 512, src=PB, fn=FIXN)); VOFF.append(off_of(BAL["last_idx"], vb[-1][1]))
        elif PCD:                                                              # step-321：外層折 f 的巢狀偏移（A、D1r、S、pca128）；dev 批次逐批算偏移
            off_of = pclib.PCOff(Path(__file__).resolve().parent / PCD, f, dev, PCW); vb, VOFF = [], []
            for i in range(30):
                vb.append(batch(dvk, np.random.default_rng(7 + i), 512, src=PB, fn=FIXN)); VOFF.append(off_of(BAL["last_idx"], vb[-1][1]))
        else:
            vb, VIDX = [], []                                                  # step-317：另記 dev 題局索引（各批亂數獨立，輸出不變）
            for i in range(30):
                vb.append(batch(dvk, np.random.default_rng(7 + i), 512, src=PB, fn=FIXN)); VIDX.append(BAL["last_idx"].copy())
        if KDSH:                                                               # step-288 R4：折內訓練側玩家依執色池數（1／2）分層置換 1[y≥cut]；保留正例數、同玩家黑白共用
            rs_ = np.random.default_rng(2026111847 + f); TSH = np.zeros(int(player.max()) + 1, np.float32)
            for st_ in (1, 2):
                ps_ = np.array(sorted(p_ for p_, ck in BAL["pools"].items() if len(ck) == st_), np.int64)
                if len(ps_):
                    TSH[ps_] = (y[[pools[BAL["pools"][p_][0]][0] for p_ in ps_]] >= KDC).astype(np.float32)[rs_.permutation(len(ps_))]
            TSHG = torch.from_numpy(TSH).to(dev)
            if f == 0:
                tt_ = np.array([int(y[pools[ck[0]][0]] >= KDC) for ck in BAL["pools"].values()]); print(f"[kd-shuffle] 折 0：訓練玩家 {len(tt_)}、正例 {int(tt_.sum())}＝洗牌後 {int(TSH[list(BAL['pools'])].sum())}、標籤不變比例 {float((TSH[list(BAL['pools'])] == tt_).mean()):.3f}", flush=True)
        torch.manual_seed(seed + 100 * f); rng = np.random.default_rng(1000 + seed + 100 * f)
        H1RM["r"] = np.random.default_rng(2026112023 + 1000 * seed + f)        # step-323 rand：訓練用遮罩亂數（不消耗主亂數）
        _din = (iso["X0"].shape[1] if iso is not None else X.shape[1]) + (1 if OKZ is not None else 0)   # step-306：+1 欄
        if REF:                                                                # step-276
            model = L.RefineNet(True, _din)
        elif WPOOL:                                                            # step-278
            model = L.WPoolSetNet(True, _din)
        elif COVB:                                                             # step-279
            model = L.CovSetNet(True, _din, shuffle=COVSH)
        elif KDC >= 0:                                                         # step-288
            model = L.make_kd(arm, _din)
        else:
            model = (L.make_oe3(arm, _din) if OE3 else (L.make_ord(arm, ORDM, _din) if ORDM else (L.make_aux(arm, AUXM, _din) if AUXM else L.make("SETNC" if (NOCOS and arm == "SET") else arm, _din))))   # step-209：iso token 可多出欄位（GAP 51 維）；step-273 OE3；step-274 no-cos
        if NBLK != 2:                                                          # step-275：改層數（新 Block 依原 cos 設定）
            assert arm == "SET" and not (OE3 or ORDM or AUXM), "--blocks 只支援一般 SET"
            model.blocks = torch.nn.ModuleList([L.Block(not NOCOS) for _ in range(NBLK)])
        model = model.to(dev)
        if STK > 0:
            model.head.rho[-1] = torch.nn.Identity(); model = STWrap(model, STK).to(dev)
            opt = torch.optim.AdamW([{"params": [q for n_, q in model.named_parameters() if not n_.startswith("C")], "lr": LR}, {"params": [model.C], "lr": 1e-3}], weight_decay=WD)
        else:
            opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
        lossf = torch.nn.CrossEntropyLoss(); losst = torch.nn.CrossEntropyLoss(label_smoothing=LS)
        TT = L.soft_targets(SOFT).to(dev) if SOFT else None
        for mod in model.modules():
            if isinstance(mod, torch.nn.Dropout):
                mod.p = DROP
        best, best_state, bad = float("inf"), None, 0; ema = None
        NSR["r"] = np.random.default_rng(2026111980 + 1000 * seed + f)        # step-298：--n20-sub 專用（不消耗主亂數）
        for step in range(1, MAXS + 1):
            model.train(); x, m, e, nh, yy, ns = batch(trk, rng, bs=(2 * BS_ if H1M else BS_), hdw=HDW_TR, gw=GW, fn=FIXN)   # step-323：抽兩倍再丟空題
            if MIX_A > 0 and step > 200:
                sel, hr = BAL["last"]; hb = np.digitize(hr, [1e-9, 0.5 + 1e-9]); yv = yy.cpu().numpy(); n = len(sel); pair = np.full(n, -1)
                for i in rng.permutation(n)[: n // 4]:
                    cand = [j for j in range(n) if sel[j][0] != sel[i][0] and ns[j] == ns[i] and sel[j][1] == sel[i][1] and hb[j] == hb[i] and abs(int(yv[j]) - int(yv[i])) <= 1]
                    if cand:
                        pair[i] = cand[rng.integers(len(cand))]
                en = TF.normalize(e.float(), dim=-1); cos = en @ en.transpose(1, 2); h = model.inp(x)
                for blk in model.blocks:
                    h = blk(h, m, cos)
                zp = L.pool(model.norm(h), m); tgt = TF.one_hot(yy, 10).float(); mi = np.flatnonzero(pair >= 0)
                if len(mi):
                    lam = torch.from_numpy(rng.beta(MIX_A, MIX_A, len(mi)).astype(np.float32)).to(dev)[:, None]; pj = torch.from_numpy(pair[mi]).to(dev); mt = torch.from_numpy(mi).to(dev)
                    zp = zp.clone(); zp[mt] = lam * zp[mt] + (1 - lam) * zp[pj]; tgt = tgt.clone(); tgt[mt] = lam * tgt[mt] + (1 - lam) * tgt[pj]
                logit = model.head.rho(torch.cat([zp, nh], 1)); loss = -(tgt * torch.log_softmax(logit, 1)).sum(1).mean()
            elif RDROP >= 0:
                z1, z2 = model(x, m, e, nh), model(x, m, e, nh); l1, l2 = torch.log_softmax(z1, 1), torch.log_softmax(z2, 1)
                kl = ((l1.exp() * (l1 - l2)).sum(1) + (l2.exp() * (l2 - l1)).sum(1)).mean()
                loss = 0.5 * (TF.nll_loss(l1, yy) + TF.nll_loss(l2, yy)) + RDROP / 2 * kl
            elif STK > 0:
                loss = TF.cross_entropy(model(x, m, e, nh, y=yy), yy) + model.reg()
            elif SOFT:
                loss = -(TT[yy] * torch.log_softmax(model(x, m, e, nh), 1)).sum(1).mean()
            elif LSOFT:
                loss = -(TLS[yy] * torch.log_softmax(model(x, m, e, nh), 1)).sum(1).mean()
            elif OE3:
                loss = model.loss3(x, m, e, nh, yy)
            elif REF:
                loss = model.loss2(x, m, e, nh, yy)
            elif OFFF:                                                         # step-300
                loss = losst(model(x, m, e, nh) + off_of(BAL["last_idx"], m), yy)
            elif PCD:                                                          # step-321：(1−λ)·CE(X)＋λ·CE(X＋偏移)
                z_ = model(x, m, e, nh); loss = (1 - PCL) * losst(z_, yy) + PCL * losst(z_ + off_of(BAL["last_idx"], m), yy)
            else:
                loss = losst(model(x, m, e, nh), yy)
                if ORDM:
                    loss = loss + model.head.reg()
                if AUXM:
                    loss = loss + 0.5 * model.head.aux_nll(yy)
                if KDC >= 0:                                                   # step-288：t＝1[y≥cut]；R4 用洗牌後的玩家標籤
                    tk = TSHG[torch.as_tensor([k_[0] for k_ in BAL["last"][0]], device=dev)] if KDSH else (yy >= KDC).float()
                    loss = loss + KDL * TF.binary_cross_entropy_with_logits(model.head.logit(), tk)
            opt.zero_grad(); loss.backward(); opt.step()
            if EMA_START > 0 and step >= EMA_START:
                with torch.no_grad():
                    if ema is None:
                        ema = {k_: v_.detach().clone() for k_, v_ in model.state_dict().items()}
                    else:
                        for k_, v_ in model.state_dict().items():
                            ema[k_].mul_(EMA_B).add_(v_.detach(), alpha=1 - EMA_B) if v_.dtype.is_floating_point else ema[k_].copy_(v_)
            if step % EVERY_ == 0:
                live = None
                if ema is not None:
                    live = {k_: v_.detach().clone() for k_, v_ in model.state_dict().items()}; model.load_state_dict(ema)
                model.eval()
                with torch.no_grad():
                    if LSOFT:                                                 # step-273：早停看與訓練相同的目標
                        vl = float(np.mean([(-(TLS[b[4]] * torch.log_softmax(model(*b[:4]), 1)).sum(1).mean()).item() for b in vb]))
                    elif OE3:
                        vl = float(np.mean([model.loss3(*b[:4], b[4]).item() for b in vb]))
                    elif OFFF:                                                 # step-300：早停看與訓練相同的目標（含偏移）
                        vl = float(np.mean([lossf(model(*b[:4]) + vo, b[4]).item() for b, vo in zip(vb, VOFF)]))
                    elif PCD:                                                  # step-321：早停看與訓練相同的目標
                        vl = float(np.mean([((1 - PCL) * lossf(z_, b[4]) + PCL * lossf(z_ + vo, b[4])).item() for b, vo in zip(vb, VOFF) for z_ in (model(*b[:4]),)]))
                    else:
                        vl = float(np.mean([lossf(model(*b[:4]), b[4]).item() for b in vb]))
                if vl < best - 1e-4:
                    best, best_state, bad = vl, {k: v.detach().clone() for k, v in model.state_dict().items()}, 0
                else:
                    bad += 1
                if live is not None:
                    model.load_state_dict(live)
                if bad >= PAT_:
                    break
        model.load_state_dict(best_state); model.eval(); qr = np.random.default_rng(5000 + seed + f if QSEED < 0 else QSEED + f)
        if RESID:                                                              # step-317：凍結最佳 ALL，只在內部 dev 題擬合 B（零初始化、類別等權 CE＋0.1‖B‖²、LBFGS）
            assert not OFFF, "--resid 不與 --offset 併用"
            rows_ = np.concatenate([pools[k] for k in trk_all]); mr_, sr_ = RF[rows_].mean(0), RF[rows_].std(0) + 1e-6
            RFs = np.clip((RF - mr_) / sr_, -5, 5); RFs[:, RZC] = 0; RFT = torch.from_numpy(RFs.astype(np.float32)).to(dev)

            def phi(idx_, mm):
                F_ = RFT[torch.from_numpy(idx_).to(dev)]; w_ = mm[..., None]; c_ = mm.sum(1, keepdim=True).clamp(min=1)
                mu_ = (F_ * w_).sum(1) / c_; sd_ = torch.sqrt((((F_ - mu_[:, None]) ** 2) * w_).sum(1) / c_ + 1e-8); return torch.cat([mu_, sd_], 1)
            with torch.no_grad():
                ZD = torch.cat([model(*b[:4]) for b in vb]); PD = torch.cat([phi(ix_, b[1]) for ix_, b in zip(VIDX, vb)]); YD = torch.cat([b[4] for b in vb])
            cw_ = torch.bincount(YD, minlength=10).float(); cw_ = cw_.sum() / (10 * cw_.clamp(min=1))
            BR = torch.zeros(10, PD.shape[1], device=dev, requires_grad=True)
            optr = torch.optim.LBFGS([BR], lr=1, max_iter=500, tolerance_grad=1e-9, tolerance_change=1e-12, line_search_fn="strong_wolfe")

            def clo():
                optr.zero_grad(); l_ = TF.cross_entropy(ZD + PD @ BR.T, YD, weight=cw_) + 0.1 * (BR ** 2).sum(); l_.backward(); return l_
            optr.step(clo); BR = BR.detach()
            with torch.no_grad():
                ce0, ce1 = float(TF.cross_entropy(ZD, YD, weight=cw_)), float(TF.cross_entropy(ZD + PD @ BR.T, YD, weight=cw_))
            print(f"[resid 折 {f}] dev 題 {len(YD)}、類別等權 CE {ce0:.4f}→{ce1:.4f}、‖B‖ {float(BR.norm()):.4f}", flush=True)
        if SDEV:                                                               # step-288：最佳 checkpoint 在固定 dev 題（30×512）上的 log 機率（不消耗訓練／留出亂數）
            with torch.no_grad():
                for b in vb:
                    DEVLP.append(torch.log_softmax(model(*b[:4]), 1).cpu().numpy().astype(np.float32)); DEVY.append(b[4].cpu().numpy()); DEVN.append(np.asarray(b[5])); DEVF.extend([f] * len(b[5]))
        if PX:
            pxm = train_pair_expert(batch, trk, dvk, pools, y, _din, dev, seed + 100 * f)   # step-313：輸入維度同 SET（iso 92 欄時原寫法失敗）
        x_train = XG["x"]
        if Xev is not None:
            XG["x"] = Xev

        def heldout(qr, hdw, A, px):
            for j in range(0, len(tep), 256):
                chunk = tep[j:j + 256]
                for _ in range(nq):
                    x, m, e, nh, yy, ns = batch(None, qr, fixed=chunk, src=PB, hdw=hdw)
                    with torch.no_grad():
                        z_ = model(x, m, e, nh)
                        if RESID:                                              # step-317：另存凍結 ALL 本身的 log 機率
                            A.setdefault("lpb", []).append(torch.log_softmax(z_, 1).cpu().numpy().astype(np.float32)); z_ = z_ + phi(BAL["last_idx"], m) @ BR.T
                        lpt = torch.log_softmax(z_, 1).cpu().numpy().astype(np.float64)
                        if H1M:                                                # step-323：沒有保留局的題＝均勻分布
                            lpt[BAL["last_k1"] == 0] = np.log(0.1); A.setdefault("k1", []).extend(BAL["last_k1"].tolist())
                        p = np.exp(lpt)
                    pr = np.argmax(p @ K, 1); yv = yy.cpu().numpy()
                    A["pool"].extend(chunk); A["n"].extend(ns.tolist()); A["ev"].extend((p @ np.arange(10)).tolist()); A["pred"].extend(pr.tolist())
                    A["score"].extend(np.where(pr == yv, 1.0, np.where(np.abs(pr - yv) == 1, math.exp(-1), 0.0)).tolist())
                    A["lp"].append(lpt.astype(np.float32)); A["fold"].extend([f] * len(chunk)); A["h1"].extend(BAL["last_h1"].tolist())
                    if DUMPQ and A is A0:
                        QG.append(BAL["last_idx"].copy())
                    if px:
                        with torch.no_grad():
                            q_px.append(torch.sigmoid(pxm(x, m, e, nh)).cpu().numpy().astype(np.float32))
        H1RM["r"] = np.random.default_rng(2026112047 + 1000 * seed + f)        # step-323 rand：留出題遮罩亂數
        heldout(qr, HDW_EV, A0, PX)
        if EV2:
            heldout(np.random.default_rng(E2_QS + f), E2_W, A2, False)
        XG["x"] = x_train
        print(f"[{arm} s{seed} 折 {f}] 停於 {step}、dev {best:.4f}、留出池 {len(tep)}、{round(time.time() - t0)} 秒", flush=True)
    kix = {k: i for i, k in enumerate(KB)}
    LPS = '_lp' if '--save-lp' in sys.argv else ''
    if EV2:                                                                  # 先寫第二份：主檔存在＝整個 run 完成（gate 的 try_claim 只看主檔）
        np.savez_compressed(OUT / f"oof_{arm}{TAG}{E2_SFX}_s{seed}{LPS}.npz", q_lp=np.concatenate(A2["lp"]), q_fold=np.array(A2["fold"]), q_px=np.zeros((0, 2)), pool_player=np.array([k[0] for k in KB]), pool_color=np.array([k[1] for k in KB]),
                            pool_level=np.array([int(y[PB[k][0]]) for k in KB]), q_pool=np.array([kix[k] for k in A2["pool"]]), q_n=np.array(A2["n"]), q_ev=np.array(A2["ev"]),
                            q_pred=np.array(A2["pred"]), q_score=np.array(A2["score"]), q_h1=np.array(A2["h1"], np.float32), hd1w_eval=E2_W, qseed=E2_QS, hd1w_train=HDW_TR)
    if DUMPQ:
        np.savez_compressed(OUT / f"qgames_{arm}{TAG}_s{seed}.npz", q_games=np.concatenate(QG), q_pool=np.array([kix[k] for k in q_pool]), q_fold=np.array(q_fold), q_n=np.array(q_n), qseed=QSEED)
    XD = dict(dev_lp=np.concatenate(DEVLP), dev_y=np.concatenate(DEVY), dev_n=np.concatenate(DEVN), dev_fold=np.array(DEVF)) if SDEV else {}
    if RESID:
        XD["q_lp_base"] = np.concatenate(A0["lpb"])
    np.savez_compressed(OUT / f"oof_{arm}{TAG}_s{seed}{LPS}.npz", q_lp=np.concatenate(q_lp) if q_lp else np.zeros((0, 10)), q_fold=np.array(q_fold), q_px=np.concatenate(q_px) if q_px else np.zeros((0, 2)), pool_player=np.array([k[0] for k in KB]), pool_color=np.array([k[1] for k in KB]),
                        pool_level=np.array([int(y[PB[k][0]]) for k in KB]), q_pool=np.array([kix[k] for k in q_pool]), q_n=np.array(q_n), q_ev=np.array(q_ev),
                        q_pred=np.array(q_pred), q_score=np.array(q_score), q_h1=np.array(q_h1, np.float32), hd1w_eval=HDW_EV, qseed=QSEED, hd1w_train=HDW_TR, **XD, **({"q_k1": np.array(A0["k1"]), "hd1_mask": H1M} if H1M else {}))
    print("完成", round(time.time() - t0), "秒", flush=True)


if __name__ == "__main__":
    main()
