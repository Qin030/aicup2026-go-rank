"""R2-11/step-146 OPPSET 共用模型：POOL（逐局 MLP＋mean/std）、SET（Set Transformer＋對手 cosine 注意力偏置）、SETNC（SET 無 cosine 偏置）。
輸入：x (B,L,50) 標準化 token、m (B,L) 遮罩、e (B,L,256) 對手 E 嵌入（L2 正規化後只用於 cosine）、nh (B,4) N one-hot。輸出十級 logits。"""
import torch
import torch.nn as nn
import torch.nn.functional as TF

D_IN, W, HEADS = 50, 128, 4


def pool(h, m):
    cnt = m.sum(1, keepdim=True).clamp(min=1); mean = (h * m[..., None]).sum(1) / cnt
    var = (((h - mean[:, None]) ** 2) * m[..., None]).sum(1) / cnt
    return torch.cat([mean, var.clamp_min(1e-8).sqrt()], 1)


class Head(nn.Module):
    def __init__(self):
        super().__init__(); self.rho = nn.Sequential(nn.Linear(2 * W + 4, W), nn.ReLU(), nn.Dropout(0.2), nn.Linear(W, 10))

    def forward(self, h, m, nh):
        return self.rho(torch.cat([pool(h, m), nh], 1))


class PoolNet(nn.Module):
    def __init__(self, d_in=D_IN):
        super().__init__(); self.phi = nn.Sequential(nn.Linear(d_in, W), nn.ReLU(), nn.Dropout(0.2), nn.Linear(W, W), nn.ReLU()); self.head = Head()

    def forward(self, x, m, e, nh):
        return self.head(self.phi(x), m, nh)


class Block(nn.Module):
    def __init__(self, use_cos):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(W), nn.LayerNorm(W); self.qkv = nn.Linear(W, 3 * W); self.o = nn.Linear(W, W)
        self.ff = nn.Sequential(nn.Linear(W, 2 * W), nn.ReLU(), nn.Dropout(0.2), nn.Linear(2 * W, W)); self.drop = nn.Dropout(0.2)
        self.use_cos = use_cos; self.gamma = nn.Parameter(torch.zeros(HEADS)) if use_cos else None

    def forward(self, h, m, cos):
        B, L, _ = h.shape; q, k, v = self.qkv(self.n1(h)).view(B, L, 3, HEADS, W // HEADS).permute(2, 0, 3, 1, 4)
        att = (q @ k.transpose(-1, -2)) / (W // HEADS) ** 0.5                                     # (B,H,L,L)
        if self.use_cos:
            att = att + self.gamma[None, :, None, None] * cos[:, None]
        att = att.masked_fill(m[:, None, None, :] < 0.5, -1e9).softmax(-1)
        h = h + self.drop(self.o((att @ v).transpose(1, 2).reshape(B, L, W)))
        return h + self.drop(self.ff(self.n2(h)))


class SetNet(nn.Module):
    def __init__(self, use_cos=True, d_in=D_IN):
        super().__init__(); self.inp = nn.Linear(d_in, W); self.blocks = nn.ModuleList([Block(use_cos), Block(use_cos)]); self.norm = nn.LayerNorm(W); self.head = Head()

    def forward(self, x, m, e, nh):
        en = TF.normalize(e.float(), dim=-1); cos = en @ en.transpose(1, 2)
        h = self.inp(x)
        for b in self.blocks:
            h = b(h, m, cos)
        return self.head(self.norm(h), m, nh)


def make(arm, d_in=D_IN):
    return {"POOL": lambda: PoolNet(d_in), "SET": lambda: SetNet(True, d_in), "SETNC": lambda: SetNet(False, d_in)}[arm]()


class OE3Net(SetNet):
    """R2-11/step-273：共用主幹三頭——十級頭（全部題包）＋奇數位置頭（D、B、1D、3D、5D 題包）＋偶數位置頭（C、A、2D、4D、6D 題包）。
    forward 回傳交錯 logits：索引 0,2,4,6,8 取奇數位置頭、1,3,5,7,9 取偶數位置頭（只供 p̃ 在同奇偶內重分配；跨奇偶的相對大小無意義）。訓練用 loss3。"""
    O, E = [0, 2, 4, 6, 8], [1, 3, 5, 7, 9]

    def __init__(self, use_cos=True, d_in=D_IN):
        super().__init__(use_cos, d_in); self.ho, self.he = Head(), Head()

    def trunk(self, x, m, e):
        en = TF.normalize(e.float(), dim=-1); cos = en @ en.transpose(1, 2)
        h = self.inp(x)
        for b in self.blocks:
            h = b(h, m, cos)
        return self.norm(h)

    def forward(self, x, m, e, nh):
        h = self.trunk(x, m, e); zo, ze = self.ho(h, m, nh), self.he(h, m, nh); out = ze.clone(); out[:, self.O] = zo[:, self.O]
        return out

    def loss3(self, x, m, e, nh, y):
        h = self.trunk(x, m, e); loss = TF.cross_entropy(self.head(h, m, nh), y); yo = (y % 2) == 0; ye = ~yo
        if yo.any():
            loss = loss + TF.cross_entropy(self.ho(h, m, nh)[yo][:, self.O], y[yo] // 2)
        if ye.any():
            loss = loss + TF.cross_entropy(self.he(h, m, nh)[ye][:, self.E], y[ye] // 2)
        return loss


class RefineNet(SetNet):
    """R2-11/step-276：第一輪十級機率經 fb＝Linear(10,W)（初始化 0）加回每局輸入表徵
    再過同一組 blocks、norm、head（共用權重）得第二輪；訓練 loss＝CE(第一輪)＋CE(第二輪)，推論與 dev 早停用第二輪。"""

    def __init__(self, use_cos=True, d_in=D_IN):
        super().__init__(use_cos, d_in); self.fb = nn.Linear(10, W); nn.init.zeros_(self.fb.weight); nn.init.zeros_(self.fb.bias)

    def _pass(self, h, m, cos, nh):
        for b in self.blocks:
            h = b(h, m, cos)
        return self.head(self.norm(h), m, nh)

    def both(self, x, m, e, nh):
        en = TF.normalize(e.float(), dim=-1); cos = en @ en.transpose(1, 2); h0 = self.inp(x)
        z1 = self._pass(h0, m, cos, nh); z2 = self._pass(h0 + self.fb(torch.softmax(z1, 1))[:, None, :], m, cos, nh)
        return z1, z2

    def forward(self, x, m, e, nh):
        return self.both(x, m, e, nh)[1]

    def loss2(self, x, m, e, nh, y):
        z1, z2 = self.both(x, m, e, nh)
        return TF.cross_entropy(z1, y) + TF.cross_entropy(z2, y)


class WPoolSetNet(SetNet):
    """R2-11/step-278：殘差加權統計池化。
    a_i＝0.5/N＋0.5·softmax(score(h_i))（遮罩內），加權 mean／std 取代等權 mean／std；score＝Linear(W,1) 初始化 0（此時與 SetNet 逐值相同）。"""

    def __init__(self, use_cos=True, d_in=D_IN):
        super().__init__(use_cos, d_in); self.att = nn.Linear(W, 1); nn.init.zeros_(self.att.weight); nn.init.zeros_(self.att.bias)

    def wpool(self, h, m):
        s = self.att(h).squeeze(-1).masked_fill(m < 0.5, -1e9); p = torch.softmax(s, 1) * m
        cnt = m.sum(1, keepdim=True).clamp(min=1); a = 0.5 * m / cnt + 0.5 * p / p.sum(1, keepdim=True).clamp_min(1e-12)
        mean = (a[..., None] * h).sum(1); var = (a[..., None] * (h - mean[:, None]) ** 2).sum(1)
        return torch.cat([mean, var.clamp_min(1e-8).sqrt()], 1)

    def forward(self, x, m, e, nh):
        en = TF.normalize(e.float(), dim=-1); cos = en @ en.transpose(1, 2); h = self.inp(x)
        for b in self.blocks:
            h = b(h, m, cos)
        return self.head.rho(torch.cat([self.wpool(self.norm(h), m), nh], 1))


class CovSetNet(SetNet):
    """R2-11/step-279：固定投影 covariance 支路。標準化 token x 經固定正交投影 P（d_in×8，種子 20261118）得 z
    題內（遮罩）共變異的 28 個上三角非對角元素乘收縮 N/(N+5) 後，與原 mean/std 池化一起進分類頭（分類頭第一層輸入 2W+4+28）。
    shuffle＝對照：第 j 維在題內有效局上循環位移 j（破壞跨維配對、保留各維分布）。"""
    K = 8

    def __init__(self, use_cos=True, d_in=D_IN, shuffle=False):
        super().__init__(use_cos, d_in); g = torch.Generator().manual_seed(20261118)
        q, _ = torch.linalg.qr(torch.randn(d_in, self.K, generator=g)); self.register_buffer("P", q.contiguous()); self.shuffle = shuffle
        self.head.rho = nn.Sequential(nn.Linear(2 * W + 4 + self.K * (self.K - 1) // 2, W), nn.ReLU(), nn.Dropout(0.2), nn.Linear(W, 10))
        iu = torch.triu_indices(self.K, self.K, 1); self.register_buffer("iu0", iu[0]); self.register_buffer("iu1", iu[1])

    def covfeat(self, x, m):
        z = x @ self.P; n = m.sum(1).clamp(min=1)                                                   # (B,L,K)
        if self.shuffle:
            B, L, K = z.shape; ar = torch.arange(L, device=z.device)[None, :, None]; nn_ = n.long()[:, None, None]
            j = torch.arange(K, device=z.device)[None, None, :]; src = torch.where(ar < nn_, (ar + j) % nn_.clamp(min=1), ar)   # 有效局都在前 n 個位置
            z = torch.gather(z, 1, src.expand(B, L, K))
        mu = (z * m[..., None]).sum(1) / n[:, None]; zc = (z - mu[:, None]) * m[..., None]
        C = zc.transpose(1, 2) @ zc / (n - 1).clamp(min=1)[:, None, None]
        return C[:, self.iu0, self.iu1] * (n / (n + 5))[:, None]

    def forward(self, x, m, e, nh):
        en = TF.normalize(e.float(), dim=-1); cos = en @ en.transpose(1, 2); h = self.inp(x)
        for b in self.blocks:
            h = b(h, m, cos)
        return self.head.rho(torch.cat([pool(self.norm(h), m), nh, self.covfeat(x, m)], 1))


def make_oe3(arm, d_in=D_IN):
    assert arm == "SET", "OE3 只支援 SET"
    return OE3Net(True, d_in)


class OrdHead(nn.Module):
    """R2-11/step-226：序數區間頭。輸出 log P(k)（已正規化）。mode：free（自由寬度、全域 σ）、prior（寬度向段級表 3:3:3:1:1:1:1:1 收縮、全域 σ）、
    het（同 prior，σ 由題包表示輸出）。σ_q²＝a²＋b²/N；門檻 θ1＝0、內部 8 段寬度＝14·softmax(v)；ordered logit。"""
    PRIOR = [3.0, 3.0, 3.0, 1.0, 1.0, 1.0, 1.0, 1.0]

    def __init__(self, mode, lam=0.05):
        super().__init__(); assert mode in ("free", "prior", "het"); self.mode, self.lam = mode, lam
        self.rho = nn.Sequential(nn.Linear(2 * W + 4, W), nn.ReLU(), nn.Dropout(0.2), nn.Linear(W, 3 if mode == "het" else 1))
        pr = torch.tensor(self.PRIOR); self.register_buffer("logprior", torch.log(pr / pr.sum()))
        self.v = nn.Parameter(torch.zeros(8) if mode == "free" else self.logprior.clone())
        self.register_buffer("nval", torch.tensor([5.0, 10.0, 15.0, 20.0]))
        if mode != "het":
            self.sa, self.sb = nn.Parameter(torch.tensor(0.0)), nn.Parameter(torch.tensor(1.0))

    def thresholds(self):
        return torch.cat([torch.zeros(1, device=self.v.device), torch.cumsum(14.0 * torch.softmax(self.v, 0), 0)])

    def forward(self, h, m, nh):
        z = self.rho(torch.cat([pool(h, m), nh], 1)); mu = z[:, 0] + 7.0; n = (nh * self.nval).sum(1).clamp_min(1.0)
        if self.mode == "het":
            a, b = TF.softplus(z[:, 1]) + 0.05, TF.softplus(z[:, 2]) + 0.05
        else:
            a, b = (TF.softplus(self.sa) + 0.05).expand_as(mu), (TF.softplus(self.sb) + 0.05).expand_as(mu)
        s = torch.sqrt(a ** 2 + b ** 2 / n); cdf = torch.sigmoid((self.thresholds()[None, :] - mu[:, None]) / s[:, None])
        cdf = torch.cat([torch.zeros_like(cdf[:, :1]), cdf, torch.ones_like(cdf[:, :1])], 1); p = (cdf[:, 1:] - cdf[:, :-1]).clamp_min(1e-6)
        return torch.log(p / p.sum(1, keepdim=True))

    def reg(self):
        if self.mode == "free":
            return self.v.sum() * 0.0
        return self.lam * ((torch.log_softmax(self.v, 0) - self.logprior) ** 2).sum()


def make_ord(arm, mode, d_in=D_IN):
    net = make(arm, d_in); net.head = OrdHead(mode); return net


class AuxHead(nn.Module):
    """R2-11/step-228：保留十類 CE 頭（forward 只回傳 CE logits），另加輔助頭以區間截斷 ordered logit 學段級尺度。mode：true（真實間距）、unif（等距）。"""
    BOUNDS = {"true": [(-11.5, -8.5), (-8.5, -5.5), (-5.5, -2.5), (-2.5, 0.5)] + [(k - 0.5, k + 0.5) for k in range(1, 7)],
              "unif": [(k - 0.5, k + 0.5) for k in range(10)]}

    def __init__(self, ce_head, mode):
        super().__init__(); assert mode in self.BOUNDS; self.ce, self.mode = ce_head, mode
        self.aux = nn.Sequential(nn.Linear(2 * W + 4, W), nn.ReLU(), nn.Linear(W, 3))
        b = torch.tensor(self.BOUNDS[mode]); self.register_buffer("lo", b[:, 0]); self.register_buffer("hi", b[:, 1])
        self.register_buffer("nval", torch.tensor([5.0, 10.0, 15.0, 20.0])); self.last = None

    def forward(self, h, m, nh):
        zc = torch.cat([pool(h, m), nh], 1); self.last = (zc, nh); return self.ce.rho(zc)

    def aux_nll(self, y):
        zc, nh = self.last; z = self.aux(zc); mid = (self.lo + self.hi).mean() / 2
        mu = z[:, 0] * (self.hi[-1] - self.lo[0]) / 4 + mid; n = (nh * self.nval).sum(1).clamp_min(1.0)
        a, b = TF.softplus(z[:, 1]) + 0.05, TF.softplus(z[:, 2]) + 0.05; s = torch.sqrt(a ** 2 + b ** 2 / n)
        p = torch.sigmoid((self.hi[y] - mu) / s) - torch.sigmoid((self.lo[y] - mu) / s)
        return -torch.log(p.clamp_min(1e-6)).mean()


def make_aux(arm, mode, d_in=D_IN):
    net = make(arm, d_in); net.head = AuxHead(net.head, mode); return net


SOFT_CENTERS = {"true": [-10.0, -7.0, -4.0, -1.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0], "unif": [float(k) for k in range(10)]}


def soft_targets(mode, eps=0.05, s2=8.0):
    """step-229：固定軟標籤矩陣 T[y, k]；本類 1−eps，其餘 eps 依 exp(−(c_k−c_y)²/s2) 分給非真類。"""
    c = torch.tensor(SOFT_CENTERS[mode]); w = torch.exp(-(c[None] - c[:, None]) ** 2 / s2); w.fill_diagonal_(0)
    return (1 - eps) * torch.eye(10) + eps * w / w.sum(1, keepdim=True)


class KDHead(nn.Module):
    """R2-11/step-288：保留十類 CE 頭（forward 只回傳 CE logits），另加零初始化線性二元頭 s＝a·r＋b
    r＝[池化 mean、std、N one-hot]（與 CE 頭同一輸入），只供訓練損失 λ·BCE(s, t)。線性層在 fork_rng 內建立：
    不消耗主亂數流，主幹初始化、dropout 與無此頭的 SET 相同。"""

    def __init__(self, ce_head):
        super().__init__(); self.ce = ce_head
        with torch.random.fork_rng(devices=[]):
            self.lin = nn.Linear(2 * W + 4, 1)
        nn.init.zeros_(self.lin.weight); nn.init.zeros_(self.lin.bias); self.last = None

    def forward(self, h, m, nh):
        zc = torch.cat([pool(h, m), nh], 1); self.last = zc; return self.ce.rho(zc)

    def logit(self):
        return self.lin(self.last).squeeze(1)


def make_kd(arm, d_in=D_IN):
    assert arm == "SET", "KD 只支援 SET"
    net = make(arm, d_in); net.head = KDHead(net.head); return net
