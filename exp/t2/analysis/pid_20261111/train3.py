"""R2-11/step-99：train.py 的複本，只多 --feats3（戰術摘要嵌入）；其餘與 E 相同。
R2-11/step-86：單局玩家辨識編碼器（事前登錄見 exp/t2/activity.jsonl）。
只用 Train 切分的目標方棋局訓練：Transformer 讀整局雙方落子（落點＋是誰的手＋手數＋目標方執色），
目標方各手的輸出平均 → 256 維 L2 正規化嵌入；CosFace（s 30、m 0.25）對 5,606 位 Train 玩家分類（類別＝玩家，不分執色，
讓同一人黑白兩色靠近）。隨機 D4 對稱增強。
早停只看 Pilot（玩家不在 Train、也不在融合評估集）：每位玩家同色兩組各 10 局的最近鄰 top-1（同色）＋
另一色 10 局（跨色）的最近鄰 top-1，取平均。另記 Train 保留局（每 20 局取 1）的單局封閉集 top-1／top-5。
結束後以 8 個對稱平均嵌入全部 100 萬局（目標方與對手方各一）與測試 10,000 局（雙方）。
用法：python exp/t2/analysis/pid_20261110/train.py --tag A [--d 384 --layers 8 --lr 5e-4 --epochs 30]"""
import argparse, json, math, time
from pathlib import Path
import numpy as np, torch, torch.nn as nn, torch.nn.functional as F
OUT = Path("exp/t2/analysis/pid_20261110")
PAD, PASS, L = 362, 361, 320


def sym_table():
    t = np.zeros((8, 363), np.int64)
    for s in range(8):
        for p in range(363):
            if p >= 361:
                t[s, p] = p; continue
            x, y = p % 19, p // 19
            if s & 1: x = 18 - x
            if s & 2: y = 18 - y
            if s & 4: x, y = y, x
            t[s, p] = y * 19 + x
    return torch.from_numpy(t)


class Enc(nn.Module):
    def __init__(self, d, layers, heads, out=256, npat=0, ext3_cards=()):
        super().__init__()
        self.pos = nn.Embedding(363, d, padding_idx=PAD); self.who = nn.Embedding(2, d); self.idx = nn.Embedding(L, d); self.col = nn.Embedding(2, d)
        self.npat = npat
        if npat:                                   # 盤面感知（prep2）：3×3 標準化局部型、與前一手距離、提子數、落子後的氣
            self.pat = nn.Embedding(npat, d); self.dp = nn.Embedding(8, d); self.cap = nn.Embedding(3, d); self.lib = nn.Embedding(5, d)
        lay = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.1, activation="gelu", batch_first=True, norm_first=True)
        self.tr = nn.TransformerEncoder(lay, layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d); self.head = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, out))
        self.register_buffer("ar", torch.arange(L), persistent=False)
        # step-99：戰術摘要（prep3 的 moves3.npz）。放在最後建立，原有模組的初始化順序與 E 相同
        self.ext3 = nn.ModuleList([nn.Embedding(int(c), d) for c in ext3_cards])

    def forward(self, pos, who, col, ext=None):
        pad = pos == PAD
        x = self.pos(pos) + self.who(who) + self.idx(self.ar)[None] + self.col(col)[:, None]
        if ext is not None:
            x = x + self.pat(ext[0]) + self.dp(ext[1]) + self.cap(ext[2]) + self.lib(ext[3])
            for k, emb in enumerate(self.ext3):
                x = x + emb(ext[4 + k])
        h = self.norm(self.tr(x, src_key_padding_mask=pad))
        m = ((who == 1) & ~pad).float()
        z = (h * m[..., None]).sum(1) / m.sum(1, keepdim=True).clamp_min(1)
        return F.normalize(self.head(z).float(), dim=-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True); ap.add_argument("--d", type=int, default=384); ap.add_argument("--layers", type=int, default=8)
    ap.add_argument("--heads", type=int, default=8); ap.add_argument("--lr", type=float, default=5e-4); ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=512); ap.add_argument("--seed", type=int, default=20261110); ap.add_argument("--data", default="moves.npz")
    ap.add_argument("--patience", type=int, default=4); ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--embed-limit", type=int, default=0, help="煙霧測試：只嵌入前 K 局")
    ap.add_argument("--m-warm", type=float, default=0.0, help="margin 由 0 線性升到 0.25 的 epoch 數（0＝一開始就 0.25）")
    ap.add_argument("--scale", type=float, default=30.0)
    ap.add_argument("--feats", default="", help="盤面感知特徵檔（prep2 的 moves2.npz）")
    ap.add_argument("--feats3", default="", help="step-99 戰術摘要特徵檔（prep3 的 moves3.npz）；須同時給 --feats")
    ap.add_argument("--train-parts", default="train", help="訓練類別來源 partition（逗號分隔），例如 train,pilot")
    ap.add_argument("--exclude-fold", type=int, default=-1, help="step-243：排除 SET 玩家折 f 的全部玩家（類別與訓練局皆不含）；-1＝舊行為")
    ap.add_argument("--fold-file", default="player_fold.npy", help="玩家編號→折號（0～4；-1＝不在任何折）")
    ap.add_argument("--select", default="select", help="選最佳檢查點的指標：select（Pilot 開放集，預設）或 closed_top1（Train 保留局封閉集，供 D1）")
    a = ap.parse_args()
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    dev = torch.device("cuda")
    z = np.load(OUT / a.data)
    parts = list(z["parts"]); part = z["part"]; player = z["player"]; color = z["color"].astype(np.int64)
    POS = torch.from_numpy(z["pos"].astype(np.int32)).to(dev); WHO = torch.from_numpy(z["who"]).to(dev); COL = torch.from_numpy(color).to(dev)
    SYM = sym_table().to(dev)
    EXT, TEXT, npat = None, None, 0
    if a.feats:
        z2 = np.load(OUT / a.feats); npat = int(z2["npat"])
        EXT = [torch.from_numpy(z2[k].astype(np.int32 if k == "pat" else np.uint8)).to(dev) for k in ("pat", "dprev", "cap", "lib")]
        TEXT = [torch.from_numpy(z2["t_" + k].astype(np.int32 if k == "pat" else np.uint8)).to(dev) for k in ("pat", "dprev", "cap", "lib")]
    cards3 = ()
    if a.feats3:
        assert a.feats, "--feats3 須同時給 --feats"
        z3 = np.load(OUT / a.feats3); f3 = [str(x) for x in z3["fields"]]; cards3 = tuple(int(c) for c in z3["card"])
        assert z3[f3[0]].shape == z2["pat"].shape and z3["t_" + f3[0]].shape == z2["t_pat"].shape
        EXT += [torch.from_numpy(z3[k]).to(dev) for k in f3]; TEXT += [torch.from_numpy(z3["t_" + k]).to(dev) for k in f3]
    tr_all = np.flatnonzero(np.isin(part, [parts.index(x) for x in a.train_parts.split(",")]))
    if a.exclude_fold >= 0:
        pfold = np.load(OUT / a.fold_file); n0 = len(tr_all); tr_all = tr_all[pfold[player[tr_all]] != a.exclude_fold]
        print(f"[{a.tag}] 排除折 {a.exclude_fold}：Train 局 {n0}→{len(tr_all)}、排除玩家 {int((pfold == a.exclude_fold).sum())}", flush=True)
    hold = tr_all[(z["src"][tr_all].astype(np.int64) * 1000003 + z["row"][tr_all]) % 20 == 0]
    tr = np.setdiff1d(tr_all, hold)
    cls_players = np.unique(player[tr_all]); cmap = {p: i for i, p in enumerate(cls_players)}
    Y = torch.from_numpy(np.array([cmap.get(p, -1) for p in player], np.int64)).to(dev)
    print(f"[{a.tag}] Train 局 {len(tr)}、保留 {len(hold)}、類別 {len(cls_players)}", flush=True)
    # Pilot 開放集評估組（固定）
    pil = np.flatnonzero(part == parts.index("pilot"))
    prng = np.random.default_rng(7)
    groups = {}
    for gi in pil:
        groups.setdefault((player[gi], color[gi]), []).append(gi)
    A, B, X = {}, {}, {}
    for (p, c), g in groups.items():
        g = list(prng.permutation(g))
        if len(g) >= 20:
            A[p, c], B[p, c] = g[:10], g[10:20]
    for (p, c) in list(A):
        o = groups.get((p, 1 - c), [])
        if len(o) >= 10:
            X[p, c] = list(prng.permutation(o))[:10]
    ev_idx = np.unique(np.concatenate([np.array(v) for d_ in (A, B, X) for v in d_.values()]))
    print(f"[{a.tag}] Pilot 同色組 {len(A)}、跨色組 {len(X)}、評估局 {len(ev_idx)}", flush=True)

    model = Enc(a.d, a.layers, a.heads, npat=npat, ext3_cards=cards3).to(dev)
    Wc = nn.Parameter(torch.randn(len(cls_players), 256, device=dev) * 0.01)
    opt = torch.optim.AdamW([{"params": model.parameters()}, {"params": [Wc], "weight_decay": 0.0}], lr=a.lr, weight_decay=0.05)
    spe = len(tr) // a.batch; total = a.epochs * spe; warm = 2000
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))
    print(f"[{a.tag}] 參數 {sum(p.numel() for p in model.parameters()) / 1e6:.1f}M、每 epoch {spe} 步", flush=True)

    @torch.no_grad()
    def embed(idx, side="tgt", syms=(0,), bs=2048, src=None, ext_src=None):
        model.eval(); out = []
        P_, W_, C_ = src if src is not None else (POS, WHO, COL)
        X_ = ext_src if src is not None else EXT
        for i in range(0, len(idx), bs):
            j = torch.as_tensor(idx[i:i + bs], device=dev)
            pos, who, col = P_[j].long(), W_[j].long(), C_[j]
            ext = [t[j].long() for t in X_] if X_ is not None else None
            if side == "opp":
                who = torch.where(pos == PAD, torch.zeros_like(who), 1 - who); col = 1 - col
            acc = 0
            for s in syms:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    acc = acc + model(SYM[s][pos], who, col, ext)
            out.append(F.normalize(acc, dim=-1).half().cpu())
        model.train()
        return torch.cat(out).float().numpy()

    def evaluate():
        E = embed(ev_idx); pos_of = {g: i for i, g in enumerate(ev_idx)}
        def setv(gs):
            v = E[[pos_of[g] for g in gs]].mean(0); return v / np.linalg.norm(v)
        res = {}
        for c in (0, 1):
            ka = [k for k in A if k[1] == c]
            Am = np.stack([setv(A[k]) for k in ka]); Bm = np.stack([setv(B[k]) for k in ka])
            res[f"same_c{c}"] = float(np.mean((Am @ Bm.T).argmax(1) == np.arange(len(ka))))
            kx = [k for k in ka if k in X]
            # 跨色：A（色 c）對所有 X 組中由色 1−c 局組成者（X 的鍵色為 c）
            Xk = [k for k in X if k[1] == c]; Xm = np.stack([setv(X[k]) for k in Xk]); xp = [k[0] for k in Xk]
            Am2 = np.stack([setv(A[k]) for k in kx])
            res[f"cross_c{c}"] = float(np.mean([xp[j] == k[0] for k, j in zip(kx, (Am2 @ Xm.T).argmax(1))]))
            # 單局對同色 B 組（排除 B 內的局）
            sg = [g for k in ka for g in A[k]]; sp = [k[0] for k in ka for _ in A[k]]
            res[f"single_c{c}"] = float(np.mean([sp[i] == ka[j][0] for i, j in enumerate((E[[pos_of[g] for g in sg]] @ Bm.T).argmax(1))]))
        res["same"] = (res["same_c0"] + res["same_c1"]) / 2; res["cross"] = (res["cross_c0"] + res["cross_c1"]) / 2
        res["single"] = (res["single_c0"] + res["single_c1"]) / 2; res["select"] = (res["same"] + res["cross"]) / 2
        Eh = embed(hold); lg = torch.from_numpy(Eh) @ F.normalize(Wc.detach().float(), dim=-1).cpu().T
        yh = Y[torch.as_tensor(hold, device=dev)].cpu()
        top = lg.topk(5, dim=1).indices
        res["closed_top1"] = float((top[:, 0] == yh).float().mean()); res["closed_top5"] = float((top == yh[:, None]).any(1).float().mean())
        return res

    log = []; best, bad, step, t0 = -1, 0, 0, time.time()
    s_, M_ = a.scale, 0.25
    for ep in range(a.epochs):
        perm = rng.permutation(tr)
        for b in range(spe):
            j = torch.as_tensor(perm[b * a.batch:(b + 1) * a.batch], device=dev)
            sy = torch.randint(0, 8, (len(j),), device=dev)
            pos = SYM[sy[:, None], POS[j].long()]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                e = model(pos, WHO[j].long(), COL[j], [t[j].long() for t in EXT] if EXT is not None else None)
            cos = e @ F.normalize(Wc, dim=-1).T
            y = Y[j]
            m_ = M_ * min(1.0, step / (a.m_warm * spe)) if a.m_warm > 0 else M_
            logits = s_ * (cos - m_ * F.one_hot(y, cos.shape[1]))
            loss = F.cross_entropy(logits, y)
            opt.zero_grad(set_to_none=True); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); sched.step(); step += 1
            if step % 200 == 0:
                print(f"[{a.tag}] ep {ep} step {step} loss {loss.item():.3f} lr {sched.get_last_lr()[0]:.2e} {time.time() - t0:.0f}s", flush=True)
            if a.max_steps and step >= a.max_steps:
                break
        r = evaluate(); r.update(epoch=ep, step=step, sec=time.time() - t0); log.append(r)
        print(f"[{a.tag}] EVAL ep {ep}: " + json.dumps({k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()}), flush=True)
        (OUT / f"log_{a.tag}.json").write_text(json.dumps(log, indent=1), encoding="utf-8")
        if r[a.select] > best + 1e-3:
            best, bad = r[a.select], 0
            torch.save({"model": model.state_dict(), "Wc": Wc.detach().cpu(), "args": vars(a), "eval": r, "cls_players": cls_players}, OUT / f"enc_{a.tag}.pt")
        else:
            bad += 1
            if bad >= a.patience:
                break
        if a.max_steps and step >= a.max_steps:
            break
    ck = torch.load(OUT / f"enc_{a.tag}.pt", weights_only=False); model.load_state_dict(ck["model"])
    print(f"[{a.tag}] 最佳 {a.select} {best:.4f}（epoch {ck['eval']['epoch']}）；開始 8 對稱嵌入", flush=True)
    allg = np.arange(a.embed_limit or len(part)); syms = tuple(range(8))
    np.save(OUT / f"emb_{a.tag}_tgt.npy", embed(allg, "tgt", syms).astype(np.float16)); print(f"[{a.tag}] 目標方完成 {time.time() - t0:.0f}s", flush=True)
    np.save(OUT / f"emb_{a.tag}_opp.npy", embed(allg, "opp", syms).astype(np.float16)); print(f"[{a.tag}] 對手方完成 {time.time() - t0:.0f}s", flush=True)
    tsrc = (torch.from_numpy(z["t_pos"].astype(np.int32)).to(dev), torch.from_numpy(z["t_who"]).to(dev), torch.from_numpy(z["t_color"].astype(np.int64)).to(dev))
    ti = np.arange(min(len(z["t_q"]), a.embed_limit or len(z["t_q"])))
    np.save(OUT / f"temb_{a.tag}_tgt.npy", embed(ti, "tgt", syms, src=tsrc, ext_src=TEXT).astype(np.float16))
    np.save(OUT / f"temb_{a.tag}_opp.npy", embed(ti, "opp", syms, src=tsrc, ext_src=TEXT).astype(np.float16))
    print(f"[{a.tag}] 全部完成 {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
