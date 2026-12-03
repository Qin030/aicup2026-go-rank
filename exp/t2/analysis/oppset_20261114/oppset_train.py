"""R2-11/step-146 OPPSET 訓練（H200 GPU；只讀 train_tokens.npz＝只含 Train）。同玩家同執色題包、N∈{5,10,15,20} 均勻、玩家 10% 固定留出作 dev 早停；
AdamW 3e-4、wd 1e-2、batch 256 題、最多 30,000 步、每 500 步 dev、patience 8。每個 (arm, seed) 存 /mnt/aicup/oppset/<arm>_s<seed>.pt（state、mu、sd、info）。
用法：python exp/t2/analysis/oppset_20261114/oppset_train.py --arms SET,POOL --seeds 1,2,3,4,5"""
import json, sys, time
from pathlib import Path
import numpy as np, torch
import torch.nn.functional as TF
sys.path.insert(0, str(Path(__file__).resolve().parent))
import oppset_lib as L
NUM, BS, MAXS, EVERY, PAT = [5, 10, 15, 20], 256, 30000, 500, 8
import os
OUT = Path(os.environ.get("OPPSET_OUT", "/mnt/aicup/oppset")); OUT.mkdir(parents=True, exist_ok=True)   # 筆電：OPPSET_OUT=exp/t2/analysis/oppset_20261114/models


def adj6(z, y):
    """step-155：A↔1D…5D↔6D 六條邊界的相鄰條件項與成對排序項（缺一側跳過）。"""
    conds, pairs = [], []
    for k in range(3, 9):
        a, b = y == k, y == k + 1
        if a.any() and b.any():
            d = z[:, k + 1] - z[:, k]
            conds.append(0.5 * (TF.softplus(d[a]).mean() + TF.softplus(-d[b]).mean())); pairs.append(TF.softplus(-(d[b][:, None] - d[a][None, :])).mean())
    if not conds:
        zero = z.sum() * 0; return zero, zero
    return torch.stack(conds).mean(), torch.stack(pairs).mean()


def main():
    arg = lambda k, d: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d
    arms, seeds = arg("--arms", "SET").split(","), [int(s) for s in arg("--seeds", "1").split(",")]
    LR, WD, DROP, LS = float(arg("--lr", "3e-4")), float(arg("--wd", "1e-2")), float(arg("--drop", "0.2")), float(arg("--ls", "0"))     # step-190：調參
    OFFF, OFFW = arg("--offset", ""), [float(v) for v in arg("--offset-w", "0.4,0.06").split(",")]   # step-300：互補訓練（全 Train：off_da 的 A_full／D_full）；預設關
    BAT = {}
    NSUB, NSR = float(arg("--n20-sub", "0")), {}                           # step-301：訓練題包抽到 N=20 時以機率 NSUB 改抽 15 局（每種子獨立亂數）；0＝關（同 train_oof step-298）
    WIDTH = int(arg("--width", "128"))                                       # step-299：SetNet 寬度（預設 128＝原模型；設 oppset_lib.W，只影響本程序）
    if WIDTH != 128:
        assert WIDTH % L.HEADS == 0; L.W = WIDTH
    BS_, HEADS_ = int(arg("--bs", str(BS))), int(arg("--heads", str(L.HEADS)))   # step-311：訓練批次大小、注意力頭數（預設 256／4＝原模型；設 oppset_lib.HEADS，只影響本程序）
    if HEADS_ != L.HEADS:
        assert L.W % HEADS_ == 0; L.HEADS = HEADS_
    EVERY_, PAT_ = int(arg("--every", str(EVERY))), int(arg("--pat", str(PAT)))
    EMA_START, EMA_B = int(arg("--ema-start", "0")), float(arg("--ema-beta", "0.99"))   # step-201：延遲啟動短記憶 EMA（同 train_oof.py step-198 D）
    tokf, tag = arg("--tokens", "train_tokens.npz"), arg("--tag", "")      # step-148：--tokens train_tokens_u.npz --tag U
    AUXM = arg("--aux", "")                                                  # step-228
    ORDM = arg("--ordinal", "")                                              # step-226：序數區間頭 free|prior|het
    RDROP = float(arg("--rdrop", "-1"))                                      # step-219：R-Drop α（同 train_oof；-1＝關閉）
    if RDROP >= 0 and (LS > 0 or any(k in sys.argv for k in ("--class-weight", "--nweight", "--hard", "--cond", "--pair"))):
        raise SystemExit("--rdrop 只支援標準 CE（不與 LS、加權或 cond／pair 併用）")
    if LS > 0 and any(k in sys.argv for k in ("--class-weight", "--nweight", "--hard")):
        raise SystemExit("--ls 與 --class-weight／--nweight／--hard 併用時 LS 不會生效（11/15 第二十一組）：不支援此組合")
    dev = torch.device("cuda"); torch.backends.cuda.matmul.allow_tf32 = True
    z = np.load(Path(__file__).resolve().parent / tokf)
    X, y, player, color, E = z["X"], z["y"].astype(np.int64), z["player"], z["color"], z["E"]
    base_players = set(np.asarray(player).tolist())
    if "--extra" in sys.argv:                                   # step-151：加入額外玩家（例：Pilot），dev 仍只從原 token 的玩家抽
        zx = np.load(Path(__file__).resolve().parent / arg("--extra", ""))
        assert not base_players & set(zx["player"].tolist()), "額外玩家與原玩家重疊"
        X, y, player, color, E = (np.concatenate([X, zx["X"]]), np.concatenate([y, zx["y"].astype(np.int64)]), np.concatenate([player, zx["player"]]),
                                   np.concatenate([color, zx["color"]]), np.concatenate([E, zx["E"]]))
    HDW_TR = float(arg("--hd1w-train", "1"))                                # step-251：訓練題包內 HD1 局權重（1＝舊抽法、亂數消耗不變）
    if HDW_TR != 1:
        assert "--extra" not in sys.argv and "--alt" not in sys.argv, "--hd1w-train 不與 --extra／--alt 併用"
        zr = np.load(Path(__file__).resolve().parent / "train_tokens.npz")   # HD 欄位以原始 token 為準（第 24、25 欄＝HD1），逐列核對對齊
        assert len(zr["y"]) == len(y) and (zr["player"] == player).all() and (zr["color"] == color).all() and (zr["y"] == y).all()
        hd1 = zr["X"][:, 24:26].sum(1) > 0; print(f"[hd1w-train {HDW_TR}] HD1 局 {int(hd1.sum())}／{len(hd1)}", flush=True)
    mu, sd = X.mean(0), X.std(0) + 1e-6; Xs = ((X - mu) / sd).astype(np.float32)
    Xg, Eg, yg =torch.from_numpy(Xs).to(dev), torch.from_numpy(E.astype(np.float16)).to(dev), torch.from_numpy(y).to(dev)
    Xalt = None
    if "--alt" in sys.argv:                                     # step-163：縮減庫 token（同列序），以原完整 token 的 mu/sd 標準化
        za = np.load(Path(__file__).resolve().parent / arg("--alt", ""))["X"]; assert za.shape == X.shape
        Xalt = torch.from_numpy(((za - mu) / sd).astype(np.float32)).to(dev); arng = np.random.default_rng(424242)
    pools = {}
    for i, (p, c) in enumerate(zip(player, color)):
        pools.setdefault((int(p), int(c)), []).append(i)
    pools = {k: np.array(v) for k, v in pools.items() if len(v) >= 5}
    up = np.array(sorted({p for p, _ in pools if p in base_players})); devp = set(np.random.default_rng(int(arg("--dev-seed", "20261114"))).choice(up, len(up) // 10, replace=False).tolist())   # step-166：--dev-seed
    trk = [k for k in pools if k[0] not in devp]; dvk = [k for k in pools if k[0] in devp]
    LEVS = {int(v) for v in arg("--levels", "").split(",") if v != ""}        # step-271 整合：奇偶級專家只用指定等級的池訓練／早停（同 train_oof；預設空＝全部、原路徑不變）
    if LEVS:
        trk = [k for k in trk if int(y[pools[k][0]]) in LEVS]; dvk = [k for k in dvk if int(y[pools[k][0]]) in LEVS]
    print(f"Train 局 {len(y)}、池 {len(pools)}（訓練 {len(trk)}／dev {len(dvk)}）", flush=True)
    W_COND, W_PAIR = float(arg("--cond", "0")), float(arg("--pair", "0"))               # step-155
    hardw = None
    nw = None
    cw = None
    if "--class-weight" in sys.argv:                                                     # step-172：例 4-7:2 → 1D～4D 的 CE 權重 2（懲罰加倍）
        rg, wv = arg("--class-weight", "").split(":"); cwv = np.ones(10, np.float32)                # step-174：亦可 3,5,8:2（任意等級組合）
        for part in rg.split(","):
            lo, hi = (map(int, part.split("-")) if "-" in part else (int(part), int(part))); cwv[lo:hi + 1] = float(wv)
        cw = torch.from_numpy(cwv).to(dev); print("類別權重", cwv.tolist(), flush=True)
    if "--nweight" in sys.argv:                                                          # step-157：每級內四種 N 等權
        pny = np.zeros((10, 4))
        for c in range(10):
            ks_c = [k for k in trk if int(y[pools[k][0]]) == c]
            for k in ks_c:
                sup = [int(q <= len(pools[k])) for q in NUM]; pny[c] += np.array(sup) / max(sum(sup), 1)
            pny[c] /= max(len(ks_c), 1)
        assert (pny > 0).all(), "有等級×N 無支援"
        nwm = 0.25 / pny; nw = torch.from_numpy(nwm.astype(np.float32)).to(dev); print("N 權重範圍", round(float(nwm.min()), 4), round(float(nwm.max()), 4), flush=True)
    if "--hard" in sys.argv:                                                              # step-156：難玩家加權
        hz = np.load(Path(__file__).resolve().parent / arg("--hard", ""))
        hmap = {(int(p_), int(c_)): int(h_) for p_, c_, h_ in zip(hz["pool_player"], hz["pool_color"], hz["hard"])}
        if "--hard-shuffle" in sys.argv:                                                 # 對照：等級×池大小內打亂
            rs = np.random.default_rng(20261116); groups = {}
            for k in trk:
                groups.setdefault((int(y[pools[k][0]]), len(pools[k]) >= 20), []).append(k)
            for g in groups.values():
                hv = [hmap.get(k, 0) for k in g]
                for k, j in zip(g, rs.permutation(len(g))):
                    hmap[k] = hv[j]
        hbar = np.array([np.mean([hmap.get(k, 0) for k in trk if int(y[pools[k][0]]) == c] or [0]) for c in range(10)], np.float32)
        hardw = (hmap, torch.from_numpy(hbar).to(dev)); print("hard 比例（訓練池，依等級）", np.round(hbar, 3).tolist(), flush=True)

    def batch(keys, rng, bs=BS_, hdw=1.0):
        ks = [keys[i] for i in rng.integers(0, len(keys), bs)]; idx = np.zeros((bs, 20), np.int64); m = np.zeros((bs, 20), np.float32); nh = np.zeros((bs, 4), np.float32); yy = np.zeros(bs, np.int64)
        for b, k in enumerate(ks):
            pl = pools[k]; cand = [q for q in NUM if q <= len(pl)]; n = cand[rng.integers(0, len(cand))]
            if NSUB > 0 and keys is trk and n == 20 and NSR["r"].random() < NSUB:   # step-301
                n = 15
            if hdw == 1.0:
                g = rng.choice(pl, n, replace=False)
            else:                                                            # step-251：逐次加權不放回（HD1 局權重 hdw、其他局 1）
                wv = np.where(hd1[pl], hdw, 1.0); g = rng.choice(pl, n, replace=False, p=wv / wv.sum())
            idx[b, :n] = g; m[b, :n] = 1; nh[b, NUM.index(n)] = 1; yy[b] = y[g[0]]
        BAT["idx"] = idx                                                   # step-300（不影響亂數）
        it = torch.from_numpy(idx).to(dev); xx = Xg[it]
        if Xalt is not None and keys is trk:
            fl = torch.from_numpy(arng.random(bs) < 0.5).to(dev); xx = torch.where(fl[:, None, None], Xalt[it], xx)
        return xx, torch.from_numpy(m).to(dev), Eg[it], torch.from_numpy(nh).to(dev), torch.from_numpy(yy).to(dev), ks

    vb = [batch(dvk, np.random.default_rng(7 + i), 512) for i in range(30)]
    if OFFF:                                                                  # step-300
        assert not (RDROP >= 0 or ORDM or AUXM or LS > 0 or EMA_START > 0 or "--extra" in sys.argv or "--alt" in sys.argv or "--ema" in sys.argv), "--offset 只支援標準 CE"
        OFZ = np.load(Path(__file__).resolve().parent / OFFF); OA = torch.from_numpy(OFZ["A_full"].astype(np.float32)).to(dev); OD = torch.from_numpy(OFZ["D_full"].astype(np.float32)).to(dev)
        assert len(OA) == len(X), "偏移列數與 token 不同"
        def off_of(idx, mm):
            it_ = torch.from_numpy(idx).to(dev); w_ = mm[..., None]; c_ = mm.sum(1, keepdim=True).clamp(min=1)
            return OFFW[0] * torch.log_softmax((OA[it_] * w_).sum(1) / c_, 1) + OFFW[1] * torch.log_softmax((OD[it_] * w_).sum(1) / c_, 1)
        VOFF = []
        for i in range(30):
            b_ = batch(dvk, np.random.default_rng(7 + i), 512); VOFF.append(off_of(BAT["idx"], b_[1])); assert torch.equal(b_[4], vb[i][4])
    for arm in arms:
        for s in seeds:
            p = OUT / f"{arm}{tag}_s{s}.pt"
            if p.is_file():
                continue
            t0 = time.time(); torch.manual_seed(s); rng = np.random.default_rng(1000 + s); NSR["r"] = np.random.default_rng(2026111989 + 1000 * s)   # step-301：--n20-sub 專用
            model = (L.make_ord(arm, ORDM, X.shape[1]) if ORDM else (L.make_aux(arm, AUXM, X.shape[1]) if AUXM else L.make(arm, X.shape[1]))).to(dev); opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD); lossf = torch.nn.CrossEntropyLoss(); losst = torch.nn.CrossEntropyLoss(label_smoothing=LS)
            for mod in model.modules():
                if isinstance(mod, torch.nn.Dropout):
                    mod.p = DROP
            best, best_state, bad, hist = float("inf"), None, 0, []
            ema = {k: v.detach().clone() for k, v in model.state_dict().items()} if "--ema" in sys.argv else None   # step-160：權重 EMA（衰減 0.999），評估與存檔用 EMA 權重
            for step in range(1, MAXS + 1):
                model.train(); x, m, e, nh, yy, ks = batch(trk, rng, hdw=HDW_TR); z_ = model(x, m, e, nh)
                if OFFF:
                    z_ = z_ + off_of(BAT["idx"], m)
                if RDROP >= 0:                                                  # step-219：雙前向，平均 CE＋α/2·對稱 KL（同 train_oof.py）
                    z2 = model(x, m, e, nh); l1, l2 = torch.log_softmax(z_, 1), torch.log_softmax(z2, 1)
                    kl = ((l1.exp() * (l1 - l2)).sum(1) + (l2.exp() * (l2 - l1)).sum(1)).mean()
                    loss = 0.5 * (TF.nll_loss(l1, yy) + TF.nll_loss(l2, yy)) + RDROP / 2 * kl
                elif cw is not None:
                    loss = (cw[yy] * TF.cross_entropy(z_, yy, reduction="none")).mean()
                elif nw is not None:
                    loss = (nw[yy, nh.argmax(1)] * TF.cross_entropy(z_, yy, reduction="none")).mean()
                elif hardw is None:
                    loss = losst(z_, yy)
                else:
                    hv = torch.tensor([hardw[0].get(k, 0) for k in ks], dtype=torch.float32, device=dev)
                    loss = ((1 + 0.5 * hv) / (1 + 0.5 * hardw[1][yy]) * TF.cross_entropy(z_, yy, reduction="none")).mean()
                if ORDM:
                    loss = loss + model.head.reg()
                if AUXM:
                    loss = loss + 0.5 * model.head.aux_nll(yy)
                if W_COND or W_PAIR:
                    c_, p_ = adj6(z_, yy); loss = loss + W_COND * c_ + W_PAIR * p_
                opt.zero_grad(); loss.backward(); opt.step()
                if EMA_START > 0 and step >= EMA_START:
                    with torch.no_grad():
                        if ema is None:
                            ema = {k_: v_.detach().clone() for k_, v_ in model.state_dict().items()}
                        else:
                            for k_, v_ in model.state_dict().items():
                                ema[k_].mul_(EMA_B).add_(v_.detach(), alpha=1 - EMA_B) if v_.dtype.is_floating_point else ema[k_].copy_(v_)
                elif ema is not None:
                    with torch.no_grad():
                        for k_, v_ in model.state_dict().items():
                            ema[k_].mul_(0.999).add_(v_.detach(), alpha=0.001) if v_.dtype.is_floating_point else ema[k_].copy_(v_)
                if step % EVERY_ == 0:
                    if ema is not None:
                        live = {k_: v_.detach().clone() for k_, v_ in model.state_dict().items()}; model.load_state_dict(ema)
                    model.eval()
                    with torch.no_grad():
                        vl = float(np.mean([lossf(model(*b[:4]) + (VOFF[i_] if OFFF else 0), b[4]).item() for i_, b in enumerate(vb)])); acc = float(np.mean([(model(*b[:4]).argmax(1) == b[4]).float().mean().item() for b in vb]))
                    hist.append((step, round(vl, 4), round(acc, 4)))
                    if vl < best - 1e-4:
                        best, best_state, bad = vl, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, 0
                    else:
                        bad += 1
                    if ema is not None:
                        model.load_state_dict(live)
                    if bad >= PAT_:
                        break
                if not np.isfinite(loss.item()):
                    raise SystemExit(f"TrainingAnomaly: [{arm} s{s}] loss 非有限值（step {step}）")
            torch.save({"state": best_state, "mu": mu, "sd": sd, "arm": arm, "tag": tag, "d_in": int(X.shape[1]), "seed": s, "hist": hist, "best_dev_loss": best, "argv": sys.argv[1:], "config": {"lr": LR, "wd": WD, "drop": DROP, "ls": LS, "every": EVERY_, "pat": PAT_, "ema_start": EMA_START, "ema_beta": EMA_B, "rdrop": RDROP, "ordinal": ORDM, "aux": AUXM, "tokens": tokf, "maxs": MAXS, "bs": BS_, "heads": L.HEADS, "width": WIDTH, "offset": OFFF, "offset_w": OFFW, "n20_sub": NSUB}}, p)
            print(f"[{arm}{tag} s{s}] 停於 {step} 步、最佳 dev loss {best:.4f}、末 dev acc {hist[-1][2]}、{round(time.time() - t0)} 秒", flush=True)


if __name__ == "__main__":
    main()
