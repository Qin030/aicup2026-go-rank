"""R2-04/step-194（事前登錄見 activity
盤面：目標方落子『之後』的局面（輪到對手；同 r2_04_se 的分數盤面），HumanSL 22 層盤面特徵＋19 維全域特徵；metadata 固定為 KGS 1d profile（不含任何等級資訊，只是固定條件）。
分數頭：trunkfinal（384×19×19）平均＋最大池化 → 768 → 256 → 1。排序損失：每組 10 級各 1 盤、每盤 7 個局面平均 s̄，L＝1/9 Σ_{i≥2} −log(e^{s̄_i}/Σ_{k≤i} e^{s̄_k})（同 r2_04_se）。
子指令：prep（特徵快取，只含 Train）｜train --half A|B|all｜score --model <名> --who <A|B|all>｜gate。只讀 Train；H200 執行。
用法：python exp/t2/analysis/hslse_20261114/hslse.py <子指令> …"""
import csv, json, math, sys, time, zlib
from pathlib import Path
import numpy as np, pandas as pd, torch
import torch.nn as nn
import torch.nn.functional as TF
ROOT = Path(__file__).resolve().parents[4]; D = Path(__file__).resolve().parent; CACHE = Path(__import__("os").environ.get("HSLSE_CACHE", "/mnt/aicup/hslse")); CACHE.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT / "exp/t2/analysis/hslpt_20261107"))
csv.field_size_limit(1 << 30)
NPOS, P_PER, G, LEVELS = 16, 7, 16, 10
arg = lambda k, d: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d
_F = {}


def featurize(args):
    import hslpt as P
    from src.common.sgf_parser import parse_sgf
    sgf, color, key, *rest = args
    komi = rest[0] if rest else 6.5                                          # step-253 K：prep --komi-hd 才傳入（HD0 6.5、其他 0.5）
    if "f" not in _F:
        _F["f"] = P.Features(torch.load(P.CKPT, map_location="cpu", weights_only=False)["config"], 19)
    r = parse_sgf(sgf)
    if not r.ok:
        return None
    mv = [(m.color, m.point) for m in r.game.moves]
    cand = [t for t, (c, p) in enumerate(mv) if c == color and p is not None]
    if not cand:
        return None
    rng = np.random.default_rng(zlib.crc32(key.encode()) ^ 20261114); want = set(rng.choice(cand, min(NPOS, len(cand)), replace=False).tolist())
    gs = P.GameState(19, dict(P.GameState.RULES_JAPANESE, whiteKomi=komi)); bins, globs = [], []
    opp = P.Board.WHITE if color == "b" else P.Board.BLACK
    for t, (c, p) in enumerate(mv):
        pla = P.Board.BLACK if c == "b" else P.Board.WHITE
        if gs.board.pla != pla:
            gs.board.pla = pla
        loc = P.Board.PASS_LOC if p is None else gs.board.loc(p[0], p[1])
        if p is not None and not gs.board.would_be_legal(pla, loc):
            break
        gs.play(pla, loc)
        if t in want:
            gs.board.pla = opp; b, g = gs.get_input_features(_F["f"])
            assert b.min() >= 0 and b.max() <= 1
            bins.append(np.packbits(b[0].astype(np.uint8).reshape(-1))); globs.append(g[0].astype(np.float16))
    if not bins:
        return None
    return np.stack(bins), np.stack(globs)


def prep():
    from src.common.parallel import parallel_map
    meta = pd.read_parquet(D / "games.parquet"); t0 = time.time()
    want = {}
    for i, (s, r) in enumerate(zip(meta["source"], meta["row"])):
        want.setdefault(s, {})[int(r)] = i
    sgf = [None] * len(meta)
    for s, rows in want.items():
        with open(ROOT / "training" / s, encoding="utf-8-sig", newline="") as fh:
            for j, raw in enumerate(csv.DictReader(fh), start=1):
                if j in rows:
                    sgf[rows[j]] = raw["sgf_content"]
    assert all(x is not None for x in sgf)
    komi = None
    if "--komi-hd" in sys.argv:                                              # step-253 K：依 v1.1 的 HD 設貼目（HD0 6.5、其他 0.5；官方 Q&A），棋步不變
        import re
        hd = [None] * len(meta)
        for s, rows in want.items():
            with open(ROOT / "training_v1.1" / s, encoding="utf-8-sig", newline="") as fh:
                for j, raw in enumerate(csv.DictReader(fh), start=1):
                    if j in rows:
                        hd[rows[j]] = int(re.search(r"HD\[(\d+)\]", raw["sgf_content"]).group(1))
        assert all(x is not None for x in hd)
        komi = [6.5 if h == 0 else 0.5 for h in hd]; print("komi-hd：0.5 局數", sum(k == 0.5 for k in komi), flush=True)
    WK = int(arg("--workers", "14"))
    CH = 20000
    for c0 in range(0, len(meta), CH):
        out = CACHE / f"cache_{c0 // CH:03d}.npz"
        if out.is_file():
            continue
        idx = range(c0, min(c0 + CH, len(meta)))
        args = [(sgf[i], meta["color"][i], f"{meta['source'][i]}:{meta['row'][i]}") + ((komi[i],) if komi else ()) for i in idx]
        res = parallel_map(featurize, args, workers=WK, chunksize=16)
        B, Gl, gi = [], [], []
        for i, r in zip(idx, res):
            if r:
                B.append(r[0]); Gl.append(r[1]); gi.append(np.full(len(r[0]), i, np.int32))
        np.savez(out, bins=np.concatenate(B), globs=np.concatenate(Gl), game=np.concatenate(gi)); print("快取", out.name, round(time.time() - t0), "秒", flush=True)


def load_cache():
    fs = sorted(CACHE.glob("cache_*.npz")); B, Gl, gi = [], [], []
    for f in fs:
        z = np.load(f); B.append(z["bins"]); Gl.append(z["globs"]); gi.append(z["game"])
    return np.concatenate(B), np.concatenate(Gl), np.concatenate(gi)


def _gradout():
    import hslpt as P

    class GradOut(P.ExtraOutputs):                                       # 原 ExtraOutputs.report 會 detach，微調主幹需保留梯度
        def report(self, name, value):
            self.available.append(name)
            if name in self.requested:
                self.returned[name] = value
    return GradOut


class HSLSE(nn.Module):
    def __init__(self, dev):
        super().__init__()
        import hslpt as P
        global GradOut
        GradOut = _gradout()
        self.P = P; self.body = P.load(dev); [q.requires_grad_(True) for q in self.body.parameters()]; self.head = nn.Sequential(nn.Linear(768, 256), nn.ReLU(), nn.Linear(256, 1)).to(dev)
        self.meta = {pl: torch.tensor(P.profile("1d").get_metadata_row(nextPlayer=pl, boardArea=361), dtype=torch.float32, device=dev) for pl in (P.Board.BLACK, P.Board.WHITE)}

    def forward(self, bins, globs, pla_black):
        meta = torch.where(pla_black[:, None], self.meta[self.P.Board.BLACK][None], self.meta[self.P.Board.WHITE][None])
        eo = GradOut(["trunkfinal"]); self.body(bins, globs, input_meta=meta, extra_outputs=eo); h = eo.returned["trunkfinal"].float()
        return self.head(torch.cat([h.mean((2, 3)), h.amax((2, 3))], 1))[:, 0]


def unpack(b, dev):
    return torch.from_numpy(np.unpackbits(b, axis=1)[:, :22 * 361].reshape(-1, 22, 19, 19).astype(np.float32)).to(dev)


def rank_loss(s):                                                    # s (G,10)，由弱到強
    return torch.stack([-(s[:, i] - torch.logsumexp(s[:, :i + 1], 1)) for i in range(1, LEVELS)], 1).mean()


def train():
    half = arg("--half", "all"); dev = "cuda"; t0 = time.time(); torch.manual_seed(1)
    meta = pd.read_parquet(D / "games.parquet"); bins, globs, game = load_cache()
    pos_of = {}
    for j, g in enumerate(game):
        pos_of.setdefault(int(g), []).append(j)
    sel = np.ones(len(meta), bool) if half == "all" else (meta["half"].to_numpy() == half)
    players = sorted(set(meta["player"][sel]) & set(meta["player"][[g for g in pos_of]]))
    rng0 = np.random.default_rng(20261114); devp = set(rng0.choice(players, len(players) // 10, replace=False).tolist())
    def index(ps):
        by = {lv: {} for lv in range(LEVELS)}
        for g in pos_of:
            p = meta["player"][g]
            if p in ps and sel[g]:
                by[int(meta["level"][g])].setdefault(p, []).append(g)
        return {lv: list(d.items()) for lv, d in by.items()}
    tr_idx = index(set(players) - devp); dv_idx = index(devp)
    def batch(ix, rng, groups):
        pos, plb = [], []
        for _ in range(groups):
            for lv in range(LEVELS):
                p, gl = ix[lv][rng.integers(len(ix[lv]))]; g = gl[rng.integers(len(gl))]; ps = pos_of[g]
                pick = rng.choice(ps, P_PER, replace=len(ps) < P_PER); pos.extend(pick.tolist()); plb.extend([meta["color"][g] == "w"] * P_PER)   # 落子後輪到對手：目標白→輪到黑
        pos = np.array(pos)
        return unpack(bins[pos], dev), torch.from_numpy(globs[pos].astype(np.float32)).to(dev), torch.tensor(plb, device=dev)
    model = HSLSE(dev)
    INIT, NAME = arg("--init", ""), arg("--name", half)                  # step-252：以其他模型（例：野狐排序模型）的權重為起點微調；--name 指定輸出 model_<name>.pt（預設＝舊行為）
    if INIT:
        assert not (CACHE / f"model_{NAME}.pt").exists(), f"model_{NAME}.pt 已存在，不覆寫"
        model.load_state_dict(torch.load(INIT, weights_only=False, map_location="cpu")["state"]); print(f"[{half}] 起點權重 {INIT} → model_{NAME}.pt", flush=True)
    model.body.eval()
    opt = torch.optim.AdamW([{"params": model.body.parameters(), "lr": 2e-5}, {"params": model.head.parameters(), "lr": 1e-3}], weight_decay=1e-4)
    vrng = np.random.default_rng(7); vb = [batch(dv_idx, vrng, G) for _ in range(12)]
    def dev_loss():
        model.head.eval(); tot = []
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for b in vb:
                tot.append(rank_loss(model(*b).float().view(G, LEVELS, P_PER).mean(2)).item())
        model.head.train(); return float(np.mean(tot))
    rng = np.random.default_rng(1000); best, bad, hist = dev_loss(), 0, []; best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}; hist.append((0, round(best, 4)))
    print(f"[{half}] 訓練玩家 {len(players) - len(devp)}、dev {len(devp)}、局面 {len(game)}；第 0 步 dev {best:.4f}", flush=True)
    for step in range(1, int(arg("--steps", "12000")) + 1):
        x = batch(tr_idx, rng, G)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = rank_loss(model(*x).float().view(G, LEVELS, P_PER).mean(2))
        warm = min(1.0, step / 500)
        for gp, base in zip(opt.param_groups, (2e-5, 1e-3)):
            gp["lr"] = base * warm
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        if step % 500 == 0:
            vl = dev_loss(); hist.append((step, round(vl, 4)))
            if vl < best - 1e-4:
                best, bad, best_state = vl, 0, {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
            print(f"[{half}] 第 {step} 步 訓練 {loss.item():.4f} dev {vl:.4f}（最佳 {best:.4f}）{round(time.time() - t0)} 秒", flush=True)
            if bad >= 6:
                break
    torch.save({"state": best_state, "hist": hist, "half": half, "best_dev": best, "init": INIT}, CACHE / f"model_{NAME}.pt"); print("完成", half, NAME, best, round(time.time() - t0), "秒", flush=True)


def score():
    name, who = arg("--model", "A"), arg("--who", "B"); dev = "cuda"
    meta = pd.read_parquet(D / "games.parquet"); bins, globs, game = load_cache()
    model = HSLSE(dev); model.load_state_dict(torch.load(CACHE / f"model_{name}.pt", weights_only=False)["state"]); model.eval()
    sel = np.ones(len(meta), bool) if who == "all" else (meta["half"].to_numpy() == who); js = np.flatnonzero(sel[game]); out = np.zeros(len(js), np.float32)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        for s0 in range(0, len(js), 4096):
            j = js[s0:s0 + 4096]; plb = torch.tensor((meta["color"].to_numpy()[game[j]] == "w"), device=dev)
            out[s0:s0 + 4096] = model(unpack(bins[j], dev), torch.from_numpy(globs[j].astype(np.float32)).to(dev), plb).float().cpu().numpy()
    df = pd.DataFrame({"game": game[js], "s": out}).groupby("game")["s"].agg(["mean", "std", "count"]).reset_index()
    df.to_parquet(CACHE / f"score_{name}_on_{who}.parquet", index=False); print("打分", name, "→", who, len(df), "局", flush=True)


def gate():
    """Train 前關：HSL-SE（A 模型打 B 半、B 模型打 A 半）vs 既有 OOF SE（step-19 同一分半），同一批 Train 題目（第 1＋2 批、≥5 局的玩家×執色池，每池 N∈{5,10,15,20} 各 1 題），
    玩家 5 折：每級×N 高斯（平均、變異數；類別等權先驗）→ expected_score → 十級等權官方分數；逐題配對差。通過：Δ ≥ +0.01 且 ≥4/5 折正。"""
    meta = pd.read_parquet(D / "games.parquet"); K = np.where(np.abs(np.arange(10)[:, None] - np.arange(10)[None]) == 0, 1.0, np.where(np.abs(np.arange(10)[:, None] - np.arange(10)[None]) == 1, math.exp(-1), 0.0))
    h = pd.concat([pd.read_parquet(CACHE / "score_A_on_B.parquet"), pd.read_parquet(CACHE / "score_B_on_A.parquet")]).set_index("game")["mean"]
    se = pd.concat([pd.read_parquet(ROOT / "exp/t2/analysis/oofse_20261106/train_byA.parquet"), pd.read_parquet(ROOT / "exp/t2/analysis/oofse_20261106/train_byB.parquet")])
    sek = {(a, int(b)): v for a, b, v in zip(se["k1"], se["k2"], se["se_mean"])}
    meta["hsl"] = [h.get(i, np.nan) for i in range(len(meta))]; meta["se"] = [sek.get((s, int(r)), np.nan) for s, r in zip(meta["source"], meta["row"])]
    m = meta.dropna(subset=["hsl", "se"]).reset_index(drop=True); rng = np.random.default_rng(20261116); qs = []
    for (p, c), g in m.groupby(["player", "color"]):
        ix = g.index.to_numpy()
        for n in (5, 10, 15, 20):
            if len(ix) >= n:
                q = rng.choice(ix, n, replace=False); qs.append((p, int(m["level"][q[0]]), n, m["hsl"][q].mean(), m["se"][q].mean(), m["half"][q[0]]))
    Q = pd.DataFrame(qs, columns=["player", "y", "n", "hsl", "se", "half"]); ups = Q["player"].unique(); pf = dict(zip(ups, np.random.default_rng(1).permutation(len(ups)) % 5)); fo = Q["player"].map(pf).to_numpy()
    y = Q["y"].to_numpy(); out = {}
    for col in ("hsl", "se"):
        o = np.zeros(len(Q))
        for f in range(5):
            tr, te = fo != f, fo == f; lp = np.zeros((te.sum(), 10))
            for n, hv in [(n, hv) for n in (5, 10, 15, 20) for hv in ("A", "B")]:          # 修正：A／B 兩個打分模型的分數尺度不同（SE 平均差約 19.5），高斯須在同一模型打分的半邊內擬合與套用
                hm = Q["half"].to_numpy() == hv; a = tr & hm & (Q["n"].to_numpy() == n); b = te & hm & (Q["n"].to_numpy() == n)
                mu = np.array([Q[col][a & (y == k)].mean() for k in range(10)]); var = np.mean([Q[col][a & (y == k)].var() for k in range(10)])
                x = Q[col].to_numpy()[b]; lp[b[te]] = -(x[:, None] - mu[None]) ** 2 / (2 * var)
            p = np.exp(lp - lp.max(1, keepdims=True)); p /= p.sum(1, keepdims=True); pr = (p @ K).argmax(1); yt = y[te]
            o[te] = np.where(pr == yt, 1.0, np.where(np.abs(pr - yt) == 1, math.exp(-1), 0.0))
        out[col] = o
    d = out["hsl"] - out["se"]; sc = lambda v, s: float(np.mean([v[s & (y == k)].mean() for k in range(10)]))
    allm = np.ones(len(y), bool); folds = [sc(d, fo == f) for f in range(5)]
    res = {"n_questions": int(len(Q)), "n_players": int(len(ups)), "score_hsl": round(sc(out["hsl"], allm), 4), "score_se": round(sc(out["se"], allm), 4), "delta": round(sc(d, allm), 4),
           "folds": [round(x, 4) for x in folds], "corr_game": round(float(np.corrcoef(m["hsl"], m["se"])[0, 1]), 4)}
    res["pass"] = bool(res["delta"] >= 0.01 and sum(x > 0 for x in folds) >= 4)
    (CACHE / "gate.json").write_text(json.dumps(res, ensure_ascii=False, indent=1)); print(json.dumps(res, ensure_ascii=False), flush=True)


def prep_eval():
    """評估局（Calibration、Validation 分區全部棋局，以及官方測試題各局）特徵快取；鍵＝(source,row) 或 (question_id,k)，不含題目分組與答案。"""
    from src.common.parallel import parallel_map
    from tools.dataset_audit import load_partition, read_partition_games, resolve_inputs
    files = resolve_inputs(["training"]); items = []
    for part in ("calibration", "validation"):
        _, wanted, _ = load_partition(Path("data/splits/r2"), task="r2", data_kind="real", partition=part, files=files)
        recs, sgf = read_partition_games(files, wanted, game_key=False)
        items += [(part, r["source"], int(r["row"]), sgf[r["source"], int(r["row"])], r["color"].strip().lower()) for r in recs]
    rows = list(csv.DictReader(open("/mnt/aicup/test_20261104/q/questions.csv", encoding="utf-8")))
    items += [("test", r["question_id"], k, r[f"sgf_{k}"], r[f"color_{k}"].strip().lower()) for r in rows for k in range(1, int(r["num_games"]) + 1)]
    pd.DataFrame([(a, b, c, e) for a, b, c, _, e in items], columns=["part", "k1", "k2", "color"]).to_parquet(CACHE / "eval_games.parquet", index=False)
    t0 = time.time(); CH = 20000
    for c0 in range(0, len(items), CH):
        out = CACHE / f"evalcache_{c0 // CH:03d}.npz"
        if out.is_file():
            continue
        idx = range(c0, min(c0 + CH, len(items)))
        res = parallel_map(featurize, [(items[i][3], items[i][4], f"{items[i][1]}:{items[i][2]}") for i in idx], workers=14, chunksize=16)
        B, Gl, gi = [], [], []
        for i, r in zip(idx, res):
            if r:
                B.append(r[0]); Gl.append(r[1]); gi.append(np.full(len(r[0]), i, np.int32))
        np.savez(out, bins=np.concatenate(B), globs=np.concatenate(Gl), game=np.concatenate(gi)); print("評估快取", out.name, round(time.time() - t0), "秒", flush=True)


def score_eval():
    dev = "cuda"; meta = pd.read_parquet(CACHE / "eval_games.parquet"); fs = sorted(CACHE.glob("evalcache_*.npz"))
    model = HSLSE(dev); model.load_state_dict(torch.load(CACHE / "model_all.pt", weights_only=False)["state"]); model.eval(); col = meta["color"].to_numpy(); rows = []
    for f in fs:
        z = np.load(f); bins, globs, game = z["bins"], z["globs"], z["game"]; out = np.zeros(len(game), np.float32)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for s0 in range(0, len(game), 4096):
                j = slice(s0, s0 + 4096); plb = torch.tensor(col[game[j]] == "w", device=dev)
                out[j] = model(unpack(bins[j], dev), torch.from_numpy(globs[j].astype(np.float32)).to(dev), plb).float().cpu().numpy()
        rows.append(pd.DataFrame({"game": game, "s": out}))
    df = pd.concat(rows).groupby("game")["s"].agg(["mean", "std", "count"]).reset_index()
    df = df.merge(meta.reset_index().rename(columns={"index": "game"}), on="game"); df.to_parquet(CACHE / "eval_scores_all.parquet", index=False); print("評估局打分", len(df), flush=True)


def score_eval_half():
    """step-199：評估局快取以半邊模型 A、B 各打一次分（與 Train 端 OOF 打分一致；選用哪個模型由筆電依雜湊規則決定）→ eval_scores_A.parquet、eval_scores_B.parquet。"""
    dev = "cuda"; meta = pd.read_parquet(CACHE / "eval_games.parquet"); fs = sorted(CACHE.glob("evalcache_*.npz")); col = meta["color"].to_numpy()
    for name in ("A", "B"):
        model = HSLSE(dev); model.load_state_dict(torch.load(CACHE / f"model_{name}.pt", weights_only=False)["state"]); model.eval(); rows = []
        for f in fs:
            z = np.load(f); bins, globs, game = z["bins"], z["globs"], z["game"]; out = np.zeros(len(game), np.float32)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                for s0 in range(0, len(game), 4096):
                    j = slice(s0, s0 + 4096); plb = torch.tensor(col[game[j]] == "w", device=dev)
                    out[j] = model(unpack(bins[j], dev), torch.from_numpy(globs[j].astype(np.float32)).to(dev), plb).float().cpu().numpy()
            rows.append(pd.DataFrame({"game": game, "s": out}))
        df = pd.concat(rows).groupby("game")["s"].agg(["mean", "std", "count"]).reset_index()
        df = df.merge(meta.reset_index().rename(columns={"index": "game"}), on="game"); df.to_parquet(CACHE / f"eval_scores_{name}.parquet", index=False); print("評估局打分", name, len(df), flush=True)


if __name__ == "__main__":
    {"prep": prep, "train": train, "score": score, "gate": gate, "prep_eval": prep_eval, "score_eval": score_eval, "score_eval_half": score_eval_half}[sys.argv[1]]()
