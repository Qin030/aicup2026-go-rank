"""官方 MiniZero strength-estimator（使用自訂特徵）打分（H200；只用特徵，不讀標籤；dev 選 checkpoint 時讀 Train 等級）。
devsel --half A|B --dir <訓練目錄>：用該半邊 dev 玩家局（make_sgf 的 dev_games.npy，未進訓練檔）對每個 checkpoint（weight_iter_<步>.pt）算每局平均分數，
  取「局分數與等級的 Spearman」最高者 → <訓練目錄>/devsel.json。
score --half A|B --dir <訓練目錄> [--step k]：以選定（或指定）checkpoint 打另一半全部局（目標方每一手落子前局面、TTA 1；score_own.sgf）與對手方（score_opp.sgf）
  → /mnt/aicup/mzse/score_MZO_<半>_on_<另一半>[_opp].parquet（game、mean）與 emb_MZO_<半>_on_<另一半>[_opp].npz（每局 score 頭隱藏層平均 H、局面分數標準差 sd、局面數 n）。
score_eval --half A|B --dir <訓練目錄> --model <checkpoint .pkl> --tag <標記>：替評估 6,000 題＋測試 800 題的所有棋局（eval_own.sgf、eval_opp.sgf）打分
  → /mnt/aicup/mzse/eval/evalscore_MZO_<tag>.parquet（row、own、opp 與各自的 _sd、_n）。
讀 /mnt/aicup/repo/exp/t2/analysis/hslse_20261114/games.parquet（程式庫在 H200 上的路徑，換機器時請修改）。
用法（H200，SE 根目錄＝/root/sebuild/se 或含 build/go/strength_py 的目錄）：python score_mzo.py devsel|score|score_eval …"""
import importlib, json, os, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch
SE = Path(os.environ.get("SE_ROOT", "/root/sebuild/se")); sys.path.insert(0, str(SE)); os.chdir(SE)
py = importlib.import_module("build.go.strength_py")
A = lambda k, d=None: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d
NB = int(os.environ.get("R2_MZO_NBIN", "24"))                                          # go.cpp getFeatures 的棋盤層數（本程式庫的修改版為 24）；其後為整盤常數層
MZO = Path(os.environ.get("R2_MZO_DIR", "/mnt/aicup/mzo")); CFGP = os.environ.get("R2_CFG_PREFIX", "r2_go"); OUT = Path("/mnt/aicup/mzse"); NAME = A("--name", "MZO"); HALF = A("--half", "A"); TD = Path(A("--dir")); OTHER = "B" if HALF == "A" else "A"
assert py.load_config_file(str(SE / f"cfg/{CFGP}_{HALF}.cfg")); C = py.get_nn_num_input_channels(); dev = "cuda"


def lines(name):
    return open(MZO / name).read().splitlines()


_W = {}
def _winit(cfg):                                                                        # 特徵子程序：各自載入 strength_py（C++ 重播、單執行緒）
    sys.path.insert(0, str(SE)); os.chdir(SE); _W["py"] = importlib.import_module("build.go.strength_py"); assert _W["py"].load_config_file(cfg)


def _feat(line):                                                                       # 回傳壓縮特徵：0～NB−1 層為 0／1（packbits）、NB 層起為整盤常數（取一點）
    f, pos = _W["py"].get_game_features(line, 0); n = len(pos)
    _W["k"] = _W.get("k", 0) + 1
    if _W["k"] <= 20 and n:                                                            # 每個子程序前 20 局檢查層數設定：前 NB 層須為 0／1 的棋盤層、其後須為整盤常數，NB 設錯時直接報錯
        assert np.isin(f[:, :NB], (0.0, 1.0)).all(), f"棋盤層（前 {NB} 層）不是 0／1"
        assert (f[:, NB:].max((2, 3)) == f[:, NB:].min((2, 3))).all(), f"第 {NB} 層起不是整盤常數：R2_MZO_NBIN 設錯"
    return np.packbits(f[:, :NB].reshape(n, -1) > 0.5, axis=1), f[:, NB:, 0, 0].astype(np.float32), n


_P = {}
def _pool(workers=int(A("--workers", "6"))):                                           # 在 CUDA 初始化前 fork 特徵子程序
    from multiprocessing import get_context
    if "p" not in _P:
        _P["p"] = get_context("fork").Pool(workers, initializer=_winit, initargs=(str(SE / f"cfg/{CFGP}_{HALF}.cfg"),))
    return _P["p"]


def load_net(pkl):                                                                   # 由 .pkl（state dict）建 Python 版網路（TorchScript 子模組無法逐層呼叫）
    from strength.trainer.create_network import create_network
    net = create_network(py.get_game_name(), py.get_nn_num_input_channels(), py.get_nn_input_channel_height(), py.get_nn_input_channel_width(), py.get_nn_num_hidden_channels(),
                         py.get_nn_hidden_channel_height(), py.get_nn_hidden_channel_width(), py.get_nn_num_blocks(), py.get_nn_action_size(), py.get_nn_num_value_hidden_channels(),
                         py.get_nn_discrete_value_size(), py.get_nn_rank_size(), py.get_nn_type_name())
    net.load_state_dict(torch.load(str(pkl), map_location="cpu", weights_only=False)["network"]); return net.to(dev).eval()


def fwd_emb(m, x):                                                                   # 題目層聯合頭用：同一前向取得局面分數與 score 頭隱藏層（fc1＋ReLU，256 維）
    h = torch.relu(m.bn(m.conv(x)))
    for blk in m.residual_blocks:
        h = blk(h)
    sh = m.score; z = torch.relu(sh.bn(sh.conv(h))).flatten(1); hid = torch.relu(sh.fc1(z)); return sh.fc2(hid).view(-1), hid


def game_scores_multi(models, L, idx, bs=4096, emb=None):
    """每局目標方全部局面的平均分數；同一批特徵同時送進多個模型（devsel 用）。特徵以多程序計算、壓縮傳回。"""
    out = {k: np.full(len(idx), np.nan) for k in models}; Bb, Bc, own = [], [], []
    def flush():
        bits = torch.from_numpy(np.concatenate(Bb)).to(dev); const = torch.from_numpy(np.concatenate(Bc)).to(dev); n = len(const)
        sh = torch.tensor([128, 64, 32, 16, 8, 4, 2, 1], dtype=torch.uint8, device=dev)
        b = ((bits[:, :, None] & sh) > 0).view(n, -1)[:, :NB * 361].view(n, NB, 19, 19).float()
        x = torch.cat([b, const[:, :, None, None].expand(-1, -1, 19, 19)], 1); assert x.shape[1] == C, f"輸入層數 {x.shape[1]} ≠ 網路 {C}"
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            for k, m in models.items():
                if emb is None:
                    sc = m(x)["score"].float().view(-1).cpu().numpy()
                else:
                    sct, hid = fwd_emb(m, x); sc = sct.float().cpu().numpy(); hid = hid.float().cpu().numpy()
                o = 0
                for kk, nn_ in own:
                    out[k][kk] = sc[o:o + nn_].mean()
                    if emb is not None:
                        emb["H"][kk] = hid[o:o + nn_].mean(0); emb["sd"][kk] = sc[o:o + nn_].std(); emb["n"][kk] = nn_
                    o += nn_
        Bb.clear(); Bc.clear(); own.clear()
    tot = 0
    for k, (bits, const, n) in enumerate(_pool().imap(_feat, (L[i] for i in idx), chunksize=16)):
        if n == 0:
            continue
        Bb.append(bits); Bc.append(const); own.append((k, n)); tot += n
        if tot >= bs:
            flush(); tot = 0
    if Bb:
        flush()
    return out


def game_scores(model, L, idx, bs=4096, emb=None):
    return game_scores_multi({0: model}, L, idx, bs, emb)[0]


def ckpts():
    return sorted(((int(p.stem.split("_")[-1]), p) for p in (TD / "model").glob("weight_iter_*.pt") if int(p.stem.split("_")[-1]) > 0))


def devsel():
    meta = pd.read_parquet("/mnt/aicup/repo/exp/t2/analysis/hslse_20261114/games.parquet"); dg = np.load(MZO / "dev_games.npy"); dg = dg[meta["half"].to_numpy()[dg] == HALF]
    lev = meta["level"].to_numpy()[dg].astype(float); L = lines("score_own.sgf"); res = {}; t0 = time.time(); _pool()
    models = {st: torch.jit.load(str(p), map_location=dev).eval() for st, p in ckpts()}; S = game_scores_multi(models, L, dg)   # 特徵只算一次、所有 checkpoint 同批打分
    for st in models:
        s = S[st]; ok = np.isfinite(s); rho = float(pd.Series(s[ok]).rank().corr(pd.Series(lev[ok]).rank())); res[st] = {"spearman": rho, "games": int(ok.sum())}; print(HALF, st, res[st], flush=True)
    print("devsel 秒數", round(time.time() - t0), flush=True)
    best = max(res, key=lambda k: res[k]["spearman"]); (TD / "devsel.json").write_text(json.dumps({"best_step": best, "by_step": res}, indent=1)); print("選定", best, flush=True)


def score():
    _pool(); st = int(A("--step", "0")) or json.loads((TD / "devsel.json").read_text())["best_step"]; m = load_net(TD / f"model/weight_iter_{st}.pkl")
    meta = pd.read_parquet("/mnt/aicup/repo/exp/t2/analysis/hslse_20261114/games.parquet"); idx = np.flatnonzero(meta["half"].to_numpy() == OTHER)
    for sfx, f in (("", "score_own.sgf"), ("_opp", "score_opp.sgf")):
        t0 = time.time(); E = {"H": np.zeros((len(idx), 256), np.float32), "sd": np.zeros(len(idx), np.float32), "n": np.zeros(len(idx), np.int32)}
        s = game_scores(m, lines(f), idx, emb=E); assert np.isfinite(s).all(), "有局沒有分數"
        np.savez(OUT / f"emb_{NAME}_{HALF}_on_{OTHER}{sfx}.npz", game=idx, H=E["H"].astype(np.float16), sd=E["sd"], n=E["n"], step=st)   # 每局 score 頭隱藏層平均（256）、局面分數 SD、局面數
        p = OUT / f"score_{NAME}_{HALF}_on_{OTHER}{sfx}.parquet"; pd.DataFrame({"game": idx, "mean": s}).to_parquet(p.with_suffix(".tmp.parquet"), index=False); p.with_suffix(".tmp.parquet").rename(p)
        print("完成", p.name, "步", st, round(time.time() - t0), "秒", flush=True)
    (OUT / f"done_{NAME}_{HALF}").touch()


def score_eval():                                                                      # 評估集 108,680 列（eval_own.sgf／eval_opp.sgf）→ /mnt/aicup/mzse/eval/evalscore_MZO_<tag>.parquet（row、own、opp）
    _pool(); mp = Path(A("--model")); tag = A("--tag"); m = load_net(mp.with_suffix(".pkl")); res = {}
    for col, f in (("own", "eval_own.sgf"), ("opp", "eval_opp.sgf")):
        L = lines(f); t0 = time.time(); E = {"H": np.zeros((len(L), 256), np.float32), "sd": np.zeros(len(L), np.float32), "n": np.zeros(len(L), np.int32)}
        s = game_scores(m, L, np.arange(len(L)), emb=E); assert np.isfinite(s).all(), f"{f} 有列沒有分數"; res[col] = s; res[col + "_sd"] = E["sd"]; res[col + "_n"] = E["n"]; print("完成", f, round(time.time() - t0), "秒", flush=True)
    p = OUT / "eval" / f"evalscore_MZO_{tag}.parquet"; pd.DataFrame({"row": np.arange(len(res["own"])), **res}).to_parquet(p.with_suffix(".tmp.parquet"), index=False)   # 另存局面分數 SD 與局面數（題目層頭的輸入）
    p.with_suffix(".tmp.parquet").rename(p); (OUT / f"done_evalscore_MZO_{tag}").touch(); print("完成", p, flush=True)


if __name__ == "__main__":
    {"devsel": devsel, "score": score, "score_eval": score_eval}[sys.argv[1]]()
