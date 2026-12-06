"""分支一題目層分類器的 Train 題目：oppset_20261114/train_oof.py（--tag C297Q --qseed 202611197010 --dump-q）留出的 81,272 題，
外層玩家 5 折＝pid_20261110/player_fold。提供：
  qg、qn、qf：每題的局索引（hslse_20261114/games.parquet 列號）、局數、外層折（pulled/qgames_SETC297Q_s1.npz）；
  y、qpl：每題的等級與玩家（pulled/oof_SETC297Q_s1_lp.npz）；
  SM：官方分數表；MT：mzse_20261120/tl_h200.py 的 official／fit_core／fit_bias；train_ok()：build_ok.py 的 Train 題遮罩。
由 mzse_20261120/qhead_deploy5h.py 載入。"""
import importlib.util, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path.cwd()))
A_ = Path("exp/t2/analysis"); OUT = A_ / "tsf_20261119"; PUL = OUT / "pulled"


def load(n, p):
    s = importlib.util.spec_from_file_location(n, p); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


TL = load("tl", A_ / "mzse_20261120/tl_h200.py"); MT = TL.MT
SM = np.array([[1.0 if i == j else (np.exp(-1) if abs(i - j) == 1 else 0.0) for j in range(10)] for i in range(10)])
Q = np.load(PUL / "qgames_SETC297Q_s1.npz"); qg, qn, qf = Q["q_games"], Q["q_n"], Q["q_fold"]
C0 = np.load(PUL / "oof_SETC297Q_s1_lp.npz"); y = C0["pool_level"][C0["q_pool"]].astype(int); qpl = C0["pool_player"][C0["q_pool"]]


def train_ok():
    ok = np.load(OUT / "train_ok.npy"); assert ok.shape == (len(y),) and ok.dtype == bool
    return ok
