"""分支一題目層分類器的 Train 題目：oppset_train／train_oof.py（--tag C297Q --qseed 202611197010 --dump-q）留出的 81,272 題，
外層玩家 5 折＝pid_20261110/player_fold。提供：
  qg、qn、qf：每題的局索引（hslse_20261114/games.parquet 列號）、局數、外層折（pulled/qgames_SETC297Q_s1.npz）；
  y、qpl、qcol、h1：題目池的等級、玩家、執色、題內讓先局比例（pulled/oof_SETC297Q_s1_lp.npz）；BIN：h1 分箱；G＝[1, h1, h1×執白]；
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
C0 = np.load(PUL / "oof_SETC297Q_s1_lp.npz"); y = C0["pool_level"][C0["q_pool"]].astype(int); qpl = C0["pool_player"][C0["q_pool"]]; qcol = C0["pool_color"][C0["q_pool"]].astype(int)
h1 = C0["q_h1"].astype(float); BIN = np.digitize(h1, [1e-12, 0.2 + 1e-12, 0.5 + 1e-12]); G = np.stack([np.ones(len(y)), h1, h1 * (qcol == 1)], 1)


def train_ok():
    ok = np.load(OUT / "train_ok.npy"); assert ok.shape == (len(y),) and ok.dtype == bool
    return ok
