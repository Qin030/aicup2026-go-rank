"""R2-11/step-30：KataGo HumanSL（b18c384nbt-humanv0.ckpt，APR-20261107-06）的 PyTorch 推論工具。
用 KataGo v1.18.2 的 python/（exp/t2/katago/src-v1.18.2/python）建盤面特徵與 SGF metadata；
profile 與 C++ 的 SGFMetadata::makeBasicRankProfile 相同（來源可換：KGS／TYGEM／FOX…）。"""
import datetime, sys
from pathlib import Path
import numpy as np, torch
KG = Path(__file__).resolve().parents[2] / "katago"
sys.path.insert(0, str(KG / "src-v1.18.2" / "python"))
from katago.train.load_model import load_model                       # noqa: E402
from katago.game.gamestate import GameState                          # noqa: E402
from katago.game.features import Features                            # noqa: E402
from katago.game.sgfmetadata import SGFMetadata                      # noqa: E402
from katago.game.board import Board                                  # noqa: E402
from katago.train.model_pytorch import ExtraOutputs                  # noqa: E402
CKPT = KG / "ckpt" / "b18c384nbt-humanv0.ckpt"
CKPT_SHA256 = "84b23476b56a73a775a0f09bad7d1c5c435690adb343aa851e80bf198c0c8b27"
INV = {f"{d}d": 10 - d for d in range(1, 10)} | {f"{k}k": 9 + k for k in range(1, 21)}
SOURCES = {"kgs": SGFMetadata.SOURCE_KGS, "tygem": SGFMetadata.SOURCE_TYGEM, "fox": SGFMetadata.SOURCE_FOX, "ogs": SGFMetadata.SOURCE_OGS}


def profile(rank_b: str, rank_w: str | None = None, source: str = "kgs") -> SGFMetadata:
    """C++ makeBasicRankProfile（preAZ=False）：兩方皆為人、對局等級未知、讀秒 1200＋30×5、日期 2020-03-01。"""
    return SGFMetadata(inverseBRank=INV[rank_b], inverseWRank=INV[rank_w or rank_b], bIsHuman=True, wIsHuman=True,
                       gameRatednessIsUnknown=True, tcIsUnknown=False, tcIsByoYomi=True, mainTimeSeconds=1200.0,
                       periodTimeSeconds=30.0, byoYomiPeriods=5, gameDate=datetime.date(2020, 3, 1), source=SOURCES[source])


def load(device: str):
    model, swa, _ = load_model(str(CKPT), use_swa=False, device=device, pos_len=19, verbose=False)
    model.eval()
    return model


def features(model) -> Features:
    return Features(model.config, 19)


def positions(moves, color: str, feats: Features, komi: float = 6.5, turns=None):
    """moves：[(color 'b'/'w', (x, y) or None)]（SGF 座標：x 由左、y 由上）。回傳目標執色每手落子前的
    (bin_input, global_input, 下一手的 policy 索引, 下一手玩家)；pass 不計。``turns``：只取這些手序（0 起算，
    同 r2_11_humansl.game_queries 的查詢手數）；None＝全部。第二個回傳值：整局都合法。"""
    rules = dict(GameState.RULES_JAPANESE, whiteKomi=komi)
    gs = GameState(19, rules)
    out = []
    for t, (c, pt) in enumerate(moves):
        pla = Board.BLACK if c == "b" else Board.WHITE
        if c == color and pt is not None and (turns is None or t in turns):
            if gs.board.pla != pla:                 # 官方棋譜偶有連下：照 KataGo GTP 的作法設定輪到誰
                gs.board.pla = pla
            b, g = gs.get_input_features(feats)
            out.append((b[0], g[0], pt[1] * 19 + pt[0], pla))
        loc = Board.PASS_LOC if pt is None else gs.board.loc(pt[0], pt[1])
        if pt is not None and not gs.board.would_be_legal(pla, loc):
            return out, False
        gs.play(pla, loc)
    return out, True


def policies(model, pos, metas, device, batch=256):
    """pos：positions() 的輸出；metas：SGFMetadata 清單。回傳 (len(metas), len(pos)) 的實際落子 log 機率。"""
    out = np.zeros((len(metas), len(pos)))
    if not pos:
        return out
    bins = torch.tensor(np.stack([p[0] for p in pos]), dtype=torch.float32, device=device)
    globs = torch.tensor(np.stack([p[1] for p in pos]), dtype=torch.float32, device=device)
    idx = torch.tensor([p[2] for p in pos], device=device)
    plas = [p[3] for p in pos]
    occupied = (bins[:, 1] + bins[:, 2]).reshape(len(pos), 361) > 0       # 特徵第 1、2 層＝輪到者、對方的子
    with torch.no_grad():
        for mi, m in enumerate(metas):
            meta = torch.tensor(np.stack([m.get_metadata_row(nextPlayer=pl, boardArea=361) for pl in plas]), dtype=torch.float32, device=device)
            for s in range(0, len(pos), batch):
                o = model.postprocess_output(model(bins[s:s + batch], globs[s:s + batch], input_meta=meta[s:s + batch]))
                logits = o[0][0][:, 0, :].float()                                 # 主輸出頭的 policy 0（人類走子）
                logits[:, :361] = logits[:, :361].masked_fill(occupied[s:s + batch], float("-inf"))   # 同 C++：有子的點不合法
                lp = torch.log_softmax(logits, dim=1).gather(1, idx[s:s + batch, None])[:, 0]
                out[mi, s:s + batch] = np.maximum(lp.cpu().numpy(), np.log(1e-6))
    return out
