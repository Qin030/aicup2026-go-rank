"""HumanSL 判級模型改用 Train（事前登錄見 R2 activity，R2-11/step-09）：Train 抽樣棋局的自己或對手全部手的 9 個 profile 平均 log 機率。
抽樣：每級依種子 20261104 取 300 位玩家，每人每種執色最多 20 局（依種子取）。每 2,000 局一個分塊，可接續。
用法（容器 repo 根目錄）：python exp/t2/analysis/hsl_train_20261104/extract.py own|opponent [批次 1|2|3|4] [--config 設定檔 --tag 後綴]
（--config／--tag：R2-11/step-66 補 profile，例如 R2-11-extract-all-p3.yaml＋p3 → 輸出 own_p3、own2_p3；預設行為不變）
批次（R2-11/step-16 起）：1＝每級第 1～300 位玩家、2＝第 301～600 位（兩者各取每種執色依種子前 20 局）；
3＝每級第 601 位以後的全部玩家（前 20 局）；4＝第 1～600 位玩家的第 21～40 局；
（R2-11/step-220 起）5＝第 1～600 位玩家的第 41 局以後、6＝第 601 位以後玩家的第 21 局以後（合起來＝其餘全部 Train 局）。"""
import hashlib, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path.cwd()))
from src.t2_strength import r2_11_humansl as H
from tools.dataset_audit import load_partition, read_partition_games, resolve_inputs

SIDE = sys.argv[1]
_pos = [a for i, a in enumerate(sys.argv[1:], 1) if not a.startswith("--") and sys.argv[i - 1] not in ("--config", "--tag")]
BATCH = int(_pos[1]) if len(_pos) > 1 else 1
CFG = sys.argv[sys.argv.index("--config") + 1] if "--config" in sys.argv else "configs/experiments/R2-11-extract-all.yaml"
TAG = sys.argv[sys.argv.index("--tag") + 1] if "--tag" in sys.argv else ""
assert BATCH in (1, 2, 3, 4, 5, 6)
P_SLICE = {1: (0, 300), 2: (300, 600), 3: (600, None), 4: (0, 600), 5: (0, 600), 6: (600, None)}[BATCH]
G_SLICE = {4: (20, 40), 5: (40, None), 6: (20, None)}.get(BATCH, (0, 20))
assert SIDE in ("own", "opponent")
OUT = Path("exp/t2/analysis/hsl_train_20261104") / (SIDE + ("" if BATCH == 1 else str(BATCH)) + (f"_{TAG}" if TAG else ""))
OUT.mkdir(parents=True, exist_ok=True)
SEED, PLAYERS, PER_COLOR = 20261104, 300, 20
run = H.load_config(Path(CFG))
PROFILES = list(run["profiles"])
kg = dict(run["katago"], dir="/mnt/aicup/katago")
for name in ("binary", "model"):
    p = Path(kg["dir"]) / kg[name]
    assert H.file_sha256(p) == kg[f"{name}_sha256"], p
    kg[name] = str(p)
files = resolve_inputs([run["input"]])
_, wanted, _ = load_partition(Path(run["split_dir"]), task="r2", data_kind=run["data_kind"], partition="train", files=files)


def h(*parts):
    return hashlib.sha256("|".join(map(str, (SEED,) + parts)).encode()).hexdigest()


by_rank = {}
for (src, row), a in wanted.items():
    by_rank.setdefault(a["rank"], set()).add(a["player_id"])
chosen = {p for rk, ps in by_rank.items() for p in sorted(ps, key=lambda q: h("p", q))[P_SLICE[0]:P_SLICE[1]]}
records, sgf = read_partition_games(files, {k: v for k, v in wanted.items() if v["player_id"] in chosen}, game_key=False)
pick = {}
for r in records:
    pick.setdefault((r["player_id"], r["color"].strip().lower()), []).append(r)
records = sorted((r for rs in pick.values() for r in sorted(rs, key=lambda x: h("g", x["source"], x["row"]))[G_SLICE[0]:G_SLICE[1]]), key=lambda r: (r["source"], r["row"]))
games = [{"sgf": sgf[(r["source"], r["row"])], "color": r["color"], "key": f"{r['source']}|{r['row']}",
          "out": {"source": r["source"], "row": int(r["row"]), "game_id": r["game_id"], "player_id": r["player_id"], "rank": r["rank"], "color": r["color"].strip().lower()}}
         for r in records]
if SIDE == "opponent":
    games = H.opponent_games(games)
print(json.dumps({"players": len(chosen), "games": len(games)}), flush=True)
shards = OUT / "shards"
shards.mkdir(exist_ok=True)
(OUT / "analysis.cfg").write_text(H.analysis_config(kg, OUT / "katago_logs"), encoding="utf-8")
engine = H.Engine([kg["binary"], "analysis", "-config", str(OUT / "analysis.cfg"), "-model", kg["model"]], OUT / "katago_stderr.log", kg["max_inflight_queries"])
n_chunks = (len(games) + run["chunk_games"] - 1) // run["chunk_games"]
t0, done = time.time(), 0
try:
    for c in range(n_chunks):
        path = shards / f"part-{c:05d}.parquet"
        if path.is_file():
            continue
        df = H.extract_chunk(engine, games[c * run["chunk_games"]:(c + 1) * run["chunk_games"]], profiles=PROFILES, run=run)
        tmp = path.with_suffix(".tmp")
        df.to_parquet(tmp, index=False)
        tmp.replace(path)
        done += int(df["n"].sum()) * len(PROFILES)
        print(json.dumps({"chunk": c + 1, "of": n_chunks, "evals_per_s": round(done / (time.time() - t0), 1)}), flush=True)
finally:
    engine.close()
out = pd.concat([pd.read_parquet(shards / f"part-{c:05d}.parquet") for c in range(n_chunks)], ignore_index=True)
assert len(out) == len(games)
out.to_parquet(OUT / "games.parquet", index=False)
print("ok", len(out), int((out["n"] > 0).sum()), flush=True)
