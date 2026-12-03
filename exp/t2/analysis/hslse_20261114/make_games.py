"""R2-04/step-194 前置（筆電；只含 Train）：b3 Train 棋局清單＋A／B 分半（同 oofse_20261106/score.py::train_half：每級依 sha256(20261106|player_id) 排序前 ceil(n/2)＝A）→ games.parquet。"""
import hashlib, math, sys
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path.cwd()))
from src.t2_strength import r2_11_trainfit as T
from tools.dataset_audit import load_partition, resolve_inputs
h = lambda s: hashlib.sha256(f"20261106|{s}".encode()).hexdigest()
files = resolve_inputs(["training"]); _, wanted, _ = load_partition(Path("data/splits/r2"), task="r2", data_kind="real", partition="train", files=files)
by = {}
for (s, r), a in wanted.items():
    by.setdefault(a["rank"], set()).add(a["player_id"])
half = {}
for rk, ps in by.items():
    order = sorted(ps, key=h); cut = math.ceil(len(order) * 0.5); half.update({p: ("A" if i < cut else "B") for i, p in enumerate(order)})
tf, _ = T.load_config(Path("configs/experiments/R2-11-trainfit-b3.yaml")); tr = T._train_tables(tf)
g = pd.DataFrame({"source": tr["source"].astype(str), "row": tr["row"].astype(int), "color": tr["color_o"].str.strip().str.lower(), "player": tr["player_id_o"].astype(str),
                  "level": [T.RANK_TO_ID[x] for x in tr["rank_o"]]})
g["half"] = g["player"].map(half); assert g["half"].notna().all()
g.to_parquet("exp/t2/analysis/hslse_20261114/games.parquet", index=False); print(len(g), g["half"].value_counts().to_dict(), g["level"].value_counts().sort_index().to_dict())
