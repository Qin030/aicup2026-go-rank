"""R2-11/step-19（ACT-c180fb6ca0344e40、細節 ACT-6464bc6bda4345e7）：以另一半的 SE 模型替棋局打分數（out-of-fold），每局輸出目標玩家各手分數的平均、標準差、手數。
part：train（Train 抽樣第 1＋2 批）、calibration（Calibration 全部棋局）、test（官方測試題）。歸到 A 的由 SE_B 打分、歸到 B 的由 SE_A 打分。
用法（H200 repo 根目錄）：python exp/t2/analysis/oofse_20261106/score.py <模型半：A|B> <part> [--device cuda] [--tag s2]
--tag：模型 Run 的種子標記（預設 s1；s1 的輸出檔名不加後綴，其他標記輸出 {part}_by{半}_{tag}.parquet）。"""
import csv, hashlib, json, math, sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path.cwd()))
from src.t2_strength import r2_00_baseline as B, r2_04_decode as D
from tools.dataset_audit import file_sha256, load_partition, read_partition_games, resolve_inputs
csv.field_size_limit(1 << 30)
HALF, PART = sys.argv[1], sys.argv[2]
assert HALF in ("A", "B") and PART in ("train", "calibration", "validation", "test")          # step-193：加 validation（同 calibration 的玩家雜湊奇偶分半；只輸出逐局分數，不含題目對應）
OTHER = "B" if HALF == "A" else "A"            # 這個模型替「另一半」打分
TAG = sys.argv[sys.argv.index("--tag") + 1] if "--tag" in sys.argv else "s1"
OUT = Path("exp/t2/analysis/oofse_20261106") / (f"{PART}_by{HALF}.parquet" if TAG == "s1" else f"{PART}_by{HALF}_{TAG}.parquet")
SEED = 20261106
h = lambda s: hashlib.sha256(f"{SEED}|{s}".encode()).hexdigest()


def train_half():
    """r2_04_se player_fraction 規則：每級依 sha256(seed|player) 排序，前 ceil(n/2)＝A。"""
    split = Path("data/splits/r2")
    files = resolve_inputs(["training"])
    _, wanted, _ = load_partition(split, task="r2", data_kind="real", partition="train", files=files)
    by = {}
    for (s, r), a in wanted.items():
        by.setdefault(a["rank"], set()).add(a["player_id"])
    half = {}
    for rk, ps in by.items():
        order = sorted(ps, key=h)
        cut = math.ceil(len(order) * 0.5)
        half.update({p: ("A" if i < cut else "B") for i, p in enumerate(order)})
    return half, files, wanted


def main():
    split_manifest = json.loads(Path("data/splits/r2/split_manifest.json").read_text(encoding="utf-8"))
    dev = B.resolve_device(sys.argv[sys.argv.index("--device") + 1] if "--device" in sys.argv else "cuda")
    run = Path(f"exp/t2/runs/RUN-R2-04-oof-{HALF}-{TAG}")
    ck = run / "models" / run.name / "last.ckpt"
    model, info, _ = D.load_model({"run": str(run), "checkpoint": "last", "sha256": file_sha256(ck)}, split_manifest, dev)
    if PART == "train":
        half, files, wanted = train_half()
        keys = []
        for d in ("own", "own2"):
            t = pd.read_parquet(f"exp/t2/analysis/hsl_train_20261104/{d}/games.parquet", columns=["source", "row", "player_id", "color"])
            keys += [(s, int(r), p, c) for s, r, p, c in zip(t["source"], t["row"], t["player_id"], t["color"]) if half[p] == OTHER]
        _, sgf = read_partition_games(files, {(s, r): wanted[s, r] for s, r, _, _ in keys}, game_key=False)
        items = [((s, r), sgf[s, r], c) for s, r, _, c in keys]
    elif PART in ("calibration", "validation"):
        files = resolve_inputs(["training"])
        _, wanted, _ = load_partition(Path("data/splits/r2"), task="r2", data_kind="real", partition=PART, files=files)
        sel = {k: v for k, v in wanted.items() if ("A" if int(h(v["player_id"]), 16) % 2 == 0 else "B") == OTHER}
        recs, sgf = read_partition_games(files, sel, game_key=False)
        items = [((r["source"], int(r["row"])), sgf[r["source"], int(r["row"])], r["color"]) for r in recs]
    else:
        rows = list(csv.DictReader(open("/mnt/aicup/test_20261104/q/questions.csv", encoding="utf-8")))
        items = [((r["question_id"], k), r[f"sgf_{k}"], r[f"color_{k}"]) for r in rows
                 if ("A" if int(h(r["question_id"]), 16) % 2 == 0 else "B") == OTHER for k in range(1, int(r["num_games"]) + 1)]
    print(json.dumps({"half": HALF, "part": PART, "games": len(items)}), flush=True)
    bs = D.board_scores(model, B.GameTexts([s for _, s, _ in items]), [c for _, _, c in items], device=dev, precision=info["precision"], workers=15,
                        games_per_batch=16, batch_boards=2048, tta=8, features=tuple(info["input_features"]))
    rows_out = []
    for i, (k, _, c) in enumerate(items):
        v = bs.game(i)
        rows_out.append({"k1": str(k[0]), "k2": int(k[1]), "color": c.strip().lower(), "n": int(len(v)),
                         "se_mean": float(np.mean(v)) if len(v) else np.nan, "se_std": float(np.std(v)) if len(v) else np.nan})
    pd.DataFrame(rows_out).to_parquet(OUT, index=False)
    print("ok", len(rows_out), "模型", info.get("sha256", "")[:12], flush=True)


if __name__ == "__main__":
    main()
