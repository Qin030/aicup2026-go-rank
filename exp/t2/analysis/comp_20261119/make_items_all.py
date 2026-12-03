"""b3 版 Set Transformer 的輸出封裝成合併程式的項目：comp_20261119/item_SETSEOOEPALL.npz →
pool_20261108/items_m/SETSEOOEPALL.npz（kind add、l 6,000×10）與 items/SETSEOOEPALL_test.npz（l 800×10、qids＝exp/t2/test_20261104/q/questions.csv 列序）。
用法（repo 根目錄）：python exp/t2/analysis/comp_20261119/make_items_all.py"""
import csv
from pathlib import Path
import numpy as np
A = "exp/t2/analysis"; P = Path(f"{A}/pool_20261108")
csv.field_size_limit(1 << 30)
qids = np.array([r["question_id"] for r in csv.DictReader(open("exp/t2/test_20261104/q/questions.csv", encoding="utf-8", newline=""))])
c = np.load(f"{A}/comp_20261119/item_SETSEOOEPALL.npz"); assert c["l"].shape == (6000, 10) and c["l_test"].shape == (800, 10) and len(qids) == 800
(P / "items_m").mkdir(parents=True, exist_ok=True); (P / "items").mkdir(parents=True, exist_ok=True)
np.savez_compressed(P / "items_m/SETSEOOEPALL.npz", kind="add", l=c["l"]); np.savez_compressed(P / "items/SETSEOOEPALL_test.npz", l=c["l_test"], qids=qids); print("完成")
