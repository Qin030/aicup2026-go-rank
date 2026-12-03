"""R2-11/step-108（ACT-eb0a17c2f6154e3b）：多個編碼器嵌入各自單位化後串接、除以 √k，寫成新 tag 的 emb／temb（float16）。
用法：python exp/t2/analysis/pid_20261113/mkens.py Ens3 E Etac Ebig"""
import sys
from pathlib import Path
import numpy as np
SRC = Path("exp/t2/analysis/pid_20261110")


def main():
    out, tags = sys.argv[1], sys.argv[2:]
    for pre in ("emb", "temb"):
        for side in ("tgt", "opp"):
            srcs = [np.load(SRC / f"{pre}_{t}_{side}.npy", mmap_mode="r") for t in tags]
            n = len(srcs[0]); assert all(len(s) == n for s in srcs)
            res = np.lib.format.open_memmap(SRC / f"{pre}_{out}_{side}.npy", mode="w+", dtype=np.float16, shape=(n, sum(s.shape[1] for s in srcs)))
            for a in range(0, n, 100000):
                parts = []
                for s in srcs:
                    x = s[a:a + 100000].astype(np.float32); parts.append(x / np.linalg.norm(x, axis=1, keepdims=True).clip(1e-9))
                res[a:a + 100000] = (np.concatenate(parts, 1) / np.sqrt(len(srcs))).astype(np.float16)
            res.flush(); del res; print(pre, side, n, flush=True)


if __name__ == "__main__":
    main()
