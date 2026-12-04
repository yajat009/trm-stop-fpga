"""LS2 for k = 4: all 65,536 functions, their NPN classes (numpy, all 768
transforms), and reference netlist sizes from ls.synth (heuristic; optimal
sizes need percy/ABC). Writes results/logicsyn/k4.npz. Claude, 2026-12-04."""
import itertools
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ls  # noqa: E402

k = 4
R = 1 << k
t0 = time.time()
bits = ((np.arange(1 << R)[:, None] >> np.arange(R)[None, :]) & 1).astype(np.uint8)  # [65536, 16]
w = (1 << np.arange(R)).astype(np.int64)
canon = np.full(1 << R, 1 << R, dtype=np.int64)
for perm in itertools.permutations(range(k)):
    for neg in range(1 << k):
        idx = []
        for r in range(R):
            x = 0
            for i in range(k):
                if ((r >> i) & 1) ^ ((neg >> i) & 1):
                    x |= 1 << perm[i]
            idx.append(x)
        g = bits[:, idx] @ w
        canon = np.minimum(canon, np.minimum(g, (1 << R) - 1 - g))
classes, cls_id = np.unique(canon, return_inverse=True)
print(f"{len(classes)} NPN classes ({time.time() - t0:.1f} s)")
sizes = np.zeros(1 << R, dtype=np.int16)
t1 = time.time()
for tt in range(1 << R):
    sizes[tt] = len(ls.synth(tt, k)[0])
print(f"synth all functions: {time.time() - t1:.1f} s; reference size mean {sizes.mean():.2f}, max {sizes.max()}, "
      f"95th pct {np.percentile(sizes, 95):.0f}")
cs = np.array([sizes[c] for c in classes])
print("per NPN class representative: size histogram", np.bincount(cs))
os.makedirs("results/logicsyn", exist_ok=True)
np.savez_compressed("results/logicsyn/k4.npz", canon=canon, classes=classes, cls_id=cls_id, sizes=sizes)
