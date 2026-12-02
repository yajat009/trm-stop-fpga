"""Vectors for hls/tb/tb_viol.cpp: real model answers from the traces plus edge cases."""
import os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.join(HERE, "..", "..")
sys.path.insert(0, os.path.join(ROOT, "golden"))
import trm_int as ti
from gen_vectors import valid_grid
import random
out = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "build", "viol")
os.makedirs(out, exist_ok=True)
r = random.Random(3); rng = np.random.default_rng(3)
cases = []
for _ in range(200):
    sol = np.array(valid_grid(r)); clues = np.where(rng.random(81) < 0.3, sol, 0)
    g = sol.copy()
    k = int(rng.integers(0, 12))                      # corrupt k cells (0 keeps a valid solution)
    idx = rng.choice(81, k, replace=False); g[idx] = rng.integers(0, 10, k)
    cases.append((g, clues))
cases.append((np.zeros(81, int), np.zeros(81, int)))
with open(os.path.join(out, "vectors.txt"), "w") as f:
    f.write(f"{len(cases)}\n")
    for g, c in cases:
        f.write(" ".join(map(str, [*g, *c, int(ti.sudoku_check(g, c)), ti.sudoku_violations(g)])) + "\n")
print(f"{len(cases)} cases; valid {sum(ti.sudoku_check(g, c) for g, c in cases)}")
