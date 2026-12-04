"""Vectors for hls/tb/tb_aig.cpp: valid netlists (from ls.synth, k = 4..6, G = 24)
and corrupted ones, with the expected checker result from ls.check."""
import os, random, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ls  # noqa: E402
out = sys.argv[1] if len(sys.argv) > 1 else "build/aig_vec"
os.makedirs(out, exist_ok=True)
r = random.Random(0); G = 24; lines = []
while len(lines) < 600:
    k = r.choice((4, 5, 6))
    t = r.getrandbits(1 << k)
    if k == 6:  # random 6-input functions are too big; use a small random AIG's function
        gates = []
        for j in range(r.randint(1, 12)):
            n = k + 1 + j
            gates.append((r.randrange(n), r.getrandbits(1), r.randrange(n), r.getrandbits(1)))
        t = ls.simulate((gates, (k + len(gates), 0)), k)
    net = ls.synth(t, k)
    if len(net[0]) > G:
        continue
    gates = list(net[0]) + [(0, 0, 0, 0)] * (G - len(net[0]))
    o = net[1]
    if r.random() < 0.5:  # corrupt one literal
        j = r.randrange(G)
        a, ca, b, cb = gates[j]
        gates[j] = (a, ca ^ 1, b, cb) if r.random() < 0.5 else (r.randrange(k + 1 + j), ca, b, cb)
    exp = int(ls.check((gates, o), t, k))
    lits = [2 * a + ca for a, ca, _, _ in gates for _ in (0,)]
    lits = []
    for a, ca, b, cb in gates:
        lits += [2 * a + ca, 2 * b + cb]
    lits.append(2 * o[0] + o[1])
    lines.append(f"{k} {t:x} {exp} " + " ".join(map(str, lits)))
open(os.path.join(out, "vectors.txt"), "w").write("\n".join(lines) + "\n")
print(len(lines), "vectors,", sum(int(l.split()[2]) for l in lines), "valid")
