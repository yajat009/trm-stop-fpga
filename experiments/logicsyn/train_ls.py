"""LS3: train a TRM (same shape as the Sudoku engine: D = 256, 2 mlp_t layers,
L = 16 + 81, 3 x 6 recursion, 16 rounds) to write an AIG for a truth table;
LS4 traces with NPN racing copies. Claude, 2026-12-04.

    python experiments/logicsyn/train_ls.py train --data results/logicsyn/data_k4 --hours 1 --out runs/ls_k4
    python experiments/logicsyn/train_ls.py trace --data results/logicsyn/data_k4 --weights runs/ls_k4/weights.npz \
        --copies 16 --seed 0 --out results/logicsyn/traces_k4_seed0.npz
"""
import argparse
import copy
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "nqueens"))
import data_ls  # noqa: E402
import ls  # noqa: E402
import train_nq as tn  # noqa: E402

N_SUP = 16
VIN, VOUT = 4, 64


def make_model(cells=81):
    tn.VIN, tn.VOUT = VIN, VOUT
    return tn.TRM(cells)


def cmd_train(a):
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0); rng = np.random.default_rng(0)
    tr = np.load(os.path.join(a.data, "train.npz")); te = np.load(os.path.join(a.data, "test.npz"))
    k, G = int(tr["k"]), int(tr["G"])
    tq, ta = tr["x"], tr["y"]
    eq, ea, ett = te["x"][:a.n_eval], te["y"][:a.n_eval], te["tt"][:a.n_eval]
    model = make_model().to(dev); ema = copy.deepcopy(model).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd, betas=(0.9, 0.95))
    log = open(os.path.join(a.out, "train_log.txt"), "a")

    def say(m):
        print(m, flush=True); log.write(m + "\n"); log.flush()
    say(f"k = {k}, G = {G}, train {len(tq)}, eval {len(eq)} (unseen NPN classes), device {dev}")
    B = a.batch; order = rng.permutation(len(tq)); cur = 0

    def fetch(n):
        nonlocal cur, order
        if cur + n > len(order):
            order = rng.permutation(len(tq)); cur = 0
        idx = order[cur:cur + n]; cur += n
        return (torch.from_numpy(tq[idx].astype(np.int64)).to(dev), torch.from_numpy(ta[idx].astype(np.int64)).to(dev))

    @torch.no_grad()
    def evaluate(m):
        same = np.zeros(N_SUP); valid = np.zeros(N_SUP)
        for s0 in range(0, len(eq), 512):
            xt = torch.from_numpy(eq[s0:s0 + 512].astype(np.int64)).to(dev)
            yt = torch.from_numpy(ea[s0:s0 + 512].astype(np.int64)).to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                x = m.embed_x(xt); y, z = m.init_yz(len(xt))
                for r in range(N_SUP):
                    y, z = m.round(x, y, z, grad=False)
                    lg, _ = m.heads(y)
                    pr = lg.argmax(-1)
                    same[r] += (pr == yt).all(-1).sum().item()
                    pc = pr.cpu().numpy()
                    valid[r] += sum(ls.check(data_ls.decode(pc[i], k, G), int(ett[s0 + i]), k) for i in range(len(pc)))
        return same / len(eq), valid / len(eq)

    xt, yt = fetch(B)
    with torch.no_grad():
        y, z = model.init_yz(B)
    steps = torch.zeros(B, dtype=torch.long, device=dev)
    t0 = last = time.time(); it = 0; run_loss = run_acc = 0.0
    while time.time() - t0 < a.hours * 3600:
        lr = a.lr * min(1.0, (it + 1) / a.warmup)
        for g_ in opt.param_groups:
            g_["lr"] = lr
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            x = model.embed_x(xt)
            y, z = model.round(x, y, z)
            lg, q = model.heads(y)
            correct = (lg.argmax(-1) == yt).all(-1).float()
            loss = F.cross_entropy(lg.float().reshape(-1, VOUT), yt.reshape(-1)) + \
                0.5 * F.binary_cross_entropy_with_logits(q.float(), correct)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
        with torch.no_grad():
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.lerp_(pm, 1 - a.ema)
        it += 1
        run_loss = 0.99 * run_loss + 0.01 * loss.item(); run_acc = 0.99 * run_acc + 0.01 * correct.mean().item()
        with torch.no_grad():  # deep supervision: carry y, z; restart a sample after N_SUP rounds or halt
            y, z = y.detach().float(), z.detach().float()
            steps += 1
            halt = (steps >= N_SUP) | (q.float() > 0)
            n = int(halt.sum())
            if n:
                nx, ny = fetch(n); xt[halt], yt[halt] = nx, ny
                y0, z0 = model.init_yz(n); y[halt], z[halt] = y0, z0
                steps[halt] = 0
        if it % 200 == 0:
            say(f"{(time.time() - t0) / 60:7.1f} min it {it} lr {lr:.1e} loss {run_loss:.4f} exact-match {run_acc:.3f}")
        if time.time() - last > a.eval_every_min * 60:
            s, v = evaluate(ema)
            say("  eval (EMA) same-as-reference by round: " + " ".join(f"{t:.3f}" for t in s))
            say("  eval (EMA) VALID netlist by round:     " + " ".join(f"{t:.3f}" for t in v))
            np.savez(os.path.join(a.out, "weights.npz"), **ema.export()); last = time.time()
    np.savez(os.path.join(a.out, "weights.npz"), **ema.export())
    s, v = evaluate(ema)
    say("final same-as-reference by round: " + " ".join(f"{t:.3f}" for t in s))
    say("final VALID netlist by round:     " + " ".join(f"{t:.3f}" for t in v))


@torch.no_grad()
def cmd_trace(a):
    """Copy 0 = the test function; copies 1.. = random NPN transforms of it.
    Per round: valid (checker), size (used gates), q. Validity of a copy's netlist
    for the transformed function equals validity of the mapped-back netlist."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    te = np.load(os.path.join(a.data, "test.npz"))
    k, G = int(te["k"]), int(te["G"])
    tts = [int(t) for t in te["tt"]]
    N, K = len(tts), a.copies
    rng = np.random.default_rng([a.seed, 11])
    tf = list(ls.npn_transforms(k))
    X, TT = [], []
    for t in tts:
        for c in range(K):
            p, ng, on = tf[0] if c == 0 else tf[rng.integers(len(tf))]
            if c == 0:
                p, ng, on = tuple(range(k)), 0, 0
            g = ls.npn_apply_tt(t, k, p, ng, on)
            x, _ = data_ls.encode(g, ([], (0, 0)), k, G)
            X.append(x); TT.append(g)
    X = np.array(X)
    model = make_model(); model.load(np.load(a.weights)); model = model.to(dev).eval()
    valid = np.zeros((N * K, N_SUP), bool); size = np.zeros((N * K, N_SUP), np.int16); q = np.zeros((N * K, N_SUP), np.float32)
    t0 = time.time()
    for s0 in range(0, N * K, a.batch):
        xt = torch.from_numpy(X[s0:s0 + a.batch].astype(np.int64)).to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            x = model.embed_x(xt); y, z = model.init_yz(len(xt))
            for r in range(N_SUP):
                y, z = model.round(x, y, z, grad=False)
                lg, qh = model.heads(y)
                pc = lg.argmax(-1).cpu().numpy(); q[s0:s0 + len(pc), r] = qh.float().cpu().numpy()
                for i in range(len(pc)):
                    net = data_ls.decode(pc[i], k, G)
                    ok = ls.check(net, TT[s0 + i], k)
                    valid[s0 + i, r] = ok
                    size[s0 + i, r] = ls.used_gates(net, k) if ok else -1
        print(f"[{time.time() - t0:6.0f}s] {min(s0 + a.batch, N * K)}/{N * K}", flush=True)
    np.savez_compressed(a.out, valid=valid.reshape(N, K, N_SUP), size=size.reshape(N, K, N_SUP),
                        q=q.reshape(N, K, N_SUP), ref_size=te["size"], tt=te["tt"], seed=a.seed, k=k, G=G)
    print("copy-0 valid by round:", " ".join(f"{v:.3f}" for v in valid.reshape(N, K, N_SUP)[:, 0].mean(0)))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train"); t.add_argument("--data", required=True); t.add_argument("--hours", type=float, default=1)
    t.add_argument("--batch", type=int, default=384); t.add_argument("--lr", type=float, default=2e-4)
    t.add_argument("--wd", type=float, default=0.1); t.add_argument("--warmup", type=int, default=1000)
    t.add_argument("--ema", type=float, default=0.999); t.add_argument("--eval_every_min", type=float, default=15)
    t.add_argument("--n_eval", type=int, default=600); t.add_argument("--out", required=True)
    r = sub.add_parser("trace"); r.add_argument("--data", required=True); r.add_argument("--weights", required=True)
    r.add_argument("--copies", type=int, default=16); r.add_argument("--seed", type=int, default=0)
    r.add_argument("--batch", type=int, default=1024); r.add_argument("--out", required=True)
    a = ap.parse_args()
    {"train": cmd_train, "trace": cmd_trace}[a.cmd](a)


if __name__ == "__main__":
    main()
