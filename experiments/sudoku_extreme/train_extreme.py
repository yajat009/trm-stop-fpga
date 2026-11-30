"""Train the hardware-shaped TRM on Sudoku-Extreme (closes report gap 2).

Experiment code written by Claude on 2026-11-30, like train_proxy.py. The
model is the same as the stand-in model: D = 256, 2 mlp_t layers, T = 3,
n = 6, 16 deep-supervision rounds, halting head on position 0. It exports
weights in the FloatTRM format, so golden/stop_rules.py and the int8
golden model use them unchanged.

What is different from train_proxy.py:

* Data: the Sudoku-Extreme training split (sapientinc/sudoku-extreme,
  3.8M hard puzzles) instead of easy generated puzzles. The published TRM
  uses only 1,000 training puzzles with augmentation. We use the full split
  because we have about one GPU-day, not the paper's budget.
* Augmentation: digit relabelling, transpose, band/stack and row/column
  permutations (each keeps a valid Sudoku).
* ACT-style batches (as in the TRM code): each batch slot keeps its y, z
  state between optimizer steps. A slot gets a new puzzle when it reaches
  16 rounds or when the halting head says stop (q > 0, with 10% random
  exploration of a minimum round count).
* bf16 autocast, EMA of the weights (decay 0.999). The exported weights are
  the EMA weights.

    python train_extreme.py --data /pub/$USER/trm/data --hours 20 --out runs/extreme
"""
from __future__ import annotations

import argparse
import copy
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "delta_feasibility"))
from train_proxy import TRM, VOCAB, D  # noqa: E402

N_SUP = 16


def load_csv(path, limit=None):
    """Return (puzzles, solutions, ratings) as uint8 arrays of digits 0..9."""
    qs, ans, rat = [], [], []
    with open(path) as f:
        next(f)
        for i, line in enumerate(f):
            if limit and i >= limit:
                break
            _, q, a, r = line.strip().split(",")
            qs.append(q.replace(".", "0")); ans.append(a); rat.append(int(r))
    to = lambda s: np.frombuffer("".join(s).encode(), np.uint8).reshape(-1, 81) - ord("0")  # noqa: E731
    return to(qs), to(ans), np.array(rat)


def augment(rng, q, a):
    """Apply one random validity-preserving transform per puzzle (numpy, batch)."""
    n = q.shape[0]
    out_q, out_a = np.empty_like(q), np.empty_like(a)
    for i in range(n):
        perm = np.concatenate([[0], rng.permutation(9) + 1])          # relabel digits, keep blank
        bands = rng.permutation(3); stacks = rng.permutation(3)
        rows = np.concatenate([b * 3 + rng.permutation(3) for b in bands])
        cols = np.concatenate([s * 3 + rng.permutation(3) for s in stacks])
        gq, ga = q[i].reshape(9, 9), a[i].reshape(9, 9)
        if rng.random() < 0.5:
            gq, ga = gq.T, ga.T
        gq, ga = gq[rows][:, cols], ga[rows][:, cols]
        out_q[i], out_a[i] = perm[gq.reshape(-1)], perm[ga.reshape(-1)]
    return out_q, out_a


@torch.no_grad()
def evaluate(model, dev, q, a):
    """Exact-puzzle accuracy after each of the 16 rounds (no early stop)."""
    accs = np.zeros(N_SUP)
    for s in range(0, len(q), 512):
        xt = torch.from_numpy(q[s:s + 512].astype(np.int64) + 1).to(dev)
        yt = torch.from_numpy(a[s:s + 512].astype(np.int64) + 1).to(dev)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            x = model.embed_x(xt)
            y, z = model.init_yz(len(xt))
            for r in range(N_SUP):
                y, z = model.round(x, y, z, grad=False)
                lg, _ = model.heads(y)
                accs[r] += (lg.argmax(-1) == yt).all(-1).sum().item()
    return accs / len(q)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--hours", type=float, default=20)
    ap.add_argument("--batch", type=int, default=384)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--wd", type=float, default=0.1)
    ap.add_argument("--warmup", type=int, default=2000)
    ap.add_argument("--ema", type=float, default=0.999)
    ap.add_argument("--eval_every_min", type=float, default=30)
    ap.add_argument("--n_eval", type=int, default=2000)
    ap.add_argument("--train_limit", type=int, default=None)
    ap.add_argument("--init", default=None, help="optional weights.npz to start from")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    rng = np.random.default_rng(0)
    torch.backends.cuda.matmul.allow_tf32 = True

    tq, ta, _ = load_csv(os.path.join(a.data, "train.csv"), a.train_limit)
    eq, ea, _ = load_csv(os.path.join(a.data, "test.csv"))
    pick = np.random.default_rng(123).choice(len(eq), a.n_eval, replace=False)
    eq, ea = eq[pick], ea[pick]
    print(f"train {len(tq)} puzzles, eval {len(eq)} test puzzles, device {dev}", flush=True)

    model = TRM()
    if a.init:
        w = np.load(a.init)
        with torch.no_grad():
            for k, p in model.named_parameters():
                src = k.replace("layers.", "l")
                p.copy_(torch.from_numpy(np.asarray(w[src])))
    model = model.to(dev)
    ema = copy.deepcopy(model).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd, betas=(0.9, 0.95))
    log = open(os.path.join(a.out, "train_log.txt"), "a")

    def say(msg):
        print(msg, flush=True); log.write(msg + "\n"); log.flush()

    B = a.batch
    order = rng.permutation(len(tq)); cursor = 0

    def fetch(n):
        nonlocal cursor, order
        if cursor + n > len(order):
            order = rng.permutation(len(tq)); cursor = 0
        idx = order[cursor:cursor + n]; cursor += n
        q, s = augment(rng, tq[idx], ta[idx])
        return torch.from_numpy(q.astype(np.int64) + 1).to(dev), torch.from_numpy(s.astype(np.int64) + 1).to(dev)

    xt, yt = fetch(B)
    with torch.no_grad():
        y, z = model.init_yz(B)
        y, z = y.contiguous(), z.contiguous()
    steps = torch.zeros(B, dtype=torch.long, device=dev)
    min_halt = torch.full((B,), N_SUP, dtype=torch.long, device=dev)

    t0 = last_eval = time.time(); it = 0; solved = 0; finished = 0
    run_loss = run_acc = 0.0
    while time.time() - t0 < a.hours * 3600:
        lr = a.lr * min(1.0, (it + 1) / a.warmup)
        for g in opt.param_groups:
            g["lr"] = lr
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            x = model.embed_x(xt)
            y, z = model.round(x, y, z)
            lg, q = model.heads(y)
            correct = (lg.argmax(-1) == yt).all(-1).float()
            loss = F.cross_entropy(lg.float().reshape(-1, VOCAB), yt.reshape(-1)) + \
                0.5 * F.binary_cross_entropy_with_logits(q.float(), correct)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        with torch.no_grad():
            for pe, pm in zip(ema.parameters(), model.parameters()):
                pe.lerp_(pm, 1 - a.ema)
        it += 1
        run_loss = 0.99 * run_loss + 0.01 * loss.item()
        run_acc = 0.99 * run_acc + 0.01 * correct.mean().item()

        # ACT bookkeeping: halt slots, refill with new puzzles
        with torch.no_grad():
            y, z = y.detach().float(), z.detach().float()
            steps += 1
            halt = (steps >= N_SUP) | ((q.float() > 0) & (steps >= min_halt))
            n = int(halt.sum())
            if n:
                solved += int(correct[halt].sum()); finished += n
                nx, ny = fetch(n)
                xt[halt], yt[halt] = nx, ny
                y0, z0 = model.init_yz(n)
                y[halt], z[halt] = y0, z0
                steps[halt] = 0
                explore = torch.rand(n, device=dev) < 0.1
                mh = torch.where(explore, torch.randint(2, N_SUP + 1, (n,), device=dev),
                                 torch.ones(n, dtype=torch.long, device=dev))
                min_halt[halt] = mh

        if it % 200 == 0:
            el = (time.time() - t0) / 60
            say(f"{el:7.1f} min it {it} lr {lr:.1e} loss {run_loss:.4f} round-acc {run_acc:.3f} "
                f"halted-solved {solved}/{finished}")
            solved = finished = 0
        if time.time() - last_eval > a.eval_every_min * 60:
            acc = evaluate(ema, dev, eq, ea)
            say("  eval (EMA, test subset) exact acc by round: " + " ".join(f"{v:.3f}" for v in acc))
            np.savez(os.path.join(a.out, "weights.npz"), **ema.export())
            np.savez(os.path.join(a.out, f"weights_{int((time.time() - t0) / 3600)}h.npz"), **ema.export())
            last_eval = time.time()
    np.savez(os.path.join(a.out, "weights.npz"), **ema.export())
    acc = evaluate(ema, dev, eq, ea)
    say("final eval (EMA) exact acc by round: " + " ".join(f"{v:.3f}" for v in acc))


if __name__ == "__main__":
    main()
