"""Train a TRM on N-Queens completion and record per-round traces (N3).

Claude, 2026-12-03. Same architecture and training recipe as
experiments/sudoku_extreme/train_extreme.py (D = 256, 2 mlp_t layers, T = 3,
n = 6, 16 rounds, halting head on prefix position 0, ACT-style batches,
EMA), with the sequence length and vocabularies set by the board size.
Input tokens: 0 = unknown cell, 1 = given queen. Output tokens: 0 = empty,
1 = queen. Training augmentation: a random D4 symmetry per puzzle.

    python train_nq.py gen  --n 12 --train 300000 --test 1200 --out data/nq12
    python train_nq.py train --data data/nq12 --hours 3 --out runs/nq12
    python train_nq.py trace --data data/nq12 --weights runs/nq12/weights.npz --copies 8 --seed 0 --out traces_nq12_seed0.npz
"""
from __future__ import annotations

import argparse
import copy
import math
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import nq  # noqa: E402

D, PUZ, TOK_HID, CH_HID, N_LAYERS, N_SUP = 256, 16, 512, 768, 2, 16
VIN, VOUT = 2, 2


def rms(v, dim):
    return v * torch.rsqrt(torch.mean(v * v, dim=dim, keepdim=True) + 1e-6)


class TRM(torch.nn.Module):
    def __init__(self, cells):
        super().__init__()
        P = torch.nn.Parameter
        self.L = L = cells + PUZ

        def lin(o, i):
            w = torch.empty(o, i)
            torch.nn.init.trunc_normal_(w, std=1 / math.sqrt(i), a=-2 / math.sqrt(i), b=2 / math.sqrt(i))
            return P(w)

        self.embed = P(torch.randn(VIN, D))
        self.puz = P(torch.randn(PUZ, D))
        self.y_init = P(torch.randn(D))
        self.z_init = P(torch.randn(D))
        self.lm = lin(VOUT, D)
        self.q_w = P(torch.zeros(D))
        self.q_b = P(torch.tensor(-5.0))
        self.layers = torch.nn.ModuleList()
        for _ in range(N_LAYERS):
            m = torch.nn.Module()
            m.tok_g, m.tok_u, m.tok_d = lin(TOK_HID, L), lin(TOK_HID, L), lin(L, TOK_HID)
            m.ch_g, m.ch_u, m.ch_d = lin(CH_HID, D), lin(CH_HID, D), lin(D, CH_HID)
            self.layers.append(m)

    @staticmethod
    def swiglu(x, g, u, d):
        return (F.silu(x @ g.T) * (x @ u.T)) @ d.T

    def net(self, h, inj):
        h = h + inj
        for m in self.layers:
            t = self.swiglu(h.transpose(1, 2), m.tok_g, m.tok_u, m.tok_d).transpose(1, 2)
            h = rms(h + t, dim=1)
            h = rms(h + self.swiglu(h, m.ch_g, m.ch_u, m.ch_d), dim=2)
        return h

    def embed_x(self, tok):
        B = tok.shape[0]
        return torch.cat([self.puz.expand(B, PUZ, D), self.embed[tok]], dim=1)

    def init_yz(self, B):
        return self.y_init.expand(B, self.L, D).clone(), self.z_init.expand(B, self.L, D).clone()

    def rec(self, x, y, z, n):
        for _ in range(n):
            z = self.net(z, y + x)
        return self.net(y, z), z

    def round(self, x, y, z, T=3, n=6, grad=True):
        with torch.no_grad():
            for _ in range(T - 1):
                y, z = self.rec(x, y, z, n)
        with torch.set_grad_enabled(grad):
            y, z = self.rec(x, y, z, n)
        return y, z

    def heads(self, y):
        return y[:, PUZ:] @ self.lm.T, y[:, 0] @ self.q_w + self.q_b

    def export(self):
        g = lambda t: t.detach().cpu().numpy().astype(np.float32)  # noqa: E731
        out = {k: g(getattr(self, k)) for k in ("embed", "puz", "y_init", "z_init", "lm", "q_w", "q_b")}
        for i, m in enumerate(self.layers):
            for k in ("tok_g", "tok_u", "tok_d", "ch_g", "ch_u", "ch_d"):
                out[f"l{i}.{k}"] = g(getattr(m, k))
        return out

    def load(self, w):
        with torch.no_grad():
            for k, p in self.named_parameters():
                p.copy_(torch.from_numpy(np.asarray(w[k.replace("layers.", "l")])))


# ---------------------------------------------------------------- data

def _gen(args):
    n, seed, count = args
    rng = np.random.default_rng(seed)
    P = np.zeros((count, n * n), np.uint8); S = np.zeros((count, n * n), np.uint8)
    for i in range(count):
        P[i], S[i] = nq.make_puzzle(n, rng)
    return P, S


def cmd_gen(a):
    os.makedirs(a.out, exist_ok=True)
    for name, total, base in (("train", a.train, 1000), ("test", a.test, 9_000_000)):
        chunk = 2000
        jobs = [(a.n, base + j, min(chunk, total - j * chunk)) for j in range((total + chunk - 1) // chunk)]
        with Pool(a.workers) as pool:
            parts = pool.map(_gen, jobs)
        P = np.concatenate([p for p, _ in parts]); S = np.concatenate([s for _, s in parts])
        np.savez_compressed(os.path.join(a.out, f"{name}.npz"), puz=P, sol=S, n=a.n)
        print(name, P.shape, "givens mean", P.sum(1).mean())
    tr = np.load(os.path.join(a.out, "train.npz")); te = np.load(os.path.join(a.out, "test.npz"))
    # Overlap diagnostics: identical puzzles, and test solutions seen as training solutions
    # under any D4 symmetry.
    trp = {p.tobytes() for p in tr["puz"]}
    trs = set()
    for s in tr["sol"]:
        for k in range(8):
            trs.add(s[nq.d4(k, a.n)].tobytes())
    print("test puzzles also in train:", sum(p.tobytes() in trp for p in te["puz"]),
          "| test solutions seen in train (up to symmetry):", sum(s.tobytes() in trs for s in te["sol"]), "of", len(te["sol"]))


# ---------------------------------------------------------------- train

def cmd_train(a):
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0); rng = np.random.default_rng(0)
    torch.backends.cuda.matmul.allow_tf32 = True
    tr = np.load(os.path.join(a.data, "train.npz")); te = np.load(os.path.join(a.data, "test.npz"))
    n = int(tr["n"]); cells = n * n
    tq, ta = tr["puz"], tr["sol"]
    eq, ea = te["puz"][200:200 + a.n_eval], te["sol"][200:200 + a.n_eval]   # test part (first 200 = val)
    syms = np.stack([nq.d4(k, n) for k in range(8)])
    model = TRM(cells).to(dev); ema = copy.deepcopy(model).eval()
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd, betas=(0.9, 0.95))
    log = open(os.path.join(a.out, "train_log.txt"), "a")

    def say(m):
        print(m, flush=True); log.write(m + "\n"); log.flush()

    say(f"N = {n}, train {len(tq)}, eval {len(eq)}, device {dev}")
    B = a.batch; order = rng.permutation(len(tq)); cur = 0

    def fetch(k):
        nonlocal cur, order
        if cur + k > len(order):
            order = rng.permutation(len(tq)); cur = 0
        idx = order[cur:cur + k]; cur += k
        src = syms[rng.integers(0, 8, k)]
        q = np.take_along_axis(tq[idx], src, 1); s = np.take_along_axis(ta[idx], src, 1)
        return torch.from_numpy(q.astype(np.int64)).to(dev), torch.from_numpy(s.astype(np.int64)).to(dev)

    @torch.no_grad()
    def evaluate(m):
        acc = np.zeros(N_SUP)
        for s0 in range(0, len(eq), 512):
            xt = torch.from_numpy(eq[s0:s0 + 512].astype(np.int64)).to(dev)
            yt = torch.from_numpy(ea[s0:s0 + 512].astype(np.int64)).to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev.type == "cuda"):
                x = m.embed_x(xt); y, z = m.init_yz(len(xt))
                for r in range(N_SUP):
                    y, z = m.round(x, y, z, grad=False)
                    lg, _ = m.heads(y)
                    acc[r] += (lg.argmax(-1) == yt).all(-1).sum().item()
        return acc / len(eq)

    xt, yt = fetch(B)
    with torch.no_grad():
        y, z = model.init_yz(B)
    steps = torch.zeros(B, dtype=torch.long, device=dev)
    min_halt = torch.full((B,), N_SUP, dtype=torch.long, device=dev)
    t0 = last = time.time(); it = 0; run_loss = run_acc = 0.0
    while time.time() - t0 < a.hours * 3600:
        lr = a.lr * min(1.0, (it + 1) / a.warmup)
        for g in opt.param_groups:
            g["lr"] = lr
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
        with torch.no_grad():
            y, z = y.detach().float(), z.detach().float()
            steps += 1
            halt = (steps >= N_SUP) | ((q.float() > 0) & (steps >= min_halt))
            k = int(halt.sum())
            if k:
                nx, ny = fetch(k); xt[halt], yt[halt] = nx, ny
                y0, z0 = model.init_yz(k); y[halt], z[halt] = y0, z0
                steps[halt] = 0
                ex = torch.rand(k, device=dev) < 0.1
                min_halt[halt] = torch.where(ex, torch.randint(2, N_SUP + 1, (k,), device=dev),
                                             torch.ones(k, dtype=torch.long, device=dev))
        if it % 200 == 0:
            say(f"{(time.time() - t0) / 60:7.1f} min it {it} lr {lr:.1e} loss {run_loss:.4f} round-acc {run_acc:.3f}")
        if time.time() - last > a.eval_every_min * 60:
            say("  eval (EMA) exact acc by round: " + " ".join(f"{v:.3f}" for v in evaluate(ema)))
            np.savez(os.path.join(a.out, "weights.npz"), **ema.export()); last = time.time()
    np.savez(os.path.join(a.out, "weights.npz"), **ema.export())
    say("final eval (EMA) exact acc by round: " + " ".join(f"{v:.3f}" for v in evaluate(ema)))


# ---------------------------------------------------------------- traces

@torch.no_grad()
def cmd_trace(a):
    """Per round: correct, checker pass, halting logit q, for copy 0 (identity)
    and k-1 random D4 symmetries per puzzle (float32, TF32 off)."""
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = False
    te = np.load(os.path.join(a.data, "test.npz")); n = int(te["n"]); cells = n * n
    P, S = te["puz"][:a.limit], te["sol"][:a.limit]
    N, K = len(P), a.copies
    rng = np.random.default_rng(a.seed)
    ks = np.zeros((N, K), np.int64)
    for i in range(N):
        ks[i, 1:] = rng.permutation(np.arange(1, 8))[:K - 1] if K <= 8 else rng.integers(1, 8, K - 1)
    syms = np.stack([nq.d4(k, n) for k in range(8)])
    src = syms[ks]                                             # [N, K, cells]
    puz = np.take_along_axis(np.repeat(P[:, None], K, 1), src, 2).reshape(N * K, cells)
    sol = np.take_along_axis(np.repeat(S[:, None], K, 1), src, 2).reshape(N * K, cells)
    model = TRM(cells); model.load(np.load(a.weights)); model = model.to(dev).eval()
    R = a.rounds
    out = {"correct": np.zeros((N * K, R), bool), "chk": np.zeros((N * K, R), bool), "q": np.zeros((N * K, R), np.float32)}
    t0 = time.time()
    for s0 in range(0, N * K, a.batch):
        xt = torch.from_numpy(puz[s0:s0 + a.batch].astype(np.int64)).to(dev)
        yt = torch.from_numpy(sol[s0:s0 + a.batch].astype(np.int64)).to(dev)
        x = model.embed_x(xt); y, z = model.init_yz(len(xt))
        for r in range(R):
            y, z = model.round(x, y, z, grad=False)
            lg, q = model.heads(y)
            ans = lg.argmax(-1).cpu().numpy()
            sl = slice(s0, s0 + len(xt))
            out["correct"][sl, r] = (lg.argmax(-1) == yt).all(-1).cpu().numpy()
            out["q"][sl, r] = q.float().cpu().numpy()
            out["chk"][sl, r] = [nq.check(b, p, n) for b, p in zip(ans, puz[sl])]
        print(f"[{time.time() - t0:6.0f}s] {min(s0 + a.batch, N * K)}/{N * K}", flush=True)
    o = {k: v.reshape(N, K, R) for k, v in out.items()}
    assert not (o["chk"] & ~o["correct"]).any(), "checker accepted a non-solution (puzzles are unique)"
    np.savez_compressed(a.out, **o, syms=ks.astype(np.int8), n=n, n_val=200, seed=a.seed, rounds=R)
    print("copy-0 accuracy by round:", " ".join(f"{v:.3f}" for v in o["correct"][200:, 0].mean(0)))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    g = sub.add_parser("gen"); g.add_argument("--n", type=int, default=12); g.add_argument("--train", type=int, default=300000)
    g.add_argument("--test", type=int, default=1200); g.add_argument("--workers", type=int, default=8); g.add_argument("--out", required=True)
    t = sub.add_parser("train"); t.add_argument("--data", required=True); t.add_argument("--hours", type=float, default=3)
    t.add_argument("--batch", type=int, default=384); t.add_argument("--lr", type=float, default=2e-4)
    t.add_argument("--wd", type=float, default=0.1); t.add_argument("--warmup", type=int, default=2000)
    t.add_argument("--ema", type=float, default=0.999); t.add_argument("--eval_every_min", type=float, default=20)
    t.add_argument("--n_eval", type=int, default=1000); t.add_argument("--out", required=True)
    r = sub.add_parser("trace"); r.add_argument("--data", required=True); r.add_argument("--weights", required=True)
    r.add_argument("--copies", type=int, default=8); r.add_argument("--seed", type=int, default=0)
    r.add_argument("--rounds", type=int, default=16); r.add_argument("--batch", type=int, default=1024)
    r.add_argument("--limit", type=int, default=None); r.add_argument("--out", required=True)
    a = ap.parse_args()
    {"gen": cmd_gen, "train": cmd_train, "trace": cmd_trace}[a.cmd](a)


if __name__ == "__main__":
    main()
