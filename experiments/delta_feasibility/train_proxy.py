"""Train a PROXY TRM so the delta-engine measurements have a converging model.

Throwaway scaffolding (Claude, 2026-11-22). Not the real model: it trains on
easy Sudoku puzzles made by golden/gen_vectors.valid_grid (about half the
cells given), not on Sudoku-Extreme. It has the same structure and parameter
names as golden/trm_model.FloatTRM (D=256, 2 mlp_t layers, T=3, n=6, deep
supervision with a halting head), so its weights drop into the quantizer,
the int8 golden model and change_rate.py.

    caffeinate -i python3 experiments/delta_feasibility/train_proxy.py --minutes 300

Writes build/proxy/weights.npz (FloatTRM format) and build/proxy/train_log.txt.
"""
from __future__ import annotations

import argparse
import math
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "golden"))
from gen_vectors import valid_grid  # noqa: E402

D, L, PUZ, VOCAB, TOK_HID, CH_HID, N_LAYERS = 256, 97, 16, 11, 512, 768, 2


def batch(r: random.Random, n: int, keep: tuple[float, float]):
    xs, ys = [], []
    for _ in range(n):
        sol = valid_grid(r)
        if r.random() < 0.5:  # transpose for more variety
            sol = [sol[(i % 9) * 9 + i // 9] for i in range(81)]
        k = r.uniform(*keep)
        xs.append([v if r.random() < k else 0 for v in sol])
        ys.append(sol)
    return torch.tensor(xs) + 1, torch.tensor(ys) + 1  # tokens: digit + 1


def rms(v, dim):
    return v * torch.rsqrt(torch.mean(v * v, dim=dim, keepdim=True) + 1e-6)


class TRM(torch.nn.Module):
    def __init__(self):
        super().__init__()
        P = torch.nn.Parameter

        def lin(o, i):
            w = torch.empty(o, i)
            torch.nn.init.trunc_normal_(w, std=1 / math.sqrt(i), a=-2 / math.sqrt(i), b=2 / math.sqrt(i))
            return P(w)

        self.embed = P(torch.randn(VOCAB, D))
        self.puz = P(torch.randn(PUZ, D))
        self.y_init = P(torch.randn(D))
        self.z_init = P(torch.randn(D))
        self.lm = lin(VOCAB, D)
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

    def net(self, h, inj):  # h: [B, L, D]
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
        return self.y_init.expand(B, L, D).clone(), self.z_init.expand(B, L, D).clone()

    def rec(self, x, y, z, n):
        for _ in range(n):
            z = self.net(z, y + x)
        return self.net(y, z), z

    def round(self, x, y, z, T=3, n=6, grad=True):
        with torch.no_grad():
            for _ in range(T - 1):
                y, z = self.rec(x, y, z, n)
        if grad:
            y, z = self.rec(x, y, z, n)
        else:
            with torch.no_grad():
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


def evaluate(model, dev, r, n=256, n_sup=16):
    xt, yt = batch(r, n, (0.45, 0.55))
    xt, yt = xt.to(dev), yt.to(dev)
    x = model.embed_x(xt)
    y, z = model.init_yz(n)
    acc = []
    with torch.no_grad():
        for _ in range(n_sup):
            y, z = model.round(x, y, z, grad=False)
            lg, _ = model.heads(y)
            acc.append(float((lg.argmax(-1) == yt).all(-1).float().mean()))
    return acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--minutes", type=float, default=300)
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--n_sup", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--out", default=os.path.join(ROOT, "build", "proxy"))
    ap.add_argument("--resume", action="store_true", help="start from out/weights.npz")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    torch.manual_seed(0)
    r, re = random.Random(1), random.Random(12345)
    model = TRM()
    if a.resume and os.path.exists(os.path.join(a.out, "weights.npz")):
        w = np.load(os.path.join(a.out, "weights.npz"))
        with torch.no_grad():
            for k in ("embed", "puz", "y_init", "z_init", "lm", "q_w", "q_b"):
                getattr(model, k).copy_(torch.from_numpy(np.asarray(w[k])))
            for i, m in enumerate(model.layers):
                for k in ("tok_g", "tok_u", "tok_d", "ch_g", "ch_u", "ch_d"):
                    getattr(m, k).copy_(torch.from_numpy(w[f"l{i}.{k}"]))
        print("resumed from weights.npz (optimizer state restarts)", flush=True)
    model = model.to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=0.1, betas=(0.9, 0.95))
    log = open(os.path.join(a.out, "train_log.txt"), "a")
    t0, step, last_save = time.time(), 0, time.time()

    def save():
        np.savez(os.path.join(a.out, "weights.npz"), **model.export())

    while time.time() - t0 < a.minutes * 60:
        xt, yt = batch(r, a.batch, (0.40, 0.65))
        xt, yt = xt.to(dev), yt.to(dev)
        with torch.no_grad():
            y, z = model.init_yz(a.batch)
        for s in range(a.n_sup):  # deep supervision: one optimizer step per round
            x = model.embed_x(xt)  # rebuilt each step: the graph is freed by backward()
            lr = a.lr * min(1.0, (step + 1) / 500)
            for gp in opt.param_groups:
                gp["lr"] = lr
            y, z = model.round(x, y, z)
            lg, q = model.heads(y)
            correct = (lg.argmax(-1) == yt).all(-1).float()
            loss = F.cross_entropy(lg.reshape(-1, VOCAB), yt.reshape(-1)) + \
                0.5 * F.binary_cross_entropy_with_logits(q, correct)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            y, z = y.detach(), z.detach()
            step += 1
        if step % (a.n_sup * 2) == 0:
            msg = f"{(time.time() - t0) / 60:6.1f} min step {step} loss {loss.item():.4f} last-round acc {correct.mean().item():.3f}"
            print(msg, flush=True)
            log.write(msg + "\n"); log.flush()
        if time.time() - last_save > 600:
            acc = evaluate(model, dev, re)
            msg = f"  eval exact-puzzle acc by round: " + " ".join(f"{v:.2f}" for v in acc)
            print(msg, flush=True)
            log.write(msg + "\n"); log.flush()
            save()
            last_save = time.time()
    save()
    acc = evaluate(model, dev, re, n=512)
    msg = "final eval exact-puzzle acc by round: " + " ".join(f"{v:.3f}" for v in acc)
    print(msg); log.write(msg + "\n"); log.close()


if __name__ == "__main__":
    main()
