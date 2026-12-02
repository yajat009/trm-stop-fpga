"""Batched PyTorch copy of the int8 golden model (golden/trm_model.IntTRM).

Experiment code written by Claude on 2026-12-02 for the novelty study.

Why: the numpy golden model takes about 3.6 s per puzzle-round on one CPU
core. The racing study (P1) needs about one million puzzle-rounds. This
file runs the same integer arithmetic on a GPU, for many puzzles at once.

How it stays bit-exact:
* Every matrix product has int8 x int8 inputs and fewer than 2^31 in the
  sum, so float64 matmul gives the exact integer (float64 is exact below
  2^53). TF32 is never used.
* Every other step (requantization, saturation, the SiLU table, RMSNorm
  with its rsqrt table, argmax with first-index ties) uses int64 tensors
  and the same formulas as golden/trm_int.py.
* check_bitexact() compares it with IntTRM on real puzzles, state by state.

The runner also records what the later experiments replay: after every
y update (3 per round) it computes the answer, the halting logit q, the
exact Sudoku checker, the number of violated row/column/box constraints,
the number of wrong cells and whether the answer changed.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "golden"))
import trm_int as ti  # noqa: E402
import trm_model as tm  # noqa: E402

L, PUZ, L_PAD = tm.L, tm.PUZ, tm.L_PAD
I64 = torch.int64
F64 = torch.float64


# ---------------------------------------------------------------------------
# Integer kernels (same formulas as golden/trm_int.py)
# ---------------------------------------------------------------------------

def mm(a, w):
    """Exact integer a @ w.T for small ints (a [..., IN], w [OUT, IN] as float64)."""
    return torch.round(torch.matmul(a.to(F64), w.T)).to(I64)


def requant(acc, m, s, bits):
    hi = (1 << (bits - 1)) - 1
    v = (acc * m + (1 << (s - 1))) >> s
    return torch.clamp(v, -hi - 1, hi)


def rshift_round(v, s):
    return v if s == 0 else (v + (1 << (s - 1))) >> s


def sat16(v):
    return torch.clamp(v, -32768, 32767)


class Kernels:
    def __init__(self, dev):
        self.dev = dev
        self.rsqrt = torch.tensor(ti.rsqrt_lut(), dtype=I64, device=dev)

    def rmsnorm(self, X, g, gshift):
        """RMSNorm over the last axis; bit-identical to trm_int.rmsnorm_v."""
        ss = torch.sum(X * X, dim=-1)                       # < 2^53
        nz = ss > 0
        ssf = torch.where(nz, ss, torch.ones_like(ss))
        _, ex = torch.frexp(ssf.to(F64))
        e = ex.to(I64) - 1
        k = e & ~1
        m = torch.where(k >= 8, ssf >> torch.clamp(k - 8, min=0), ssf << torch.clamp(8 - k, min=0))
        r = self.rsqrt[m - 256]
        sh = ti.RSQRT_FRAC + gshift + (k >> 1)
        p = X * (r * int(g)).unsqueeze(-1)
        v = (p + (torch.ones_like(sh) << (sh - 1)).unsqueeze(-1)) >> sh.unsqueeze(-1)
        v = torch.clamp(v, -32768, 32767)
        return torch.where(nz.unsqueeze(-1), v, torch.zeros_like(v))


class GpuIntTRM:
    """Batched int8 TRM. States are int64 tensors [B, L, D] holding int16 values."""

    def __init__(self, q: dict, dev):
        self.q, self.dev, self.k = q, dev, Kernels(dev)
        T = lambda a: torch.as_tensor(np.asarray(a), dtype=I64, device=dev)  # noqa: E731
        self.layers = []
        for lq in q["layers"]:
            ent = {}
            for kind in ("tok", "ch"):
                sp = lq[kind]
                ent[kind] = {
                    "Wg": T(sp["Wg"]).to(F64), "Wu": T(sp["Wu"]).to(F64), "Wd": T(sp["Wd"]).to(F64),
                    "lut": T(sp["lut"]),
                    "mg": T(sp["mg"]), "mu": T(sp["mu"]), "mh": int(sp["mh"]), "md": T(sp["md"]),
                    "sg": sp["sg"], "su": sp["su"], "sh": sp["sh"], "sd": sp["sd"],
                    "m_in": int(sp["m_in"]), "s_in": sp["s_in"], "rsh": sp["rsh"],
                }
            self.layers.append(ent)
        self.embed_t, self.puz = T(q["embed"]), T(q["puz"])
        self.y_init, self.z_init = T(q["y_init"]), T(q["z_init"])
        self.lm, self.q_w = T(q["lm"]).to(F64), T(q["q_w"])
        self.m_head, self.s_head, self.q_b = int(q["m_head"]), q["s_head"], int(q["q_b"])
        self.g_tok, self.g_ch, self.gshift = q["g_tok"], q["g_ch"], q["gshift"]

    def swiglu(self, a, sp):
        gate = requant(mm(a, sp["Wg"]), sp["mg"], sp["sg"], 8)
        up = requant(mm(a, sp["Wu"]), sp["mu"], sp["su"], 8)
        h = requant(sp["lut"][gate + 128] * up, sp["mh"], sp["sh"], 8)
        return requant(mm(h, sp["Wd"]), sp["md"], sp["sd"], 16)

    def sub_tok(self, h, sp):
        hT = h.transpose(1, 2)                                     # [B, D, L]
        a = requant(hT, sp["m_in"], sp["s_in"], 8)
        a = torch.nn.functional.pad(a, (0, L_PAD - L))
        t = self.swiglu(a, sp)
        r = sat16(rshift_round(hT, sp["rsh"]) + t)
        return self.k.rmsnorm(r, self.g_tok, self.gshift).transpose(1, 2).contiguous()

    def sub_ch(self, h, sp):
        a = requant(h, sp["m_in"], sp["s_in"], 8)
        c = self.swiglu(a, sp)
        r = sat16(rshift_round(h, sp["rsh"]) + c)
        return self.k.rmsnorm(r, self.g_ch, self.gshift)

    def net(self, h, inj):
        h = sat16(h + inj)
        for ent in self.layers:
            h = self.sub_tok(h, ent["tok"])
            h = self.sub_ch(h, ent["ch"])
        return h

    def init_state(self, digits):
        """digits: [B, 81] int64 tensor (0 = blank)."""
        B = digits.shape[0]
        x = torch.cat([self.puz.unsqueeze(0).expand(B, -1, -1), self.embed_t[digits + 1]], dim=1)
        y = self.y_init.expand(B, L, -1).clone()
        z = self.z_init.expand(B, L, -1).clone()
        return x, y, z

    def heads(self, y):
        a = requant(y, self.m_head, self.s_head, 8)
        logits = mm(a[:, PUZ:], self.lm)                           # [B, 81, 11]
        mx = logits.max(dim=-1, keepdim=True).values
        idx = torch.arange(logits.shape[-1], device=self.dev)
        first = torch.where(logits == mx, idx, torch.full_like(logits, 99)).min(dim=-1).values
        ans = torch.clamp(first - 1, min=0)                        # token -> digit
        q = (a[:, 0] * self.q_w).sum(-1) + self.q_b
        return ans, q


# ---------------------------------------------------------------------------
# Exact checker and violation count (batched)
# ---------------------------------------------------------------------------

def _unit_index():
    units = []
    for r in range(9):
        units.append([r * 9 + c for c in range(9)])
    for c in range(9):
        units.append([r * 9 + c for r in range(9)])
    for b in range(9):
        br, bc = (b // 3) * 3, (b % 3) * 3
        units.append([(br + i) * 9 + bc + j for i in range(3) for j in range(3)])
    return np.array(units)                                         # [27, 9]


UNITS = _unit_index()


def check_batch(ans, clues, units_t):
    """ans, clues: [B, 81]. Returns (check_ok [B] bool, n_violated_units [B],
    n_clue_mismatch [B]). A unit is violated when it does not hold all nine
    digits 1..9 (a blank counts as missing). Same rule as trm_int.sudoku_check."""
    oh = torch.nn.functional.one_hot(ans, 10)[..., 1:]           # [B, 81, 9], digit 0 -> no bit
    per_unit = oh[:, units_t].sum(dim=2)                           # [B, 27, 9]
    full = (per_unit > 0).all(dim=-1)                              # unit holds all 9 digits
    viol = 27 - full.sum(dim=-1)
    mis = ((clues != 0) & (clues != ans)).sum(dim=-1)
    ok = (viol == 0) & (mis == 0) & (ans > 0).all(dim=-1)
    return ok, viol, mis


# ---------------------------------------------------------------------------
# Sudoku symmetries
# ---------------------------------------------------------------------------

def random_transform(rng):
    """A random validity-preserving map: digit relabel, transpose, band/stack
    and row/column-within-band shuffles. Returns (digit_perm[10], cell_src[81]):
    new_grid[i] = digit_perm[old_grid[cell_src[i]]]."""
    perm = np.concatenate([[0], rng.permutation(9) + 1])
    bands, stacks = rng.permutation(3), rng.permutation(3)
    rows = np.concatenate([b * 3 + rng.permutation(3) for b in bands])
    cols = np.concatenate([s * 3 + rng.permutation(3) for s in stacks])
    idx = np.arange(81).reshape(9, 9)
    if rng.random() < 0.5:
        idx = idx.T
    src = idx[rows][:, cols].reshape(-1)
    return perm, src


def identity_transform():
    return np.arange(10), np.arange(81)


def apply_transform(grid, tf):
    perm, src = tf
    return perm[np.asarray(grid)[src]]


def invert_transform(grid_t, tf):
    perm, src = tf
    inv_perm = np.argsort(perm)
    out = np.empty(81, dtype=np.int64)
    out[src] = inv_perm[np.asarray(grid_t)]
    return out


# ---------------------------------------------------------------------------
# Runner
# ---------------------------------------------------------------------------

def resample_y(model: GpuIntTRM, y, digits, eps):
    """GAR-style answer resampling (Illouz, arXiv 2610.16427, Alg. 1 line 6) in
    the integer state format: every blank cell of y gets a fresh direction
    eps_i / |eps_i| scaled to |y_init| (norm of the quantized initial vector),
    rounded to the int16 state grid. The prefix and the given cells keep y_init.
    eps: [B, 81, D] float64 tensor of standard normal draws."""
    yi = model.y_init.reshape(-1).to(torch.float64)
    nrm = torch.sqrt((yi * yi).sum())
    v = eps * (nrm / torch.sqrt((eps * eps).sum(-1, keepdim=True)))
    v = sat16(torch.floor(v + 0.5).to(I64))
    blank = (digits == 0).unsqueeze(-1)
    y = y.clone()
    y[:, PUZ:] = torch.where(blank, v, y[:, PUZ:])
    return y


@torch.no_grad()
def run_traces(model: GpuIntTRM, puz, sol, n_rounds, t_rec=3, n_lat=6, batch=1024, log=None,
               keep_answers=False, eps_fn=None):
    """puz, sol: [N, 81] int arrays (already transformed). Runs every puzzle
    for n_rounds rounds with no stopping and returns per-y-update arrays of
    shape [N, n_rounds * t_rec]:
      correct, chk (bool), q (int64), viol, mis, wrong (uint8),
      changed (answer differs from the previous y update; False at u = 0).
    With keep_answers, also "ans": [N, n_rounds, 81] uint8, the answer after each round.
    eps_fn(start, stop) -> (eps [b, 81, D], keep [b] bool) resamples y (GAR) on
    the rows where keep is False.
    """
    dev = model.dev
    units_t = torch.as_tensor(UNITS, device=dev)
    N, U = len(puz), n_rounds * t_rec
    out = {k: np.zeros((N, U), dtype=d) for k, d in
           (("correct", bool), ("chk", bool), ("q", np.int64), ("viol", np.uint8),
            ("mis", np.uint8), ("wrong", np.uint8), ("changed", bool))}
    if keep_answers:
        out["ans"] = np.zeros((N, n_rounds, 81), dtype=np.uint8)
    for s in range(0, N, batch):
        dg = torch.as_tensor(np.asarray(puz[s:s + batch]), dtype=I64, device=dev)
        sl = torch.as_tensor(np.asarray(sol[s:s + batch]), dtype=I64, device=dev)
        x, y, z = model.init_state(dg)
        if eps_fn is not None:   # rows -> [b, 81, D] normal draws, or None for rows kept at y_init
            eps, keep = eps_fn(s, s + len(dg))
            if eps is not None:
                y2 = resample_y(model, y, dg, torch.as_tensor(eps, dtype=torch.float64, device=dev))
                y = torch.where(torch.as_tensor(keep, device=dev)[:, None, None], y, y2)
        prev = None
        u = 0
        for r in range(n_rounds):
            for _ in range(t_rec):
                inj = sat16(y + x)
                for _ in range(n_lat):
                    z = model.net(z, inj)
                y = model.net(y, z)
                ans, q = model.heads(y)
                ok, viol, mis = check_batch(ans, dg, units_t)
                sl_ = slice(s, s + len(dg))
                out["correct"][sl_, u] = (ans == sl).all(-1).cpu().numpy()
                out["chk"][sl_, u] = ok.cpu().numpy()
                out["q"][sl_, u] = q.cpu().numpy()
                out["viol"][sl_, u] = viol.cpu().numpy()
                out["mis"][sl_, u] = mis.cpu().numpy()
                out["wrong"][sl_, u] = (ans != sl).sum(-1).cpu().numpy()
                if prev is not None:
                    out["changed"][sl_, u] = (ans != prev).any(-1).cpu().numpy()
                prev = ans
                u += 1
            if keep_answers:
                out["ans"][s:s + len(dg), r] = ans.cpu().numpy()
            if log:
                log(f"  batch {s // batch}: round {r + 1}/{n_rounds}, "
                    f"correct {out['correct'][s:s + len(dg), u - 1].mean():.3f}")
    return out
