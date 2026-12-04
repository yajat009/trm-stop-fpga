"""Exact logic synthesis as a TRM task (branch larger, LS1). Claude, 2026-12-04.

Task: a k-input single-output Boolean function, given as its truth table
(2^k bits). Answer: an and-inverter graph (AIG) in G fixed slots:
  node 0       constant 0
  nodes 1..k   inputs x0..x(k-1)
  node k+1+j   gate j = AND(lit a_j, lit b_j), j < G
  a literal is (node, complement bit); a gate may use only earlier nodes.
  the output is one literal (o, co); gates the output does not reach are unused.
Exact checker: simulate the netlist bit-parallel over all 2^k input rows (one
Python int / one 64-bit word for k <= 6) and compare with the target.
Symmetries: NPN transforms (permute inputs, negate inputs, negate output); a
netlist for the transformed function maps back by relabeling inputs and
flipping complement bits.
"""
from __future__ import annotations

import itertools
from functools import lru_cache

import numpy as np


def var_tt(i: int, k: int) -> int:
    """Truth table of input i (row r has bit r; x_i = bit i of r)."""
    t = 0
    for r in range(1 << k):
        if (r >> i) & 1:
            t |= 1 << r
    return t


def mask(k):
    return (1 << (1 << k)) - 1


def simulate(net, k):
    """net = (gates [(a, ca, b, cb), ...], (o, co)). Returns the truth table, or None if invalid."""
    gates, (o, co) = net
    M = mask(k)
    vals = [0] + [var_tt(i, k) for i in range(k)]
    for (a, ca, b, cb) in gates:
        n = len(vals)
        if not (0 <= a < n and 0 <= b < n):
            return None
        va = vals[a] ^ (M if ca else 0)
        vb = vals[b] ^ (M if cb else 0)
        vals.append(va & vb)
    if not 0 <= o < len(vals):
        return None
    return vals[o] ^ (M if co else 0)


def check(net, tt, k) -> bool:
    return simulate(net, k) == tt


def used_gates(net, k):
    gates, (o, _) = net
    need, stack = set(), [o]
    while stack:
        n = stack.pop()
        if n > k and n not in need:
            need.add(n)
            a, _, b, _ = gates[n - k - 1]
            stack += [a, b]
    return len(need)


# ---------------------------------------------------------------- NPN
def npn_apply_tt(tt, k, perm, neg, oneg):
    """Function g(y) = f(x) ^ oneg with x_{perm[i]} = y_i ^ neg_i. Returns tt of g."""
    out = 0
    for r in range(1 << k):
        x = 0
        for i in range(k):
            if ((r >> i) & 1) ^ ((neg >> i) & 1):
                x |= 1 << perm[i]
        if ((tt >> x) & 1) ^ oneg:
            out |= 1 << r
    return out


def npn_map_net(net, k, perm, neg, oneg):
    """A netlist for f -> a netlist for g = npn_apply_tt(f). Input x_{perm[i]} is
    node perm[i]+1 in f's netlist; in g's netlist it is y_i ^ neg_i = node i+1 with
    complement neg_i."""
    inv = {perm[i] + 1: (i + 1, (neg >> i) & 1) for i in range(k)}
    gates, (o, co) = net

    def lit(n, c):
        if n in inv:
            nn, cc = inv[n]
            return nn, c ^ cc
        return n, c
    g2 = []
    for (a, ca, b, cb) in gates:
        a2, ca2 = lit(a, ca)
        b2, cb2 = lit(b, cb)
        g2.append((a2, ca2, b2, cb2))
    o2, co2 = lit(o, co)
    return g2, (o2, co2 ^ oneg)


def npn_transforms(k):
    for perm in itertools.permutations(range(k)):
        for neg in range(1 << k):
            for oneg in (0, 1):
                yield perm, neg, oneg


def npn_canon(tt, k):
    return min(npn_apply_tt(tt, k, p, n, o) for p, n, o in npn_transforms(k))


# ---------------------------------------------------------------- reference synthesis
def cofactors(tt, i, k):
    """(f|x_i=0, f|x_i=1) as functions of all k inputs (independent of x_i)."""
    M, vi = mask(k), var_tt(i, k)
    shift = 1 << i
    f0 = tt & ~vi & M
    f0 |= f0 << shift
    f1 = tt & vi
    f1 |= f1 >> shift
    return f0 & M, f1 & M


class Builder:
    """Structural-hashed AIG builder."""

    def __init__(self, k):
        self.k, self.gates, self.hash = k, [], {}

    def AND(self, la, lb):
        (a, ca), (b, cb) = sorted([la, lb])
        if a == 0:  # constant
            return (0, 0) if ca == 0 else lb if (a, ca) == la else la
        if (a, ca) == (b, cb):
            return la
        if a == b:
            return (0, 0)
        key = (a, ca, b, cb)
        if key not in self.hash:
            self.gates.append(key)
            self.hash[key] = self.k + len(self.gates)
        return (self.hash[key], 0)


def synth(tt, k):
    """Heuristic reference netlist: recursive decomposition with memo
    (constants, literals, AND/OR with a literal, XOR with a literal, else a
    Shannon MUX on the variable that gives the smallest cofactor sizes)."""
    M = mask(k)
    b = Builder(k)
    memo = {}

    def neg(l):
        return (l[0], l[1] ^ 1)

    def rec(f):
        if f in memo:
            return memo[f]
        if f == 0:
            r = (0, 0)
        elif f == M:
            r = (0, 1)
        else:
            r = None
            for i in range(k):
                v = var_tt(i, k)
                if f == v:
                    r = (i + 1, 0); break
                if f == M ^ v:
                    r = (i + 1, 1); break
            if r is None:
                best = None
                for i in range(k):
                    f0, f1 = cofactors(f, i, k)
                    if f0 == f1:
                        continue
                    x = (i + 1, 0)
                    if f0 == 0:
                        cand = ("and", i, f1)
                    elif f1 == 0:
                        cand = ("andn", i, f0)
                    elif f0 == M:
                        cand = ("or_n", i, f1)
                    elif f1 == M:
                        cand = ("or", i, f0)
                    elif f0 == M ^ f1:
                        cand = ("xor", i, f0)
                    else:
                        cand = ("mux", i, (f0, f1))
                    score = 0 if cand[0] != "mux" else 1 + bin(cand[2][0]).count("1") + bin(cand[2][1]).count("1")
                    if best is None or score < best[0]:
                        best = (score, cand)
                kind, i, arg = best[1]
                x = (i + 1, 0)
                if kind == "and":
                    r = b.AND(x, rec(arg))
                elif kind == "andn":
                    r = b.AND(neg(x), rec(arg))
                elif kind == "or":   # f1 = 1: f = x | f0
                    r = neg(b.AND(neg(x), neg(rec(arg))))
                elif kind == "or_n":  # f0 = 1: f = !x | f1
                    r = neg(b.AND(x, neg(rec(arg))))
                elif kind == "xor":  # f = x ^ f0
                    g = rec(arg)
                    r = neg(b.AND(neg(b.AND(x, neg(g))), neg(b.AND(neg(x), g))))
                else:
                    f0, f1 = arg
                    g0, g1 = rec(f0), rec(f1)
                    r = neg(b.AND(neg(b.AND(x, g1)), neg(b.AND(neg(x), g0))))
        memo[f] = r
        return r
    out = rec(tt)
    net = (list(b.gates), out)
    assert check(net, tt, k)
    return net


if __name__ == "__main__":
    import random
    k = 4
    rng = random.Random(0)
    for _ in range(2000):
        tt = rng.getrandbits(1 << k)
        net = synth(tt, k)
        p = list(range(k)); rng.shuffle(p)
        ng, on = rng.getrandbits(k), rng.getrandbits(1)
        g = npn_apply_tt(tt, k, p, ng, on)
        assert check(npn_map_net(net, k, p, ng, on), g, k)
    print("self-test ok: synth valid, NPN mapping valid on 2,000 random 4-input functions")
