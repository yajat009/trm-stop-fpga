"""N-Queens completion puzzles: generator, exact checker, symmetries (N3).

Claude, 2026-12-03. A puzzle is an N x N board with some queens given. The
task is to place the other queens so that every row and column has exactly
one queen and no two queens share a diagonal. Puzzles are made unique: we
draw a random full solution, then add its queens as clues in random order
until exactly one completion exists. So the checker certifies the one
correct answer, as in Sudoku.

Symmetries: the 8 elements of the dihedral group D4 (rotations and
reflections of the board). Each maps a valid placement to a valid placement
and a unique puzzle to a unique puzzle.
"""
from __future__ import annotations

import numpy as np


def random_solution(n, rng):
    """Random full N-Queens solution as cols[row], by randomized backtracking."""
    cols = [-1] * n
    used_c, used_d, used_a = 0, 0, 0

    def rec(r):
        nonlocal used_c, used_d, used_a
        if r == n:
            return True
        for c in rng.permutation(n):
            c = int(c)
            d, a = r - c + n - 1, r + c
            if (used_c >> c) & 1 or (used_d >> d) & 1 or (used_a >> a) & 1:
                continue
            used_c |= 1 << c; used_d |= 1 << d; used_a |= 1 << a; cols[r] = c
            if rec(r + 1):
                return True
            used_c &= ~(1 << c); used_d &= ~(1 << d); used_a &= ~(1 << a)
        return False

    assert rec(0)
    return np.array(cols)


def count_completions(n, given, limit=2):
    """given: dict row -> col. Count completions up to limit (bitmask search)."""
    uc = ud = ua = 0
    for r, c in given.items():
        uc |= 1 << c; ud |= 1 << (r - c + n - 1); ua |= 1 << (r + c)
    free_rows = [r for r in range(n) if r not in given]
    cnt = 0

    def rec(i, uc, ud, ua):
        nonlocal cnt
        if cnt >= limit:
            return
        if i == len(free_rows):
            cnt += 1
            return
        r = free_rows[i]
        for c in range(n):
            if (uc >> c) & 1 or (ud >> (r - c + n - 1)) & 1 or (ua >> (r + c)) & 1:
                continue
            rec(i + 1, uc | 1 << c, ud | 1 << (r - c + n - 1), ua | 1 << (r + c))

    rec(0, uc, ud, ua)
    return cnt


def make_puzzle(n, rng):
    """Returns (puzzle, solution) as flat uint8 boards: puzzle 1 = given queen,
    0 = unknown; solution 1 = queen, 0 = empty."""
    cols = random_solution(n, rng)
    given = {}
    for r in rng.permutation(n):
        r = int(r)
        given[r] = int(cols[r])
        if count_completions(n, given) == 1:
            break
    puz = np.zeros((n, n), np.uint8); sol = np.zeros((n, n), np.uint8)
    for r, c in given.items():
        puz[r, c] = 1
    sol[np.arange(n), cols] = 1
    return puz.reshape(-1), sol.reshape(-1)


def check(board, puzzle, n):
    """Exact checker: board is a valid full placement that keeps every given queen."""
    b = np.asarray(board).reshape(n, n).astype(bool)
    if b.sum() != n or (b.sum(0) != 1).any() or (b.sum(1) != 1).any():
        return False
    r, c = np.nonzero(b)
    if len(set(r - c)) != n or len(set(r + c)) != n:
        return False
    return bool((b | ~np.asarray(puzzle).reshape(n, n).astype(bool)).all())


def d4(k, n):
    """Index map for symmetry k in 0..7: new_board[i] = board[src[i]]."""
    idx = np.arange(n * n).reshape(n, n)
    g = np.rot90(idx, k % 4)
    if k >= 4:
        g = g.T
    return g.reshape(-1)
