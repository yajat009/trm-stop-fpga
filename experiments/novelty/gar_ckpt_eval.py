"""N2: GAR's own setting. The public TRM-MLP Sudoku-Extreme checkpoint of GAR
(Illouz, arXiv 2610.16427; huggingface.co/MaximeILL/GAR_ckpts), run with the
original TRM code (SamsungSAILMontreal/TinyRecursiveModels at c011037), in
float (bf16) on a GPU. Claude, 2026-12-03.

The pool is GAR's: 1,000 test puzzles drawn with np.random.default_rng(0)
from the 422,786 Sudoku-Extreme test puzzles (file order of test.csv, the
same file that TRM's build_sudoku_dataset.py reads). The model, the carry,
the blocks of T = 16 supervision steps and the y resampling are GAR's code
(SudokuExtreme_GAR.ipynb: run_block, retry with arm "restart").

For every puzzle we run K draws of one block each, from the initial state:
  copy 0     the standard pass (plain puzzle, standard initial state)
  copy 1..   y   : the plain puzzle, blank cells of y (z_H) resampled at the
                   norm of H_init (GAR's restart draw)
             sym : a random Sudoku symmetry of the puzzle (digit map,
                   transpose, band/row/stack/column permutations), standard state
             sym+y: both
and record after every supervision step: the answer is correct, the exact
checker accepts it, and the halting logit q. The files have the format of
run_traces.py (stride 1), so analyze_gar.py --stride 1 compares GAR's gate
(q >= 0 at the end of a block, fallback to the highest q) with the checker
gate and the race, at matched work (one step = one copy-round here).

    python experiments/novelty/gar_ckpt_eval.py --trm ~/trm/gar_ext/TRM \
        --ckpt ~/trm/gar_ext/ckpt/TRM-MLP-Sudoku-Extreme.pt --data ~/trm/data/test.csv \
        --source y --seed 0 --copies 17 --out results/novelty/n2/traces_y_k17_seed0.npz
"""
import argparse
import csv
import os
import sys
import time

import numpy as np
import torch
import yaml

HERE = os.path.dirname(os.path.abspath(__file__))
BATCH = 768        # GAR's GLOBAL_BATCH_SIZE
POOL_N = 1000
P = 16             # puzzle_emb_len
BLANK = 1          # token of an empty cell (digit + 1; 0 is padding)
IGNORE = -100


def load_test(path):
    inp, lab = [], []
    with open(path, newline="") as f:
        r = csv.reader(f)
        next(r)
        for _, q, a, _ in r:
            inp.append(np.frombuffer(q.replace(".", "0").encode(), np.uint8) - 48)
            lab.append(np.frombuffer(a.encode(), np.uint8) - 48)
    return np.stack(inp).astype(np.int32) + 1, np.stack(lab).astype(np.int32) + 1


def sym_maps(rng):
    """One random Sudoku symmetry: (cell map m, digit map dm) with new[i] = dm[old[m[i]]]."""
    dm = np.concatenate([[0, 1], 1 + rng.permutation(np.arange(1, 10))])  # tokens: 0 pad, 1 blank, 2..10 digits
    rows = np.concatenate([b * 3 + rng.permutation(3) for b in rng.permutation(3)])
    cols = np.concatenate([s * 3 + rng.permutation(3) for s in rng.permutation(3)])
    m = np.array([rows[i // 9] * 9 + cols[i % 9] for i in range(81)])
    if rng.random() < 0.5:
        m = m.reshape(9, 9).T.reshape(-1)
    return m, dm


def checker(pred, inputs):
    """Exact Sudoku check on token grids [B, 81]: every row, column and box is a
    permutation of 1..9 and every given clue is kept."""
    d = pred.long() - 1
    ok = ((d >= 1) & (d <= 9)).all(-1)
    g = d.clamp(0, 9).view(-1, 9, 9)
    oh = torch.nn.functional.one_hot(g, 10)[..., 1:]                      # [B, 9, 9, 9]
    rows = oh.sum(2)
    cols = oh.sum(1)
    boxes = oh.view(-1, 3, 3, 3, 3, 9).sum((2, 4))
    ok &= (rows == 1).all((-1, -2)) & (cols == 1).all((-1, -2)) & (boxes == 1).all((-1, -2, -3))
    given = inputs > BLANK
    ok &= ((pred == inputs) | ~given).all(-1)
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trm", required=True)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data", required=True)
    ap.add_argument("--source", choices=("y", "sym", "sym+y"), required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--copies", type=int, default=17)
    ap.add_argument("--out", required=True)
    ap.add_argument("--selftest", action="store_true",
                    help="as GAR's self-test: a y draw that resamples no cell must replay the standard pass")
    a = ap.parse_args()
    sys.path.insert(0, os.path.join(HERE, "gar_ckpt"))   # einops stub
    sys.path.insert(0, os.path.abspath(a.trm))
    from models.losses import ACTLossHead
    from models.recursive_reasoning.trm import TinyRecursiveReasoningModel_ACTV1
    dev = "cuda"
    torch.manual_seed(0)

    X, Yl = load_test(a.data)
    assert len(X) == 422786, len(X)
    pool = np.sort(np.random.default_rng(0).choice(np.arange(len(X)), size=POOL_N, replace=False))
    X, Yl = X[pool], Yl[pool]

    cfg = yaml.safe_load(open(os.path.splitext(a.ckpt)[0] + ".yaml"))
    arch = cfg["arch"]
    loss_type = arch.pop("loss")["loss_type"]
    del arch["name"]
    state = torch.load(a.ckpt, map_location=dev, weights_only=True)
    state = {k.replace("_orig_mod.", "", 1): v for k, v in state.items()}
    config = dict(arch, batch_size=BATCH, vocab_size=11, seq_len=81,
                  num_puzzle_identifiers=state["model.inner.puzzle_emb.weights"].shape[0])
    with torch.device(dev):
        model = ACTLossHead(TinyRecursiveReasoningModel_ACTV1(config), loss_type=loss_type)
    model.load_state_dict(state, strict=False, assign=True)
    model.eval()
    inner = model.model.inner
    T = model.model.config.halt_max_steps

    K, N = a.copies, POOL_N
    cor = np.zeros((N, K, T), bool); chk = np.zeros((N, K, T), bool); q = np.zeros((N, K, T), np.float32)
    t0 = time.time()
    for c in range(K):
        rng = np.random.default_rng([a.seed, c, 777])
        xin, lab = X.copy(), Yl.copy()
        use_sym = c > 0 and a.source in ("sym", "sym+y")
        use_y = c > 0 and (a.source in ("y", "sym+y") or a.selftest)
        if a.selftest:
            use_sym = False
        if use_sym:
            for i in range(N):
                m, dm = sym_maps(rng)
                xin[i], lab[i] = dm[X[i][m]], dm[Yl[i][m]]
        for b0 in range(0, N, BATCH):
            n = min(BATCH, N - b0)
            pad = BATCH - n
            batch = {"inputs": np.pad(xin[b0:b0 + n], ((0, pad), (0, 0))),
                     "labels": np.pad(lab[b0:b0 + n], ((0, pad), (0, 0)), constant_values=IGNORE),
                     "puzzle_identifiers": np.zeros(BATCH, np.int32)}
            batch = {k: torch.from_numpy(v.astype(np.int32)).to(dev) for k, v in batch.items()}
            with torch.no_grad(), torch.device(dev):
                carry = model.initial_carry(batch)
                if use_y:  # GAR's retry(arm="restart") on a fresh carry: initial states, then resample blank cells of y
                    gen = torch.Generator(device=dev).manual_seed(a.seed * 1000003 + c * 1009 + b0)
                    zH, zL = carry.inner_carry.z_H, carry.inner_carry.z_L
                    zH.copy_(inner.H_init.to(zH.dtype).expand_as(zH))
                    zL.copy_(inner.L_init.to(zL.dtype).expand_as(zL))
                    e = torch.randn(zH[:, P:].shape, generator=gen, device=dev, dtype=torch.float32)
                    e = e / e.norm(dim=-1, keepdim=True).clamp_min(1e-9) * inner.H_init.float().norm()
                    cells = (batch["inputs"] == BLANK).unsqueeze(-1) & (not a.selftest)
                    zH[:, P:] = torch.where(cells, e.to(zH.dtype), zH[:, P:])
                    carry.halted.fill_(False)
                    carry.steps.zero_()
                    # a non-halted carry keeps its own copy of the batch; GAR's retry follows a block that
                    # already filled it, but a fresh carry holds uninitialized memory, so fill it here
                    carry.current_data = {k: v.clone() for k, v in batch.items()}
                for t in range(T):
                    carry, _, _, out, _ = model(carry=carry, batch=batch, return_keys={"preds", "q_halt_logits"})
                    pr = out["preds"]
                    ok = (pr == batch["labels"]).all(-1)
                    ck = checker(pr, batch["inputs"])
                    cor[b0:b0 + n, c, t] = ok[:n].cpu().numpy()
                    chk[b0:b0 + n, c, t] = ck[:n].cpu().numpy()
                    q[b0:b0 + n, c, t] = out["q_halt_logits"].float()[:n].cpu().numpy()
        print(f"[{time.time() - t0:6.0f}s] copy {c}: acc@16 {cor[:, c, -1].mean():.3f} "
              f"chk@16 {chk[:, c, -1].mean():.3f} q>=0 wrong@16 {((q[:, c, -1] >= 0) & ~cor[:, c, -1]).sum()}", flush=True)
    assert not (chk & ~cor).any(), "checker accepted a wrong grid"
    if a.selftest:
        same = all(np.array_equal(x[:, 0], x[:, c]) for x in (cor, chk, q) for c in range(1, K))
        print("self-test (restart without resampling replays the standard pass):", "PASS" if same else "FAIL")
        assert same
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    np.savez_compressed(a.out, correct=cor, chk=chk, q=q, n_val=0, stride=1, seed=a.seed, source=a.source,
                        pool_idx=pool, ckpt="TRM-MLP-Sudoku-Extreme.pt")
    print("standard pass accuracy by step:", " ".join(f"{v:.3f}" for v in cor[:, 0].mean(0)))


if __name__ == "__main__":
    main()
