"""Tests the KR260 driver (trm_kr260.py) on a PC, without a board.

The FPGA is replaced by GoldenBackend, which runs the bit-exact int8 golden
model. The test checks four things:

1. Struct packing: pack_fields and unpack_fields are inverses.
2. On-chip mode and host mode give the same answer and the same number of
   rounds for every stop rule. (On the board they must also agree, because the
   stop decision is the same function; only its location changes.)
3. Both modes match IntTRM.solve, the reference trace with the stop rule.
4. RegMap parses a header in the Vitis HLS style. The header below is a
   made-up example in that style, not the real generated file.

Run from the repo root:  python3 board/test_mock.py
"""
import os
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "golden"))

import trm_kr260 as drv  # noqa: E402
import trm_model as tm   # noqa: E402
import run_model as rmod  # noqa: E402

FAKE_HEADER = """
// Made-up example in the style of xtrm_top_hw.h (Vitis HLS). Not the real file.
#define XTRM_TOP_CONTROL_ADDR_AP_CTRL       0x000
#define XTRM_TOP_CONTROL_ADDR_MODE_DATA     0x010
#define XTRM_TOP_CONTROL_BITS_MODE_DATA     32
#define XTRM_TOP_CONTROL_ADDR_WMEM_DATA     0x018
#define XTRM_TOP_CONTROL_BITS_WMEM_DATA     64
#define XTRM_TOP_CONTROL_ADDR_CFG_DATA      0x024
#define XTRM_TOP_CONTROL_BITS_CFG_DATA      57
#define XTRM_TOP_CONTROL_ADDR_OUT_DATA      0x030
#define XTRM_TOP_CONTROL_BITS_OUT_DATA      40
#define XTRM_TOP_CONTROL_ADDR_PUZZLE_BASE   0x080
#define XTRM_TOP_CONTROL_ADDR_PUZZLE_HIGH   0x0d3
#define XTRM_TOP_CONTROL_WIDTH_PUZZLE       4
#define XTRM_TOP_CONTROL_DEPTH_PUZZLE       81
#define XTRM_TOP_CONTROL_ADDR_ANSWER_BASE   0x100
#define XTRM_TOP_CONTROL_ADDR_ANSWER_HIGH   0x153
#define XTRM_TOP_CONTROL_DEPTH_ANSWER       81
"""


def test_packing():
    cfg = dict(n_sup=16, t_rec=3, n_lat=6, rule=4, k=8, halt_thresh=-1234, stable_n=2)
    assert drv.unpack_fields(drv.RUNCFG_FIELDS, drv.pack_fields(drv.RUNCFG_FIELDS, cfg)) == cfg
    out = dict(rounds=5, q_halt=-7, same_as_prev=1, check_ok=0, stop=1)
    assert drv.unpack_fields(drv.RUNOUT_FIELDS, drv.pack_fields(drv.RUNOUT_FIELDS, out)) == out
    assert drv.total_bits(drv.RUNCFG_FIELDS) == 57
    assert drv.total_bits(drv.RUNOUT_FIELDS) == 40
    print("packing: OK (RunCfg 57 bits, RunOut 40 bits)")


def test_regmap():
    with tempfile.NamedTemporaryFile("w", suffix=".h", delete=False) as f:
        f.write(FAKE_HEADER)
    rm = drv.RegMap.from_header(f.name)
    assert rm.scalar("cfg") == (0x24, 57)
    assert rm.scalar("wmem") == (0x18, 64)
    base, words, bpe = rm.array("puzzle")
    assert (base, words, bpe) == (0x80, 21, 8), (base, words, bpe)   # 81 digits, 4 per word, 1 byte each
    print("regmap: OK (made-up header; puzzle = 21 words, 4 digits per word)")


def test_modes(n_puzzles=3, n_sup=4):
    loop = tm.LoopCfg(n_sup, 1, 1)
    fp = tm.init_float_params(0)
    puzzles = rmod.make_puzzles(n_puzzles + 2, 1)
    calib = tm.calibrate(fp, [p for p, _ in puzzles[:2]], loop)
    q = tm.quantize(fp, calib)
    ref = tm.IntTRM(q)
    be = drv.GoldenBackend(q, loop)
    rules = drv.default_rules(halt_thresh=0, k=2, stable_n=1)
    checked = 0
    for name, rc in rules:
        cfg = dict(n_sup=n_sup, t_rec=1, n_lat=1, **rc)
        for pz, _ in puzzles[2:]:
            a_chip, r_chip, _ = drv.solve(be, pz, cfg, host=False)
            a_host, r_host, _ = drv.solve(be, pz, cfg, host=True)
            stop_cfg = {"rule": rc["rule"], "k": rc["k"], "thresh": rc["halt_thresh"],
                        "stable_n": rc["stable_n"]}
            tr = ref.solve(pz, loop, stop_cfg)
            r_ref, a_ref = tr[-1][0], tr[-1][1]
            assert r_chip == r_host == r_ref, (name, r_chip, r_host, r_ref)
            assert np.array_equal(a_chip, a_host) and np.array_equal(a_chip, a_ref), name
            checked += 1
        print(f"rule {name:8s}: chip == host == golden on {n_puzzles} puzzles")
    print(f"modes: OK ({checked} puzzle-rule pairs)")


if __name__ == "__main__":
    test_packing()
    test_regmap()
    test_modes()
    print("ALL PASS")
