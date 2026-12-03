# KR260 bring-up kit

The course (EECS 298, lecture 1) says that the final project targets the AMD
Kria KR260 board. The rest of this repo stops at HLS synthesis and
out-of-context place and route. This folder adds the missing path from the HLS
code to a program that runs on the board. Nothing in this folder has run on a
board yet.

| File | What it does | Tested? |
|---|---|---|
| `hls_export.tcl` | Synthesizes one HLS top and exports it as a Vivado IP, plus the register map header `x<top>_hw.h`. | Not yet run. |
| `kr260_bd.tcl` | Builds the Vivado block design (Zynq PS + the IP), runs implementation, and writes `trm_kr260.bit` and `trm_kr260.hwh`. | Not yet run. |
| `trm_kr260.py` | PYNQ host program. Loads the weights, runs the five stop rules in on-chip mode and in host mode (H3), and logs time and power. | Driver logic tested with a software mock. |
| `test_mock.py` | Runs the driver against the bit-exact golden model on a PC. | Passes. |

## Steps

1. **Export the IP** (on balboa, Vitis HLS 2023.1, from the repo root):
   `TOP=trm_top SRC=trm_model.cpp vitis_hls -f board/hls_export.tcl`
   For the multi-slot engine: `TOP=trm_multi SRC=trm_multi.cpp` with the same
   `EXTRA_CFLAGS` as its synthesis run. (`trm_kr260.py` drives `trm_top` only;
   `trm_multi` needs its own driver for the job and result buffers.)
2. **Build the bitstream** (same server, Vivado 2023.1, about 1 to 2 hours):
   `vivado -mode batch -source board/kr260_bd.tcl -tclargs trm_top 200`
   If timing fails at 200 MHz, run it again with 187.5 or 150.
3. **Copy to the board:** `trm_kr260.bit`, `trm_kr260.hwh`,
   `build/ip_trm_top/xtrm_top_hw.h`, `board/trm_kr260.py`, the real model's
   `params.txt`, and a puzzle file (one line per puzzle: 81 digits, a space,
   81 solution digits).
4. **Check the register layout first:**
   `python3 trm_kr260.py --show-layout`. RunCfg needs 57 bits and RunOut
   needs 40 bits. If the header says other widths, fix `RUNCFG_FIELDS` and
   `RUNOUT_FIELDS` before any run.
5. **Run:** `sudo python3 trm_kr260.py -n 100`. The output
   `board_results.json` has, for each mode (chip or host) and each rule:
   accuracy, mean rounds, mean and 99th-percentile time, mean power, and
   joules per correct puzzle.
6. **Cross-check:** on-chip and host mode must give the same accuracy and
   the same mean rounds (the stop decision is the same function). Accuracy
   must match the GPU int8 path on the same puzzles. A mismatch is a bug.

## Known risks

* **Struct packing.** The driver packs `RunCfg` and `RunOut` LSB first, in
  declaration order (the Vitis HLS default). Step 4 checks the widths.
* **Digit packing.** The driver works out the bits per digit from the
  address range of the `puzzle` and `answer` arrays in the header.
* **Power rails.** On Kria PYNQ, `pynq.get_rails()` may list only some
  rails. The driver records the sum of every rail that has a power reading
  and prints which ones. An inline 12 V meter is the fallback (proposal,
  section 3).
