# trm-stop-fpga

EECS 298 final project: **When to Stop Thinking**. An int8 Tiny Recursive
Model (TRM, hidden size 256) accelerator for Sudoku-Extreme on the AMD Kria
KR260, written in Vitis HLS C++. It has a hardware stop unit that picks one
of five stopping rules: full budget, fixed budget, halting head, answer
stability, and an exact Sudoku checker.

```
golden/   trm_int.py (integer primitives), trm_model.py (float model, quantizer,
          int8 golden model), run_model.py (export + compare), gen_vectors.py
hls/      include/ (config, types, ROM tables)  src/ (kernels)  tb/ (testbenches)
scripts/  Vitis HLS TCL flow, remote runner for the EECS servers
docs/     report.md (full write-up), numerics.md (the integer spec), status.md, figures/
reports/  synthesis reports copied back from the server
```

## Local C simulation (Mac)

```bash
make headers   # once: copies the Vitis 2023.1 ap_int headers from balboa (UCI VPN off campus)
make test        # generates golden vectors, builds, runs bit-exact unit tests
make test-model  # full network: trm_top vs the int8 golden model on 2 puzzles
python3 golden/run_model.py --rounds 2 --t 3 --n 6   # float vs int8 comparison
```

The local headers are patched (`scripts/patch_headers_for_clang.sh`) so that
Apple clang can parse them. The server uses the original headers.
Requires `python3` with `numpy`.

## Vitis HLS on the EECS servers

`~/.ssh/config` has `balboa` and `doheny` aliases with key login. Vitis
2023.1 loads in `~/.cshrc` on the server.

```bash
scripts/remote_hls.sh top_matvec "csim synth"   # unit tops: see hls/src/units_top.cpp
scripts/remote_hls.sh trm_top "csim synth"      # the full accelerator
```

This copies the repo to `~/trm-stop-fpga` on balboa, runs C-sim and/or
synthesis, and copies the reports into `reports/<top>/`. For the GUI, use
`ssh -X balboa` (needs XQuartz) and run `vitis_hls &`.

## Current synthesis results (K26, 200 MHz target, Vitis 2023.1)

All five unit tops pass C-sim bit-exact and synthesize above 200 MHz.
See the table in `docs/status.md` and the raw reports in `reports/`.
