#!/bin/sh
# C simulation on the EECS server with the system g++ and the server's own
# Vitis ap_int headers. Use this while the server's Vitis tools cannot run
# (since 2026-11-20 the 2026.1 install has no license for the K26 and its
# bundled compilers are not executable). Runs unit, full-model and delta tests.
#   scripts/remote_gcc_csim.sh [host]
set -e
HOST=${1:-balboa}
cd "$(dirname "$0")/.."
python3 golden/gen_vectors.py build/vectors >/dev/null
python3 -W ignore golden/run_model.py --puzzles 2 --rounds 3 --t 3 --n 6 --seed 7 --out build/model >/dev/null
COPYFILE_DISABLE=1 tar --no-xattrs -cf - --exclude third_party --exclude .git --exclude 'build/hls_*' \
  --exclude 'build/tb_*' --exclude build/model_full --exclude reports . |
  ssh "$HOST" "mkdir -p trm-stop-fpga && cd trm-stop-fpga && tar xf -"
cat <<'REMOTE' | ssh "$HOST" bash
cd trm-stop-fpga
INC=$(ls -d /ecelib/eceware/xilinx_2023.1/Vitis_HLS/2023.1/include /ecelib/eceware/xilinx_2026.1/2026.1/Vitis/include 2>/dev/null | head -1)
echo "compiler: $(g++ --version | head -1); headers: $INC"
F="-std=c++14 -O2 -w -I$INC -Ihls/include -Ihls/src -Ihls/tb -Iexperiments/delta_feasibility"
g++ $F hls/tb/tb_units.cpp hls/src/units_top.cpp -o build/tb_units_gcc && build/tb_units_gcc build/vectors | tail -1
g++ $F hls/tb/tb_model.cpp hls/src/trm_model.cpp -o build/tb_model_gcc && build/tb_model_gcc build/model | tail -1
if [ -f experiments/delta_feasibility/tb_delta.cpp ]; then
  g++ $F experiments/delta_feasibility/tb_delta.cpp experiments/delta_feasibility/delta_top.cpp -o build/tb_delta_gcc && build/tb_delta_gcc | tail -1
fi
REMOTE
