#!/bin/sh
# Ship the repo to the EECS server and run Vitis HLS there.
#   scripts/remote_hls.sh <top> ["csim synth cosim"] [host]
# Needs the `balboa` ssh alias (see README) and, off campus, the UCI VPN.
# Without the VPN: SSH_OPTS="-J hpc3" (HPC3 can reach EECS port 22).
# Copies back build/hls_<top>/sol1/syn/report into reports/<top>/.
set -e
TOP=${1:?usage: remote_hls.sh <top> [steps] [host]}
STEPS=${2:-"csim synth"}
HOST=${3:-balboa}
REMOTE_DIR=${REMOTE_DIR:-trm-stop-fpga}   # separate dirs allow parallel runs
REPORT=${REPORT:-$TOP}                   # local reports/<name>
EXTRA_CFLAGS=${EXTRA_CFLAGS:-}
cd "$(dirname "$0")/.."

python3 golden/gen_vectors.py build/vectors >/dev/null
if [ "$TOP" = trm_top ]; then
  # Full model: small loop so C-sim finishes quickly.
  python3 -W ignore golden/run_model.py --puzzles 1 --rounds 2 --t 1 --n 1 --out build/model >/dev/null
  EXTRA="trm_model.cpp tb_model.cpp build/model"
elif [ "$TOP" = trm_multi ]; then
  # Multi-slot engine: random-weight fast case for NS slots (NS from the environment).
  python3 -W ignore experiments/novelty/make_multi_tb.py --case fast --ns "${NS:-2}" --wbits "${WBITS:-8}" --out build/multi_fast >/dev/null
  EXTRA="trm_multi.cpp tb_multi.cpp build/multi_fast"
elif [ "$TOP" = aig_check ]; then
  # Logic-synthesis checker (branch larger, LS1)
  python3 experiments/logicsyn/make_aig_tb.py build/aig_vec >/dev/null
  EXTRA="aig_check.cpp tb_aig.cpp build/aig_vec"
elif [ "${TOP#top_delta}" != "$TOP" ] || [ "${TOP#top_dense}" != "$TOP" ]; then
  EXTRA="experiments/delta_feasibility/delta_top.cpp experiments/delta_feasibility/tb_delta.cpp build/vectors"
else
  EXTRA=""
fi
COPYFILE_DISABLE=1 tar --no-xattrs -cf - --exclude third_party --exclude .git --exclude 'build/hls_*' --exclude 'build/tb_*' --exclude build/model_full --exclude build/data --exclude build/extA --exclude 'build/multi_real*' --exclude reports . |
  ssh $SSH_OPTS "$HOST" "mkdir -p $REMOTE_DIR && cd $REMOTE_DIR && tar xf -"

ssh $SSH_OPTS "$HOST" "cd $REMOTE_DIR && env EXTRA_CFLAGS='$EXTRA_CFLAGS' bash scripts/vitis_run.sh $TOP '$STEPS' $EXTRA" || rc=$?

mkdir -p "reports/$REPORT"
ssh $SSH_OPTS "$HOST" "cd $REMOTE_DIR/build && tar cf - hls_$TOP.log hls_$TOP/sol1/syn/report hls_$TOP/sol1/impl/report" | tar xf - -C "reports/$REPORT" 2>/dev/null || true
echo "reports copied to reports/$REPORT"
exit ${rc:-0}
