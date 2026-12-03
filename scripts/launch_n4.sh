#!/bin/bash
# Novelty N4: synthesis + place-and-route of three multi-position engines on
# balboa (Claude, 2026-12-03). Needs the UCI VPN off campus.
#   pe32_ns1_pp8      as coded (one MAC array per call site), model: 880 DSP, 107 ms/round @200 MHz
#   pe64_ns1_pp8_sh   shared MAC array (-DTRM_SHARED),      model: 440 DSP,  63 ms/round
#   pe64_ns1_pp16_sh  shared MAC array,                      model: 880 DSP,  35 ms/round
# Model numbers are estimates from experiments/novelty/n4_cycle_model.py.
cd "$(dirname "$0")/.."
export SSH_OPTS=${SSH_OPTS:-}  # e.g. "-J hpc3" without the VPN
mkdir -p build/hlslogs
for cfg in "32 8 0" "64 8 1" "64 16 1"; do
  set -- $cfg; PE=$1; PP=$2; SH=$3
  NAME=pe${PE}_ns1_pp${PP}; FL="-DTRM_NS=1 -DTRM_MV_PE=$PE -DTRM_PP=$PP"
  if [ "$SH" = 1 ]; then NAME=${NAME}_sh; FL="$FL -DTRM_SHARED"; fi
  NS=1 EXTRA_CFLAGS="$FL" REMOTE_DIR=trm-multi-$NAME REPORT=trm_multi_$NAME \
    scripts/remote_hls.sh trm_multi "csim synth impl" > build/hlslogs/$NAME.out 2>&1 &
  sleep 40
done
wait
