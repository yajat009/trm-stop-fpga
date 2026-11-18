// int8 x int8 -> int32 matrix-vector engine: y = W x.
// PE multiplies per cycle; callers partition W (dim 2) and x cyclically by PE.
#pragma once
#include "trm_types.h"
namespace trm {

template <int IN, int OUT, int PE>
void matvec(const q8_t W[OUT][IN], const q8_t x[IN], acc_t y[OUT]) {
  static_assert(IN % PE == 0, "IN must be a multiple of PE");
  constexpr int STEPS = IN / PE;
  acc_t acc = 0;
  // One flattened pipeline over (row, chunk) so the next row starts while the
  // previous one drains: OUT * IN / PE cycles plus the pipeline depth.
flat:
  for (int t = 0; t < OUT * STEPS; ++t) {
#pragma HLS PIPELINE II = 1
    const int o = t / STEPS;
    const int i0 = (t % STEPS) * PE;
    acc_t part = 0;
  mac:
    for (int p = 0; p < PE; ++p) {
#pragma HLS UNROLL
      part += W[o][i0 + p] * x[i0 + p];
    }
    acc_t sum = (i0 == 0 ? acc_t(0) : acc) + part;
    acc = sum;
    if (i0 == IN - PE) y[o] = sum;
  }
}

}  // namespace trm
