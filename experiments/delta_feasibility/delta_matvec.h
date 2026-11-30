// Feasibility probe (throwaway): delta encoder + column-update matvec.
#pragma once
#include "trm_types.h"
namespace trm {

typedef ap_int<9> delta_t;    // int8 - int8 fits in 9 bits
typedef ap_uint<10> index_t;

// Compare x with the last value sent per input. Changes with |d| > thr are
// emitted as (index, delta) and become the new last-sent value. Smaller
// changes are held back, so they still count when they add up.
template <int IN>
int delta_encode(const q8_t x[IN], q8_t last[IN], ap_uint<8> thr, index_t idx[IN],
                 delta_t dv[IN]) {
  int n = 0;
enc:
  for (int i = 0; i < IN; ++i) {
#pragma HLS PIPELINE II = 1
    delta_t d = delta_t(x[i]) - delta_t(last[i]);
    ap_uint<9> ad = d < 0 ? ap_uint<9>(-d) : ap_uint<9>(d);
    if (ad > thr) {
      idx[n] = i;
      dv[n] = d;
      last[i] = x[i];
      ++n;
    }
  }
  return n;
}

// y[o] += sum over emitted inputs k of WT[idx[k]][o] * dv[k].
// WT is the transposed weight matrix, so the OUT weights of one input are
// contiguous (one wide word per PE outputs). Cost: n * OUT / PE cycles.
template <int IN, int OUT, int PE>
void delta_matvec(const q8_t WT[IN][OUT], const index_t idx[IN], const delta_t dv[IN], int n,
                  acc_t y[OUT]) {
  constexpr int STEPS = OUT / PE;
  static_assert(OUT % PE == 0, "OUT must be a multiple of PE");
  static_assert(STEPS >= 2, "need at least two output chunks");
upd:
  for (int t = 0; t < n * STEPS; ++t) {
#pragma HLS LOOP_TRIPCOUNT min = 0 max = IN * STEPS avg = IN * STEPS / 4
#pragma HLS PIPELINE II = 1
// Chunk o0 is written again only STEPS iterations later.
#pragma HLS DEPENDENCE variable = y type = inter direction = RAW distance = STEPS dependent = true
    const int k = t / STEPS;
    const int o0 = (t % STEPS) * PE;
    const index_t i = idx[k];
    const delta_t d = dv[k];
  pe:
    for (int p = 0; p < PE; ++p) {
#pragma HLS UNROLL
      y[o0 + p] += WT[i][o0 + p] * d;
    }
  }
}

}  // namespace trm
