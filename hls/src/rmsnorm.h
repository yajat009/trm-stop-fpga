// RMSNorm over D int16 values with a 768-entry rsqrt ROM. Mirrors trm_int.rmsnorm.
#pragma once
#include "requant.h"
#include "rsqrt_lut.h"
namespace trm {

template <int D>
void rmsnorm(const q16_t x[D], const q16_t g[D], shift_t gshift, q16_t out[D]) {
  static_assert((D & (D - 1)) == 0, "D must be a power of two");
  static_assert((__builtin_ctz(D) & 1) == 0, "log2(D) must be even");
  constexpr int LOGD = __builtin_ctz(D);
  long long sumsq = 0;
sq:
  for (int j = 0; j < D; ++j) {
#pragma HLS PIPELINE II = 1
    long long v = x[j];
    sumsq += v * v;
  }
  unsigned long long mean = (unsigned long long)sumsq;  // sum of squares
  if (mean == 0) {
  zero:
    for (int j = 0; j < D; ++j) out[j] = 0;
    return;
  }
  int e = 0;
msb:
  for (int b = 0; b < 48; ++b) {
#pragma HLS UNROLL
    if ((mean >> b) & 1) e = b;
  }
  int k = e & ~1;
  unsigned long long m = (k >= 8) ? (mean >> (k - 8)) : (mean << (8 - k));
  long long r = RSQRT_LUT[(int)m - 256];
  int sh = 15 + (int)gshift + (k >> 1) - (LOGD >> 1);
scale:
  for (int j = 0; j < D; ++j) {
#pragma HLS PIPELINE II = 1
    long long p = (long long)x[j] * r * (long long)g[j];
    out[j] = sat<16>(rshift_round(p, sh));
  }
}

}  // namespace trm
