// RMSNorm over N int16 values (any N) with a 768-entry rsqrt ROM and a scalar
// gain g = sqrt(N) / s_out * 2^gshift. Mirrors trm_int.rmsnorm.
#pragma once
#include "requant.h"
#include "rsqrt_lut.h"
namespace trm {

typedef ap_int<24> gain_t;

template <int N>
void rmsnorm(const q16_t x[N], gain_t g, shift_t gshift, q16_t out[N]) {
  long long ss = 0;
sq:
  for (int j = 0; j < N; ++j) {
#pragma HLS PIPELINE II = 1
    long long v = x[j];
    ss += v * v;
  }
  if (ss == 0) {
  zero:
    for (int j = 0; j < N; ++j) {
#pragma HLS PIPELINE II = 1
      out[j] = 0;
    }
    return;
  }
  int e = 0;
msb:
  for (int b = 0; b < 48; ++b) {
#pragma HLS UNROLL
    if ((ss >> b) & 1) e = b;
  }
  const int k = e & ~1;
  const long long m = (k >= 8) ? (ss >> (k - 8)) : (ss << (8 - k));
  const long long rg = (long long)RSQRT_LUT[(int)m - 256] * (long long)g;
  const int sh = 15 + (int)gshift + (k >> 1);
scale:
  for (int j = 0; j < N; ++j) {
#pragma HLS PIPELINE II = 1
    out[j] = sat<16>(rshift_round((long long)x[j] * rg, sh));
  }
}

}  // namespace trm
