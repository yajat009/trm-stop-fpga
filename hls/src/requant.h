// Saturating, round-half-up requantization. Mirrors golden/trm_int.py.
#pragma once
#include "trm_types.h"
namespace trm {

template <int W>
inline ap_int<W> sat(long long v) {
#pragma HLS INLINE
  const long long hi = (1LL << (W - 1)) - 1;
  const long long lo = -(1LL << (W - 1));
  return ap_int<W>(v > hi ? hi : (v < lo ? lo : v));
}

// (v + 2^(s-1)) >> s, arithmetic. Requires s >= 1.
inline long long rshift_round(long long v, int s) {
#pragma HLS INLINE
  return (v + (1LL << (s - 1))) >> s;
}

template <int W>
inline ap_int<W> requant(acc_t acc, mult_t m, shift_t s) {
#pragma HLS INLINE
  long long p = (long long)acc * (long long)m;
  return sat<W>(rshift_round(p, (int)s));
}

}  // namespace trm
