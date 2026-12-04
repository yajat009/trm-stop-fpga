// Exact checker for the logic-synthesis task (branch larger, LS1). Claude, 2026-12-04.
// Simulates an AIG of up to G two-input AND gates over all 2^k input rows at
// once (one 64-bit word holds the whole truth table for k <= 6) and compares
// it with the target. Literal = 2 * node + complement; node 0 = constant 0,
// nodes 1..k = inputs, node k + 1 + j = gate j; gate j may use nodes < k + 1 + j.
// Same rule as experiments/logicsyn/ls.py check(); one gate per cycle.
#include <ap_int.h>

constexpr int AIG_G = 24;
constexpr int AIG_NODES = 1 + 6 + AIG_G;
typedef ap_uint<64> word_t;
typedef ap_uint<6> lit_t;

static word_t var_word(int i) {
  // x_i over the 64 rows r = 0..63 (bit r of the word): standard truth-table patterns
  static const unsigned long long P[6] = {0xAAAAAAAAAAAAAAAAULL, 0xCCCCCCCCCCCCCCCCULL, 0xF0F0F0F0F0F0F0F0ULL,
                                          0xFF00FF00FF00FF00ULL, 0xFFFF0000FFFF0000ULL, 0xFFFFFFFF00000000ULL};
  return word_t(P[i]);
}

bool aig_check(word_t target, const lit_t lits[2 * AIG_G + 1], ap_uint<3> k) {
#pragma HLS INTERFACE s_axilite port = target
#pragma HLS INTERFACE s_axilite port = k
#pragma HLS INTERFACE s_axilite port = lits
#pragma HLS INTERFACE s_axilite port = return
#pragma HLS ARRAY_PARTITION variable = lits complete
  const int rows = 1 << (int)k;
  const word_t M = rows == 64 ? word_t(~0ULL) : word_t((1ULL << rows) - 1);
  word_t v[AIG_NODES];
#pragma HLS ARRAY_PARTITION variable = v complete
  bool ok = true;
init:
  for (int n = 0; n < AIG_NODES; ++n) {
#pragma HLS UNROLL
    v[n] = (n >= 1 && n <= (int)k) ? word_t(var_word(n - 1) & M) : word_t(0);
  }
gates:
  for (int j = 0; j < AIG_G; ++j) {
#pragma HLS PIPELINE II = 1
    const int self = (int)k + 1 + j;
    const int a = lits[2 * j] >> 1, b = lits[2 * j + 1] >> 1;
    ok &= a < self && b < self;
    const word_t va = v[a < AIG_NODES ? a : 0] ^ (lits[2 * j][0] ? M : word_t(0));
    const word_t vb = v[b < AIG_NODES ? b : 0] ^ (lits[2 * j + 1][0] ? M : word_t(0));
    v[self < AIG_NODES ? self : 0] = va & vb;
  }
  const int o = lits[2 * AIG_G] >> 1;
  ok &= o < (int)k + 1 + AIG_G;
  const word_t out = v[o < AIG_NODES ? o : 0] ^ (lits[2 * AIG_G][0] ? M : word_t(0));
  return ok && out == (target & M);
}
