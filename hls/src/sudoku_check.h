// Exact Sudoku checker: 27 nine-bit masks plus a clue check.
#pragma once
#include "trm_types.h"
namespace trm {

inline bool sudoku_check(const digit_t grid[81], const digit_t clues[81]) {
  ap_uint<9> row[9], col[9], box[9];
#pragma HLS ARRAY_PARTITION variable = row complete
#pragma HLS ARRAY_PARTITION variable = col complete
#pragma HLS ARRAY_PARTITION variable = box complete
init:
  for (int k = 0; k < 9; ++k) {
#pragma HLS UNROLL
    row[k] = 0; col[k] = 0; box[k] = 0;
  }
  bool ok = true;
cells:
  for (int r = 0; r < 9; ++r) {
    for (int c = 0; c < 9; ++c) {
#pragma HLS PIPELINE II = 1
      int i = r * 9 + c;
      int b = (r / 3) * 3 + c / 3;
      digit_t d = grid[i];
      if (d < 1 || d > 9) {
        ok = false;
      } else {
        ap_uint<9> bit = ap_uint<9>(1) << (d - 1);
        row[r] |= bit; col[c] |= bit; box[b] |= bit;
        if (clues[i] != 0 && clues[i] != d) ok = false;
      }
    }
  }
fin:
  for (int k = 0; k < 9; ++k) {
#pragma HLS UNROLL
    if (row[k] != 0x1FF || col[k] != 0x1FF || box[k] != 0x1FF) ok = false;
  }
  return ok;
}

}  // namespace trm
