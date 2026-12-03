// Exact Sudoku checker plus violation counter (novelty study P3, Claude, 2026-12-02).
// viol = number of the 27 units (rows, columns, boxes) whose 9-bit digit mask is
// not 0x1FF: a popcount over the masks the checker already builds.
// Mirrors trm_int.sudoku_check and trm_int.sudoku_violations.
#pragma once
#include "trm_types.h"
namespace trm {

inline void sudoku_check_viol(const digit_t grid[81], const digit_t clues[81], bool& ok,
                              ap_uint<5>& viol) {
  ap_uint<9> row[9], col[9], box[9];
#pragma HLS ARRAY_PARTITION variable = row complete
#pragma HLS ARRAY_PARTITION variable = col complete
#pragma HLS ARRAY_PARTITION variable = box complete
  for (int k = 0; k < 9; ++k) {
#pragma HLS UNROLL
    row[k] = 0; col[k] = 0; box[k] = 0;
  }
  bool good = true;
cells:
  for (int r = 0; r < 9; ++r) {
    for (int c = 0; c < 9; ++c) {
#pragma HLS PIPELINE II = 1
      int i = r * 9 + c;
      int b = (r / 3) * 3 + c / 3;
      digit_t d = grid[i];
      if (d < 1 || d > 9) {
        good = false;
      } else {
        ap_uint<9> bit = ap_uint<9>(1) << (d - 1);
        row[r] |= bit; col[c] |= bit; box[b] |= bit;
        if (clues[i] != 0 && clues[i] != d) good = false;
      }
    }
  }
  ap_uint<5> v = 0;
fin:
  for (int k = 0; k < 9; ++k) {
#pragma HLS UNROLL
    v += (row[k] != 0x1FF) + (col[k] != 0x1FF) + (box[k] != 0x1FF);
  }
  ok = good && v == 0;
  viol = v;
}

}  // namespace trm
