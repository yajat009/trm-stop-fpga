// Unit top for the checker + violation counter (synthesis cost of P3).
#include "check_viol.h"
using namespace trm;
void top_check_viol(const digit_t grid[81], const digit_t clues[81], bool& ok, ap_uint<5>& viol) {
  sudoku_check_viol(grid, clues, ok, viol);
}
