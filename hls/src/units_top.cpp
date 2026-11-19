// Synthesizable top functions for each datapath unit. One Vitis HLS solution
// per top (see scripts/hls_unit.tcl). Interfaces are the HLS defaults for now;
// AXI wrappers come with the full accelerator top.
#include "trm_config.h"
#include "matvec.h"
#include "requant.h"
#include "rmsnorm.h"
#include "stop_unit.h"
#include "sudoku_check.h"
#include "swiglu.h"
#include "units_top.h"

using namespace trm;

void top_matvec(const q8_t W[CH_HID][D], const q8_t x[D], acc_t y[CH_HID]) {
#pragma HLS ARRAY_PARTITION variable = W type = cyclic factor = MV_PE dim = 2
#pragma HLS ARRAY_PARTITION variable = x type = cyclic factor = MV_PE
  matvec<D, CH_HID, MV_PE>(W, x, y);
}

void top_rmsnorm(const q16_t x[D], gain_t g, shift_t gshift, q16_t out[D]) {
  rmsnorm<D>(x, g, gshift, out);
}

void top_rmsnorm_tok(const q16_t x[L], gain_t g, shift_t gshift, q16_t out[L]) {
  rmsnorm<L>(x, g, gshift, out);
}

void top_swiglu(const q8_t x[D], const q8_t Wg[CH_HID][D], const q8_t Wu[CH_HID][D],
                const q8_t Wd[D][CH_HID], const q8_t silu_lut[256], const mult_t mg[CH_HID],
                const mult_t mu[CH_HID], const mult_t md[D], const SwiGluQ& q, q16_t out[D]) {
#pragma HLS ARRAY_PARTITION variable = x type = cyclic factor = MV_PE
#pragma HLS ARRAY_PARTITION variable = Wg type = cyclic factor = MV_PE dim = 2
#pragma HLS ARRAY_PARTITION variable = Wu type = cyclic factor = MV_PE dim = 2
#pragma HLS ARRAY_PARTITION variable = Wd type = cyclic factor = MV_PE dim = 2
  swiglu<D, D, CH_HID, MV_PE>(x, Wg, Wu, Wd, silu_lut, mg, mu, md, q, out);
}

bool top_sudoku_check(const digit_t grid[81], const digit_t clues[81]) {
  return sudoku_check(grid, clues);
}

bool top_stop_unit(const StopCfg& cfg, ap_uint<5> rnd, acc_t q_halt, bool same_as_prev,
                   bool check_ok, ap_uint<5>& stable_cnt) {
  return stop_decide(cfg, rnd, q_halt, same_as_prev, check_ok, stable_cnt);
}
