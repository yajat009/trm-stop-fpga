#pragma once
#include "trm_config.h"
#include "trm_types.h"
#include "stop_unit.h"
#include "rmsnorm.h"
#include "swiglu.h"

void top_matvec(const trm::q8_t W[trm::CH_HID][trm::D], const trm::q8_t x[trm::D],
                trm::acc_t y[trm::CH_HID]);
void top_rmsnorm(const trm::q16_t x[trm::D], trm::gain_t g, trm::shift_t gshift,
                 trm::q16_t out[trm::D]);
void top_rmsnorm_tok(const trm::q16_t x[trm::L], trm::gain_t g, trm::shift_t gshift,
                     trm::q16_t out[trm::L]);
void top_swiglu(const trm::q8_t x[trm::D], const trm::q8_t Wg[trm::CH_HID][trm::D],
                const trm::q8_t Wu[trm::CH_HID][trm::D], const trm::q8_t Wd[trm::D][trm::CH_HID],
                const trm::q8_t silu_lut[256], const trm::mult_t mg[trm::CH_HID],
                const trm::mult_t mu[trm::CH_HID], const trm::mult_t md[trm::D],
                const trm::SwiGluQ& q, trm::q16_t out[trm::D]);
bool top_sudoku_check(const trm::digit_t grid[81], const trm::digit_t clues[81]);
bool top_stop_unit(const trm::StopCfg& cfg, ap_uint<5> rnd, trm::acc_t q_halt, bool same_as_prev,
                   bool check_ok, ap_uint<5>& stable_cnt);
