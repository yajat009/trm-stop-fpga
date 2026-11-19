// Full TRM accelerator top. Mirrors golden/trm_model.py IntTRM bit for bit.
#pragma once
#include "stop_unit.h"
#include "trm_config.h"
#include "trm_types.h"

namespace trm {

constexpr int L_PAD = 128;  // token-mix input padded to a multiple of MV_PE

enum Mode {
  MODE_LOAD = 0,         // copy the parameter stream from wmem into on-chip memory
  MODE_SOLVE = 1,        // init from puzzle, run rounds until the stop unit fires
  MODE_FIRST_ROUND = 2,  // host-controlled: init from puzzle and run one round
  MODE_NEXT_ROUND = 3    // host-controlled: run one more round from the kept state
};

struct RunCfg {
  ap_uint<5> n_sup;  // round budget (16)
  ap_uint<3> t_rec;  // recursions per round (3)
  ap_uint<4> n_lat;  // latent updates per recursion (6)
  StopCfg stop;
};

struct RunOut {
  ap_uint<5> rounds;  // rounds run so far for this puzzle
  acc_t q_halt;       // halting logit after the last round
  bool same_as_prev;  // answer unchanged from the previous round
  bool check_ok;      // exact Sudoku checker passed
  bool stop;          // stop unit decision after the last round
};

// Number of 32-bit words in the parameter stream (see trm_load in trm_model.cpp).
int trm_param_words();

}  // namespace trm

void trm_top(int mode, const ap_int<32>* wmem, const trm::digit_t puzzle[trm::CELLS],
             const trm::RunCfg& cfg, trm::digit_t answer[trm::CELLS], trm::RunOut& out);
