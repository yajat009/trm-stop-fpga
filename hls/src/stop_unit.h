// Stop unit: picks one of five stopping rules after each supervision round.
#pragma once
#include "trm_config.h"
#include "trm_types.h"
namespace trm {

enum StopRule { RULE_FULL = 0, RULE_FIXED = 1, RULE_HALT = 2, RULE_STABLE = 3, RULE_CHECK = 4 };

struct StopCfg {
  ap_uint<3> rule;
  ap_uint<5> k;          // fixed budget
  acc_t halt_thresh;     // stop when q_halt > thresh
  ap_uint<5> stable_n;   // stop after this many unchanged-answer rounds
};

// rnd is 1-based; stable_cnt is the unit's state register; every rule also
// stops at the round budget n_sup.
inline bool stop_decide(const StopCfg& cfg, ap_uint<5> rnd, acc_t q_halt, bool same_as_prev,
                        bool check_ok, ap_uint<5>& stable_cnt, ap_uint<5> n_sup = N_SUP) {
#pragma HLS INLINE
  if (!same_as_prev)
    stable_cnt = 0;
  else if (stable_cnt != 31)
    stable_cnt = stable_cnt + 1;
  bool stop;
  switch ((int)cfg.rule) {
    case RULE_FIXED:  stop = rnd >= cfg.k; break;
    case RULE_HALT:   stop = q_halt > cfg.halt_thresh; break;
    case RULE_STABLE: stop = stable_cnt >= cfg.stable_n; break;
    case RULE_CHECK:  stop = check_ok; break;
    default:          stop = false; break;
  }
  return stop || rnd >= n_sup;
}

// Halting head: q = wq . z0 + bias over the first position's state.
template <int DIM>
acc_t halt_logit(const q8_t z0[DIM], const q8_t wq[DIM], acc_t bias) {
  acc_t acc = bias;
dot:
  for (int j = 0; j < DIM; ++j) {
#pragma HLS PIPELINE II = 1
    acc += z0[j] * wq[j];
  }
  return acc;
}

}  // namespace trm
