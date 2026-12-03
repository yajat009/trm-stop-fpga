// Multi-slot TRM accelerator (novelty study P2, Claude, 2026-12-02).
//
// NS independent puzzle states ("slots") share one weight stream: each
// weight word read from URAM is multiplied with the inputs of all NS slots
// in the same cycle, so the engine does NS * MV_PE MACs per cycle with the
// weight bandwidth of one slot. Every slot is bit-exact with the int8
// golden model (golden/trm_model.py IntTRM).
//
// Each slot has its own stop unit. After every round, a slot whose stop
// unit fires leaves and the refill controller loads the next job from the
// job queue into it. A job carries a group id and a Sudoku symmetry
// (digit map and cell map). In race mode, when one slot certifies (exact
// checker passes), every other slot of the same group is stopped as well,
// and jobs of that group still in the queue are skipped. The answer is
// mapped back through the inverse symmetry before it is written out.
#pragma once
#include "stop_unit.h"
#include "trm_config.h"
#include "trm_types.h"

#ifdef TRM_NS
constexpr int NS = TRM_NS;
#else
constexpr int NS = 2;
#endif
// Positions (channel mixing) or channels (token mixing) per slot that share
// one weight fetch (novelty N4). PP = 1 is the plain multi-slot engine.
#ifdef TRM_PP
constexpr int PP = TRM_PP;
#else
constexpr int PP = 1;
#endif
constexpr int NL = NS * PP;  // matvec lanes
static_assert(256 % PP == 0, "PP must divide D");

namespace trm {

constexpr int ML_PAD = 128;                       // token-mix input padded to a multiple of MV_PE
constexpr int JOB_WORDS = 1 + CELLS + 10 + CELLS;  // group, puzzle, digit map, cell map
constexpr int RES_WORDS = 4 + CELLS;               // job index, reason, rounds, q_halt, answer
constexpr int MAX_JOBS = 1 << 16;

enum MultiMode { MM_LOAD = 0, MM_RUN = 1 };
enum Reason { R_CERT = 1, R_STOP = 2, R_KILLED = 3 };  // certified, stop rule or budget, stopped by a sibling

struct MultiCfg {
  ap_uint<5> n_sup;  // round budget per job
  ap_uint<3> t_rec;  // recursions per round (3)
  ap_uint<4> n_lat;  // latent updates per recursion (6)
  StopCfg stop;      // per-slot stop unit rule
  bool race;         // stop the other slots of a group when one certifies
};

struct MultiStats {
  ap_uint<32> steps;        // lockstep rounds run by the engine
  ap_uint<32> slot_rounds;  // rounds run by occupied slots
  ap_uint<32> results;      // result records written
};

int trm_multi_param_words();

}  // namespace trm

// jobs: n_jobs records of JOB_WORDS words. In race mode, the copies of one
// group must be queued next to each other (contiguous group ids): the
// controller remembers only the last NS certified groups when it skips
// queued copies. With contiguous groups this is exact, because only the most
// recently loaded group can still have copies in the queue. The host (and
// ref_controller.py, tb_multi.cpp) checks this order. res: one record of RES_WORDS
// words per job, in the order the jobs leave their slots.
void trm_multi(int mode, const ap_int<32>* wmem, const ap_uint<32>* jobs, int n_jobs,
               ap_uint<32>* res, const trm::MultiCfg& cfg, trm::MultiStats& st);
