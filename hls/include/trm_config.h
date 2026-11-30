// Model and datapath dimensions. See docs/numerics.md.
#pragma once
namespace trm {
constexpr int D        = 256;  // hidden size (reduced model, fits in URAM)
constexpr int CELLS    = 81;   // Sudoku cells
constexpr int PUZ_EMB  = 16;   // puzzle-embedding positions
constexpr int L        = CELLS + PUZ_EMB;  // 97 sequence positions
constexpr int TOK_HID  = 512;  // token-mixing SwiGLU width (97 -> 512 -> 97)
constexpr int CH_HID   = 768;  // channel-mixing SwiGLU width (256 -> 768 -> 256)
constexpr int VOCAB    = 11;   // 0 pad, 1 blank, 2..10 digits 1..9
constexpr int N_LAYERS = 2;
constexpr int N_SUP    = 16;   // supervision rounds (max)
constexpr int T_REC    = 3;    // recursions per round
constexpr int N_LAT    = 6;    // latent updates per recursion
#ifdef TRM_MV_PE  // design-space sweep: -DTRM_MV_PE=64 (scripts/sweep_pe.sh)
constexpr int MV_PE    = TRM_MV_PE;
#else
constexpr int MV_PE    = 32;   // int8 MACs per cycle per matvec engine (tunable)
#endif
}  // namespace trm
