// Multi-slot TRM accelerator. See trm_multi.h. Bit-exact per slot with
// golden/trm_model.py (IntTRM); the controller matches
// experiments/novelty/sched_sim.py (reference_controller).
#include "trm_multi.h"

#include "requant.h"
#include "rsqrt_lut.h"
#include "sudoku_check.h"

using namespace trm;

typedef ap_int<24> gain_t;

// ---------------------------------------------------------------------------
// Parameters (same stream order as trm_top, so the same params.txt loads).
// ---------------------------------------------------------------------------
#ifdef TRM_W4
typedef ap_int<4> wq_t;  // int4 weights (values -7..7), novelty P5: half the weight memory
#else
typedef q8_t wq_t;
#endif
#ifndef TRM_WS
static wq_t tokWg[N_LAYERS][TOK_HID][ML_PAD], tokWu[N_LAYERS][TOK_HID][ML_PAD];
static wq_t tokWd[N_LAYERS][L][TOK_HID];
static wq_t chWg[N_LAYERS][CH_HID][D], chWu[N_LAYERS][CH_HID][D], chWd[N_LAYERS][D][CH_HID];
#else
// S1 / L3 (TeLLMe address mapping): all SwiGLU weights in one store of
// MV_PE-wide words, row-major per matrix, at fixed offsets. One read port
// feeds the array; no multiplexer between six memories.
constexpr int WS_TW = (TOK_HID * ML_PAD) / MV_PE;  // words of tok Wg (= tok Wu)
constexpr int WS_TDW = (L * TOK_HID) / MV_PE;      // words of tok Wd
constexpr int WS_CW = (CH_HID * D) / MV_PE;        // words of ch Wg (= Wu = Wd)
constexpr int WS_LW = 2 * WS_TW + WS_TDW + 3 * WS_CW;  // words per layer
static wq_t wAll[N_LAYERS * WS_LW][MV_PE];
inline int ws_base(bool tok, int m, int l) {
#pragma HLS INLINE
  return l * WS_LW + (tok ? m * WS_TW : 2 * WS_TW + WS_TDW + m * WS_CW);
}
#endif
static q8_t tokLut[N_LAYERS][NL][256], chLut[N_LAYERS][NL][256];  // one copy per lane (one read port each)
#ifdef TRM_WS
#ifdef TRM_WS_E
constexpr int WS_E = TRM_WS_E;  // epilogue lanes (LUT saver): T / WS_E cycles per stream
#else
constexpr int WS_E = MV_PE >= 32 ? 8 : MV_PE;  // S1: shared rescaling units at T >= 32
#endif
static_assert(MV_PE % WS_E == 0, "WS_E must divide T");
static q8_t wsLut[2][N_LAYERS][WS_E][256];  // TRM_WS: one SiLU LUT copy per epilogue lane
#endif
static mult_t tokMg[N_LAYERS][TOK_HID], tokMu[N_LAYERS][TOK_HID], tokMd[N_LAYERS][L];
static mult_t chMg[N_LAYERS][CH_HID], chMu[N_LAYERS][CH_HID], chMd[N_LAYERS][D];
struct SQ {
  mult_t mh;
  shift_t sg, su, sh, sd;
  mult_t m_in;
  shift_t s_in;
  ap_uint<4> rsh;
};
static SQ tokQ[N_LAYERS], chQ[N_LAYERS];
static q16_t embW[NS][VOCAB][D], puzW[NS][PUZ_EMB][D];  // one copy per slot: x is rebuilt on the fly
static q16_t yInit[D], zInit[D];
static q8_t lmW[VOCAB][D], qW[D];
static acc_t qBias;
static mult_t mHead;
static shift_t sHead;
static gain_t gTok, gCh;
static shift_t gShift;

// Slot state. x and y + x are not stored: x comes from the clues and the
// embedding tables, which saves two 97 x 256 int16 arrays per slot.
#ifdef TRM_WS2
static q16_t S2[2][NS][L][D];  // S1: y = S2[0], z = S2[1]; the half is an address bit, not a multiplexer
#else
static q16_t Y[NS][L][D], Z[NS][L][D];
#endif
static digit_t clues[NS][CELLS], prevAns[NS][CELLS], invPerm[NS][10];
static ap_uint<7> srcMap[NS][CELLS];  // cell map of the job symmetry (0..80)
static ap_uint<5> roundNo[NS], stableCnt[NS];
static bool active[NS];
static ap_uint<16> group[NS];
static ap_uint<17> jobIdx[NS];

namespace {

struct Reader {
  const ap_int<32>* w;
  int p;
  ap_int<32> next() { return w[p++]; }
};

template <typename T, int A>
void ld(Reader& r, T a[A]) {
  for (int i = 0; i < A; ++i) {
#pragma HLS PIPELINE II = 1
    a[i] = r.next();
  }
}

template <typename T, int A, int B>
void ld(Reader& r, T a[A][B]) {
  for (int i = 0; i < A; ++i)
    for (int j = 0; j < B; ++j) {
#pragma HLS PIPELINE II = 1
      a[i][j] = r.next();
    }
}

// One stream value written to all NS copies.
template <int A, int B>
void ld_rep(Reader& r, q16_t a[NS][A][B]) {
  for (int i = 0; i < A; ++i)
    for (int j = 0; j < B; ++j) {
#pragma HLS PIPELINE II = 1
      q16_t v = r.next();
      for (int s = 0; s < NS; ++s) a[s][i][j] = v;
    }
}

void ld_lut(Reader& r, q8_t a[NL][256]) {
  for (int i = 0; i < 256; ++i) {
#pragma HLS PIPELINE II = 1
    q8_t v = r.next();
    for (int s = 0; s < NL; ++s) a[s][i] = v;
  }
}

#ifdef TRM_WS
template <int A, int B>
void ld_w(Reader& r, int base) {
  for (int i = 0; i < A; ++i)
    for (int j = 0; j < B; ++j) {
#pragma HLS PIPELINE II = 1
      wAll[base + i * (B / MV_PE) + j / MV_PE][j % MV_PE] = r.next();
    }
}
#endif

void ld_q(Reader& r, SQ& q) {
  q.mh = r.next(); q.sg = r.next(); q.su = r.next(); q.sh = r.next(); q.sd = r.next();
  q.m_in = r.next(); q.s_in = r.next(); q.rsh = r.next();
}

void load_params(const ap_int<32>* wmem) {
  Reader r{wmem, 0};
  ld_rep<VOCAB, D>(r, embW);
  ld_rep<PUZ_EMB, D>(r, puzW);
  ld<q16_t, D>(r, yInit);
  ld<q16_t, D>(r, zInit);
  ld<q8_t, VOCAB, D>(r, lmW);
  ld<q8_t, D>(r, qW);
  qBias = r.next(); mHead = r.next(); sHead = r.next();
  gTok = r.next(); gCh = r.next(); gShift = r.next();
  for (int l = 0; l < N_LAYERS; ++l) {
#ifdef TRM_WS
    ld_w<TOK_HID, ML_PAD>(r, ws_base(true, 0, l));
    ld_w<TOK_HID, ML_PAD>(r, ws_base(true, 1, l));
    ld_w<L, TOK_HID>(r, ws_base(true, 2, l));
#else
    ld<wq_t, TOK_HID, ML_PAD>(r, tokWg[l]);
    ld<wq_t, TOK_HID, ML_PAD>(r, tokWu[l]);
    ld<wq_t, L, TOK_HID>(r, tokWd[l]);
#endif
    ld_lut(r, tokLut[l]);
#ifdef TRM_WS
    for (int i = 0; i < 256; ++i)
      for (int c = 0; c < WS_E; ++c) wsLut[0][l][c][i] = tokLut[l][0][i];
#endif
    ld<mult_t, TOK_HID>(r, tokMg[l]);
    ld<mult_t, TOK_HID>(r, tokMu[l]);
    ld<mult_t, L>(r, tokMd[l]);
    ld_q(r, tokQ[l]);
#ifdef TRM_WS
    ld_w<CH_HID, D>(r, ws_base(false, 0, l));
    ld_w<CH_HID, D>(r, ws_base(false, 1, l));
    ld_w<D, CH_HID>(r, ws_base(false, 2, l));
#else
    ld<wq_t, CH_HID, D>(r, chWg[l]);
    ld<wq_t, CH_HID, D>(r, chWu[l]);
    ld<wq_t, D, CH_HID>(r, chWd[l]);
#endif
    ld_lut(r, chLut[l]);
#ifdef TRM_WS
    for (int i = 0; i < 256; ++i)
      for (int c = 0; c < WS_E; ++c) wsLut[1][l][c][i] = chLut[l][0][i];
#endif
    ld<mult_t, CH_HID>(r, chMg[l]);
    ld<mult_t, CH_HID>(r, chMu[l]);
    ld<mult_t, D>(r, chMd[l]);
    ld_q(r, chQ[l]);
  }
}

// ---------------------------------------------------------------------------
// Multi-lane kernels. A lane is one input vector of a matvec. Lanes come
// from NS slots and, with TRM_PP > 1, from PP positions (channel mixing) or
// PP channels (token mixing) of the same slot (novelty N4: multi-position
// weight reuse). Each weight word read from URAM feeds NLN * PE MACs.
// ---------------------------------------------------------------------------

// y[n] = W x[n] for all lanes n.
template <int IN, int OUT, int PE, int NLN>
void matvec_multi(const wq_t W[OUT][IN], const q8_t x[NLN][IN], acc_t y[NLN][OUT]) {
  constexpr int STEPS = IN / PE;
  acc_t acc[NLN];
#pragma HLS ARRAY_PARTITION variable = acc complete
flat:
  for (int t = 0; t < OUT * STEPS; ++t) {
#pragma HLS PIPELINE II = 1
    const int o = t / STEPS;
    const int i0 = (t % STEPS) * PE;
  lanes:
    for (int s = 0; s < NLN; ++s) {
#pragma HLS UNROLL
      acc_t part = 0;
    mac:
      for (int p = 0; p < PE; ++p) {
#pragma HLS UNROLL
        part += W[o][i0 + p] * x[s][i0 + p];
      }
      acc_t sum = (i0 == 0 ? acc_t(0) : acc[s]) + part;
      acc[s] = sum;
      if (i0 == IN - PE) y[s][o] = sum;
    }
  }
}

template <int IN, int OUT, int HID, int NLN>
void swiglu_multi(const q8_t x[NLN][IN], const wq_t Wg[HID][IN], const wq_t Wu[HID][IN],
                  const wq_t Wd[OUT][HID], const q8_t lut[NLN][256], const mult_t mg[HID],
                  const mult_t mu[HID], const mult_t md[OUT], const SQ& q, q16_t out[NLN][OUT]) {
  acc_t gate[NLN][HID], up[NLN][HID], down[NLN][OUT];
  q8_t h[NLN][HID];
#pragma HLS ARRAY_PARTITION variable = gate dim = 1 complete
#pragma HLS ARRAY_PARTITION variable = up dim = 1 complete
#pragma HLS ARRAY_PARTITION variable = down dim = 1 complete
#pragma HLS ARRAY_PARTITION variable = h dim = 1 complete
#pragma HLS ARRAY_PARTITION variable = h dim = 2 type = cyclic factor = MV_PE
  matvec_multi<IN, HID, MV_PE, NLN>(Wg, x, gate);
  matvec_multi<IN, HID, MV_PE, NLN>(Wu, x, up);
act:
  for (int i = 0; i < HID; ++i) {
#pragma HLS PIPELINE II = 1
    for (int s = 0; s < NLN; ++s) {
#pragma HLS UNROLL
      q8_t g = requant<8>(gate[s][i], mg[i], q.sg);
      q8_t u = requant<8>(up[s][i], mu[i], q.su);
      acc_t v = lut[s][(int)g + 128] * u;
      h[s][i] = requant<8>(v, q.mh, q.sh);
    }
  }
  matvec_multi<HID, OUT, MV_PE, NLN>(Wd, h, down);
outq:
  for (int i = 0; i < OUT; ++i) {
#pragma HLS PIPELINE II = 1
    for (int s = 0; s < NLN; ++s) {
#pragma HLS UNROLL
      out[s][i] = requant<16>(down[s][i], md[i], q.sd);
    }
  }
}

// RMSNorm of NLN vectors at once; same arithmetic as rmsnorm.h / trm_int.rmsnorm.
template <int N, int NLN>
void rmsnorm_multi(const q16_t x[NLN][N], gain_t g, shift_t gshift, q16_t out[NLN][N]) {
  long long ss[NLN], rg[NLN];
  int sh[NLN];
  bool zero[NLN];
#pragma HLS ARRAY_PARTITION variable = ss complete
#pragma HLS ARRAY_PARTITION variable = rg complete
#pragma HLS ARRAY_PARTITION variable = sh complete
#pragma HLS ARRAY_PARTITION variable = zero complete
  for (int s = 0; s < NLN; ++s) {
#pragma HLS UNROLL
    ss[s] = 0;
  }
sq:
  for (int j = 0; j < N; ++j) {
#pragma HLS PIPELINE II = 1
    for (int s = 0; s < NLN; ++s) {
#pragma HLS UNROLL
      long long v = x[s][j];
      ss[s] += v * v;
    }
  }
fac:
  for (int s = 0; s < NLN; ++s) {
#pragma HLS UNROLL
    int e = 0;
    for (int b = 0; b < 48; ++b) {
#pragma HLS UNROLL
      if ((ss[s] >> b) & 1) e = b;
    }
    const int k = e & ~1;
    const long long m = (k >= 8) ? (ss[s] >> (k - 8)) : (ss[s] << (8 - k));
    zero[s] = ss[s] == 0;
    rg[s] = zero[s] ? 0LL : (long long)RSQRT_LUT[(int)m - 256] * (long long)g;
    sh[s] = 15 + (int)gshift + (k >> 1);
  }
scale:
  for (int j = 0; j < N; ++j) {
#pragma HLS PIPELINE II = 1
    for (int s = 0; s < NLN; ++s) {
#pragma HLS UNROLL
      out[s][j] = zero[s] ? q16_t(0) : sat<16>(rshift_round((long long)x[s][j] * rg[s], sh[s]));
    }
  }
}

inline q16_t res_shift(q16_t v, ap_uint<4> s) {
#pragma HLS INLINE
  return s == 0 ? v : q16_t(rshift_round((long long)v, (int)s));
}

#if !defined(TRM_SHARED) && !defined(TRM_WS)  // per-call-site datapath; TRM_SHARED / TRM_WS replace it
// Token mixing: PP channels d0..d0+PP-1 of every slot share each weight
// fetch (lane s*PP + k is channel d0 + k of slot s). D is a multiple of PP.
void tok_mix(q16_t H[NS][L][D], int l) {
  const SQ& q = tokQ[l];
tok_ch:
  for (int d0 = 0; d0 < D; d0 += PP) {
    q8_t a[NL][ML_PAD];
    q16_t t[NL][L], r[NL][L], o[NL][L];
#pragma HLS ARRAY_PARTITION variable = a dim = 1 complete
#pragma HLS ARRAY_PARTITION variable = a dim = 2 type = cyclic factor = MV_PE
#pragma HLS ARRAY_PARTITION variable = t dim = 1 complete
#pragma HLS ARRAY_PARTITION variable = r dim = 1 complete
#pragma HLS ARRAY_PARTITION variable = o dim = 1 complete
  gather:
    for (int p = 0; p < ML_PAD; ++p) {
#pragma HLS PIPELINE II = 1
      for (int s = 0; s < NS; ++s)
        for (int k = 0; k < PP; ++k) {
#pragma HLS UNROLL
          a[s * PP + k][p] = p < L ? requant<8>(acc_t(H[s][p][d0 + k]), q.m_in, q.s_in) : q8_t(0);
        }
    }
    swiglu_multi<ML_PAD, L, TOK_HID, NL>(a, tokWg[l], tokWu[l], tokWd[l], tokLut[l], tokMg[l],
                                         tokMu[l], tokMd[l], q, t);
  resid:
    for (int p = 0; p < L; ++p) {
#pragma HLS PIPELINE II = 1
      for (int s = 0; s < NS; ++s)
        for (int k = 0; k < PP; ++k) {
#pragma HLS UNROLL
          r[s * PP + k][p] = sat<16>((long long)res_shift(H[s][p][d0 + k], q.rsh) + (long long)t[s * PP + k][p]);
        }
    }
    rmsnorm_multi<L, NL>(r, gTok, gShift, o);
  scatter:
    for (int p = 0; p < L; ++p) {
#pragma HLS PIPELINE II = 1
      for (int s = 0; s < NS; ++s)
        for (int k = 0; k < PP; ++k) {
#pragma HLS UNROLL
          H[s][p][d0 + k] = o[s * PP + k][p];
        }
    }
  }
}

// Channel mixing: PP positions p0..p0+PP-1 of every slot share each weight
// fetch (lane s*PP + k is position p0 + k of slot s). The last group is
// partial when PP does not divide L: its spare lanes compute on a clamped
// position and their results are not written back.
void ch_mix(q16_t H[NS][L][D], int l) {
  const SQ& q = chQ[l];
ch_pos:
  for (int p0 = 0; p0 < L; p0 += PP) {
#pragma HLS LOOP_TRIPCOUNT min = (L + PP - 1) / PP max = (L + PP - 1) / PP
    q8_t a[NL][D];
    q16_t c[NL][D], r[NL][D], o[NL][D];
#pragma HLS ARRAY_PARTITION variable = a dim = 1 complete
#pragma HLS ARRAY_PARTITION variable = a dim = 2 type = cyclic factor = MV_PE
#pragma HLS ARRAY_PARTITION variable = c dim = 1 complete
#pragma HLS ARRAY_PARTITION variable = r dim = 1 complete
#pragma HLS ARRAY_PARTITION variable = o dim = 1 complete
  gather:
    for (int j = 0; j < D; ++j) {
#pragma HLS PIPELINE II = 1
      for (int s = 0; s < NS; ++s)
        for (int k = 0; k < PP; ++k) {
#pragma HLS UNROLL
          const int p = p0 + k < L ? p0 + k : L - 1;
          a[s * PP + k][j] = requant<8>(acc_t(H[s][p][j]), q.m_in, q.s_in);
        }
    }
    swiglu_multi<D, D, CH_HID, NL>(a, chWg[l], chWu[l], chWd[l], chLut[l], chMg[l], chMu[l], chMd[l],
                                   q, c);
  resid:
    for (int j = 0; j < D; ++j) {
#pragma HLS PIPELINE II = 1
      for (int s = 0; s < NS; ++s)
        for (int k = 0; k < PP; ++k) {
#pragma HLS UNROLL
          const int p = p0 + k < L ? p0 + k : L - 1;
          r[s * PP + k][j] = sat<16>((long long)res_shift(H[s][p][j], q.rsh) + (long long)c[s * PP + k][j]);
        }
    }
    rmsnorm_multi<D, NL>(r, gCh, gShift, o);
  scatter:
    for (int j = 0; j < D; ++j) {
#pragma HLS PIPELINE II = 1
      for (int s = 0; s < NS; ++s)
        for (int k = 0; k < PP; ++k) {
#pragma HLS UNROLL
          if (p0 + k < L) H[s][p0 + k][j] = o[s * PP + k][j];
        }
    }
  }
}
#endif  // !TRM_SHARED

#ifdef TRM_SHARED
// ---------------------------------------------------------------------------
// Shared variant (novelty N4, -DTRM_SHARED): token mixing and channel mixing
// run on ONE MAC array and one set of element-wise units. The as-coded
// engine above makes one MAC array per matvec call site (four), which costs
// four times the DSPs although only one array works at a time.
// Same arithmetic as tok_mix / ch_mix, so the result is bit-identical.
// ---------------------------------------------------------------------------
constexpr int XMAX = CH_HID;  // widest matvec input (768)
constexpr int YMAX = CH_HID;  // widest matvec output (768)
enum Mat { M_TG = 0, M_TU, M_TD, M_CG, M_CU, M_CD };

inline wq_t wsel(int m, int l, int o, int i) {
#pragma HLS INLINE
  switch (m) {
    case M_TG: return tokWg[l][o][i];
    case M_TU: return tokWu[l][o][i];
    case M_TD: return tokWd[l][o][i];
    case M_CG: return chWg[l][o][i];
    case M_CU: return chWu[l][o][i];
    default: return chWd[l][o][i];
  }
}

// y[n][o] = sum_i W_m[l][o][i] x[n][i], runtime IN and OUT (multiples of MV_PE for IN).
void matvec_sh(int m, int l, int IN, int OUT, const q8_t x[NL][XMAX], acc_t y[NL][YMAX]) {
#pragma HLS INLINE off
  const int steps = IN / MV_PE;
  acc_t acc[NL];
#pragma HLS ARRAY_PARTITION variable = acc complete
  int o = 0, i0 = 0;
flat:
  for (int t = 0; t < OUT * steps; ++t) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = 776 max = 3072
    // one weight word per cycle, selected once and shared by all lanes (the
    // first version called wsel inside the lane loop; HLS's front end then ran
    // for over 3 hours at about 70 GB before we stopped it)
    wq_t wv[MV_PE];
#pragma HLS ARRAY_PARTITION variable = wv complete
    for (int p = 0; p < MV_PE; ++p) {
#pragma HLS UNROLL
      wv[p] = wsel(m, l, o, i0 + p);
    }
    for (int s = 0; s < NL; ++s) {
#pragma HLS UNROLL
      acc_t part = 0;
      for (int p = 0; p < MV_PE; ++p) {
#pragma HLS UNROLL
        part += wv[p] * x[s][i0 + p];
      }
      acc_t sum = (i0 == 0 ? acc_t(0) : acc[s]) + part;
      acc[s] = sum;
      if (i0 == IN - MV_PE) y[s][o] = sum;
    }
    if (i0 == IN - MV_PE) { i0 = 0; ++o; } else { i0 += MV_PE; }
  }
}

// One mixing block: tok = token mixing (lanes are channels), else channel
// mixing (lanes are positions).
void mix(q16_t H[NS][L][D], int l, bool tok) {
  const SQ q = tok ? tokQ[l] : chQ[l];  // by value: no pointer selection
  const int NIN = tok ? ML_PAD : D;      // matvec input length
  const int NOUT = tok ? L : D;          // block output length
  const int HID = tok ? TOK_HID : CH_HID;
  const int NG = tok ? D / PP : (L + PP - 1) / PP;
  const gain_t g = tok ? gTok : gCh;
  q8_t a[NL][XMAX], h[NL][XMAX];
  acc_t gate[NL][YMAX], up[NL][YMAX], down[NL][YMAX];
  q16_t r[NL][D], o[NL][D];
#pragma HLS ARRAY_PARTITION variable = a dim = 1 complete
#pragma HLS ARRAY_PARTITION variable = a dim = 2 type = cyclic factor = MV_PE
#pragma HLS ARRAY_PARTITION variable = h dim = 1 complete
#pragma HLS ARRAY_PARTITION variable = h dim = 2 type = cyclic factor = MV_PE
#pragma HLS ARRAY_PARTITION variable = gate dim = 1 complete
#pragma HLS ARRAY_PARTITION variable = up dim = 1 complete
#pragma HLS ARRAY_PARTITION variable = down dim = 1 complete
#pragma HLS ARRAY_PARTITION variable = r dim = 1 complete
#pragma HLS ARRAY_PARTITION variable = o dim = 1 complete
#pragma HLS ALLOCATION function instances = matvec_sh limit = 1
grp:
  for (int gi = 0; gi < NG; ++gi) {
#pragma HLS LOOP_TRIPCOUNT min = 7 max = 64
    const int b0 = gi * PP;  // first channel (tok) or position (ch) of the group
  gather:
    for (int i = 0; i < NIN; ++i) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = 128 max = 256
      for (int s = 0; s < NS; ++s)
        for (int k = 0; k < PP; ++k) {
#pragma HLS UNROLL
          int p, c;
          if (tok) { p = i; c = b0 + k; } else { p = b0 + k < L ? b0 + k : L - 1; c = i; }
          a[s * PP + k][i] = (tok && i >= L) ? q8_t(0) : requant<8>(acc_t(H[s][p < L ? p : L - 1][c]), q.m_in, q.s_in);
        }
    }
    // two calls (no pointer selection, which HLS cannot partition); ALLOCATION keeps one instance
    matvec_sh(tok ? M_TG : M_CG, l, NIN, HID, a, gate);
    matvec_sh(tok ? M_TU : M_CU, l, NIN, HID, a, up);
  act:
    for (int i = 0; i < HID; ++i) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = 512 max = 768
      const mult_t mg = tok ? tokMg[l][i] : chMg[l][i];
      const mult_t mu = tok ? tokMu[l][i] : chMu[l][i];
      for (int s = 0; s < NL; ++s) {
#pragma HLS UNROLL
        q8_t gq = requant<8>(gate[s][i], mg, q.sg);
        q8_t uq = requant<8>(up[s][i], mu, q.su);
        q8_t lv = tok ? tokLut[l][s][(int)gq + 128] : chLut[l][s][(int)gq + 128];
        acc_t v = lv * uq;
        h[s][i] = requant<8>(v, q.mh, q.sh);
      }
    }
    matvec_sh(tok ? M_TD : M_CD, l, HID, NOUT, h, down);
  resid:
    for (int i = 0; i < NOUT; ++i) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = 97 max = 256
      const mult_t md = tok ? tokMd[l][i] : chMd[l][i];
      for (int s = 0; s < NS; ++s)
        for (int k = 0; k < PP; ++k) {
#pragma HLS UNROLL
          int p, c;
          if (tok) { p = i; c = b0 + k; } else { p = b0 + k < L ? b0 + k : L - 1; c = i; }
          q16_t t = requant<16>(down[s * PP + k][i], md, q.sd);
          r[s * PP + k][i] = sat<16>((long long)res_shift(H[s][p][c], q.rsh) + (long long)t);
        }
    }
    // RMSNorm over the NOUT entries of each lane (same arithmetic as rmsnorm_multi).
    long long ss[NL], rg[NL];
    int sh[NL];
    bool zero[NL];
#pragma HLS ARRAY_PARTITION variable = ss complete
#pragma HLS ARRAY_PARTITION variable = rg complete
#pragma HLS ARRAY_PARTITION variable = sh complete
#pragma HLS ARRAY_PARTITION variable = zero complete
    for (int s = 0; s < NL; ++s) {
#pragma HLS UNROLL
      ss[s] = 0;
    }
  sq:
    for (int j = 0; j < NOUT; ++j) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = 97 max = 256
      for (int s = 0; s < NL; ++s) {
#pragma HLS UNROLL
        long long v = r[s][j];
        ss[s] += v * v;
      }
    }
    for (int s = 0; s < NL; ++s) {
#pragma HLS UNROLL
      int e = 0;
      for (int b = 0; b < 48; ++b) {
#pragma HLS UNROLL
        if ((ss[s] >> b) & 1) e = b;
      }
      const int kk = e & ~1;
      const long long mm = (kk >= 8) ? (ss[s] >> (kk - 8)) : (ss[s] << (8 - kk));
      zero[s] = ss[s] == 0;
      rg[s] = zero[s] ? 0LL : (long long)RSQRT_LUT[(int)mm - 256] * (long long)g;
      sh[s] = 15 + (int)gShift + (kk >> 1);
    }
  scatter:
    for (int j = 0; j < NOUT; ++j) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = 97 max = 256
      for (int s = 0; s < NS; ++s)
        for (int k = 0; k < PP; ++k) {
#pragma HLS UNROLL
          const int n = s * PP + k;
          q16_t v = zero[n] ? q16_t(0) : sat<16>(rshift_round((long long)r[n][j] * rg[n], sh[n]));
          if (tok) H[s][j][b0 + k] = v;
          else if (b0 + k < L) H[s][b0 + k][j] = v;
        }
    }
  }
}
#endif  // TRM_SHARED

#ifdef TRM_WS
// ---------------------------------------------------------------------------
// Weight-stationary engine (branch "larger", technique L1 from EECS298 lec8
// p34-57 (weight-stationary systolic array) and lec9 p5-23 (filter reuse,
// weight-stationary dataflow)). Claude, 2026-12-03.
//
// One T x T array (T = MV_PE). A T x T weight tile stays in registers while
// all N streams (positions in channel mixing, channels in token mixing) pass
// through it, one stream word (T int8) per cycle; each of the T rows
// accumulates into its own small accumulator memory indexed by the stream.
// There are no runtime-indexed per-lane arrays inside the MAC loop, which is
// what made the PP engine need 185% LUTs. The stream word is broadcast to the
// T rows (fan-out T); a true neighbor-to-neighbor chain is left to HLS
// register balancing.
//
// Integer sums do not depend on the order of the terms, so every result is
// bit-identical to the golden model (checked in C-sim).
// ---------------------------------------------------------------------------
constexpr int T = MV_PE;
constexpr int WS_N = D;                         // most streams (token mixing: 256 channels)
constexpr int WS_XW = (D > ML_PAD ? D : ML_PAD) / T;      // words of one input row (gather)
constexpr int WS_HW = CH_HID / T;               // words of one hidden row (768 / T)
static_assert(D % T == 0 && ML_PAD % T == 0 && TOK_HID % T == 0 && CH_HID % T == 0, "T must divide the sizes");
static q8_t wsX[WS_N * WS_XW][T];               // block input, int8, [stream][word][lane]
static q8_t wsH[(WS_N * TOK_HID > L * CH_HID ? WS_N * TOK_HID : L * CH_HID) / T][T];  // hidden h
static q16_t wsR[WS_N * (ML_PAD / T)][T];       // token mixing: residual base, then r, transposed [d][p]
static acc_t wsAccG[T][WS_N], wsAccU[T][WS_N];  // per-row accumulators, indexed by stream
static long long wsSS[WS_N];                    // sum of squares per stream (RMSNorm)

enum WsMat { W_G = 0, W_U = 1, W_D = 2 };

// weight (row o, column i) of matrix m: one word of the unified store per (o, i / T)
inline wq_t ws_w(bool tok, int m, int l, int o, int i) {
#pragma HLS INLINE
  const int in = tok ? (m == W_D ? TOK_HID : ML_PAD) : (m == W_D ? CH_HID : D);
  const int oo = (tok && m == W_D && o >= L) ? L - 1 : o;
  return wAll[ws_base(tok, m, l) + oo * (in / T) + i / T][i % T];
}

// acc[r][n] = sum_i W[ot*T + r][i] * X[n][i] for one output tile, all streams.
// X is wsX (gate/up) or wsH (down); nw = words per stream row. The result goes
// to wsAccU for m == W_U, else to wsAccG (value selection, no pointer
// selection, so there is one instance of the T x T array).
void ws_tile(bool tok, int m, int l, int ot, int N, int nw, int OUT) {
#pragma HLS INLINE off
  const bool fromH = m == W_D;
#ifdef TRM_WS_PF
  // L2 (TeLLMe "function-level pipelining"): double-buffered weight tile. While
  // the N streams pass tile it, rows 0..T-1 of tile it+1 are loaded in the
  // first T stream cycles, so only the first tile of a call pays the T-cycle load.
  wq_t wt[2][T][T];
#pragma HLS ARRAY_PARTITION variable = wt complete dim = 0
first:
  for (int r = 0; r < T; ++r) {
#pragma HLS PIPELINE II = 1
    const int o = ot * T + r;
    for (int c = 0; c < T; ++c) {
#pragma HLS UNROLL
      wt[0][r][c] = o < OUT ? ws_w(tok, m, l, o, c) : wq_t(0);
    }
  }
#else
  wq_t wt[1][T][T];
#pragma HLS ARRAY_PARTITION variable = wt complete dim = 0
#endif
it:
  for (int it = 0; it < nw; ++it) {
#pragma HLS LOOP_TRIPCOUNT min = 4 max = 48
#ifdef TRM_WS_PF
    const int cur = it & 1;
#else
    const int cur = 0;
  load:
    for (int r = 0; r < T; ++r) {
#pragma HLS PIPELINE II = 1
      const int o = ot * T + r;
      for (int c = 0; c < T; ++c) {
#pragma HLS UNROLL
        wt[0][r][c] = o < OUT ? ws_w(tok, m, l, o, it * T + c) : wq_t(0);
      }
    }
#endif
  stream:
    for (int n = 0; n < N; ++n) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = 97 max = 256
#pragma HLS DEPENDENCE variable = wsAccG inter false
#pragma HLS DEPENDENCE variable = wsAccU inter false
#pragma HLS DEPENDENCE variable = wt inter false
      q8_t xv[T];
#pragma HLS ARRAY_PARTITION variable = xv complete
      for (int c = 0; c < T; ++c) {
#pragma HLS UNROLL
        xv[c] = fromH ? wsH[n * nw + it][c] : wsX[n * nw + it][c];
      }
#ifdef TRM_WS_PF
      if (n < T && it + 1 < nw) {  // prefetch row n of the next tile (N >= T for every block)
        const int o = ot * T + n;
        for (int c = 0; c < T; ++c) {
#pragma HLS UNROLL
          wt[cur ^ 1][n][c] = o < OUT ? ws_w(tok, m, l, o, (it + 1) * T + c) : wq_t(0);
        }
      }
#endif
      for (int r = 0; r < T; ++r) {
#pragma HLS UNROLL
        acc_t part = 0;
        for (int c = 0; c < T; ++c) {
#pragma HLS UNROLL
          part += wt[cur][r][c] * xv[c];
        }
        if (m == W_U) wsAccU[r][n] = (it == 0 ? acc_t(0) : wsAccU[r][n]) + part;
        else wsAccG[r][n] = (it == 0 ? acc_t(0) : wsAccG[r][n]) + part;
      }
    }
  }
}

inline void ws_rms(long long ss, gain_t g, long long& rg, int& sh, bool& zero) {
#pragma HLS INLINE
  int e = 0;
  for (int b = 0; b < 48; ++b) {
#pragma HLS UNROLL
    if ((ss >> b) & 1) e = b;
  }
  const int k = e & ~1;
  const long long m = (k >= 8) ? (ss >> (k - 8)) : (ss << (8 - k));
  zero = ss == 0;
  rg = zero ? 0LL : (long long)RSQRT_LUT[(int)m - 256] * (long long)g;
  sh = 15 + (int)gShift + (k >> 1);
}

// One mixing block of slot s with the weight-stationary array.
void mix_ws(q16_t H[NS][L][D], int s, int l, bool tok) {
  const SQ q = tok ? tokQ[l] : chQ[l];
  const int N = tok ? D : L;                 // streams
  const int XW = tok ? ML_PAD / T : D / T;   // input words per stream
  const int HW = tok ? TOK_HID / T : CH_HID / T;
  const int HID = tok ? TOK_HID : CH_HID;
  const int OUT = tok ? L : D;
  const int OT = (OUT + T - 1) / T;
  const gain_t g = tok ? gTok : gCh;
  // gather: requant to int8 (token mixing also transposes and keeps the residual base)
  if (!tok) {
  gch:
    for (int p = 0; p < L; ++p)
      for (int w = 0; w < D / T; ++w) {
#pragma HLS PIPELINE II = 1
        for (int c = 0; c < T; ++c) {
#pragma HLS UNROLL
          wsX[p * (D / T) + w][c] = requant<8>(acc_t(H[s][p][w * T + c]), q.m_in, q.s_in);
        }
      }
  } else {
    // transpose through a T x T register tile: T rows of H (positions) in,
    // T rows of wsX / wsR (channels) out, whole words on both sides
  gtok:
    for (int pt = 0; pt < ML_PAD / T; ++pt)
      for (int w = 0; w < D / T; ++w) {
        q8_t t8[T][T];
        q16_t t16[T][T];
#pragma HLS ARRAY_PARTITION variable = t8 complete dim = 0
#pragma HLS ARRAY_PARTITION variable = t16 complete dim = 0
      tin:
        for (int k = 0; k < T; ++k) {
#pragma HLS PIPELINE II = 1
          const int p = pt * T + k;
          for (int c = 0; c < T; ++c) {
#pragma HLS UNROLL
            q16_t hv = p < L ? H[s][p < L ? p : L - 1][w * T + c] : q16_t(0);
            t8[k][c] = p < L ? requant<8>(acc_t(hv), q.m_in, q.s_in) : q8_t(0);
            t16[k][c] = res_shift(hv, q.rsh);
          }
        }
      tout:
        for (int c = 0; c < T; ++c) {
#pragma HLS PIPELINE II = 1
          const int d = w * T + c;
          for (int k = 0; k < T; ++k) {
#pragma HLS UNROLL
            wsX[d * (ML_PAD / T) + pt][k] = t8[k][c];
            wsR[d * (ML_PAD / T) + pt][k] = t16[k][c];
          }
        }
      }
  }
  for (int n = 0; n < N; ++n) wsSS[n] = 0;
  // gate, up (then SwiGLU into wsH) and down (then residual and sum of
  // squares): one call site of the array, in a single job loop
  const int HO = HID / T;
jobs:
  for (int j = 0; j < 2 * HO + OT; ++j) {
#pragma HLS LOOP_TRIPCOUNT min = 36 max = 56
    const bool down = j >= 2 * HO;
    const int m = down ? (int)W_D : (j & 1) ? (int)W_U : (int)W_G;
    const int ot = down ? j - 2 * HO : j >> 1;
    ws_tile(tok, m, l, ot, N, down ? HW : XW, down ? OUT : HID);
    if (m == W_U) {
    act:
      for (int n = 0; n < N; ++n)
        for (int rg = 0; rg < T / WS_E; ++rg) {  // WS_E lanes per cycle (time-multiplexed epilogue)
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = 97 max = 256
        for (int e = 0; e < WS_E; ++e) {
#pragma HLS UNROLL
          const int r = rg * WS_E + e;
          const int o = ot * T + r;
          q8_t gq = requant<8>(wsAccG[r][n], tok ? tokMg[l][o] : chMg[l][o], q.sg);
          q8_t uq = requant<8>(wsAccU[r][n], tok ? tokMu[l][o] : chMu[l][o], q.su);
          acc_t v = wsLut[tok ? 0 : 1][l][e][(int)gq + 128] * uq;
          wsH[n * HW + ot][r] = requant<8>(v, q.mh, q.sh);
        }
      }
    }
    if (down) {
      long long add = 0;
    res:
      for (int n = 0; n < N; ++n)
        for (int rg = 0; rg < T / WS_E; ++rg) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = 97 max = 256
        if (rg == 0) add = 0;
        for (int e = 0; e < WS_E; ++e) {
#pragma HLS UNROLL
          const int r = rg * WS_E + e;
          const int o = ot * T + r;
          if (o < OUT) {
            q16_t t = requant<16>(wsAccG[r][n], tok ? tokMd[l][o < L ? o : L - 1] : chMd[l][o], q.sd);
            q16_t base = tok ? wsR[n * (ML_PAD / T) + ot][r] : res_shift(H[s][tok ? 0 : n][o], q.rsh);
            q16_t rv = sat<16>((long long)base + (long long)t);
            if (tok) wsR[n * (ML_PAD / T) + ot][r] = rv;
            else H[s][n][o] = rv;
            add += (long long)rv * (long long)rv;
          }
        }
        if (rg == T / WS_E - 1) wsSS[n] += add;
      }
    }
  }
  // RMSNorm scale and write back
  if (!tok) {
  sch:
    for (int p = 0; p < L; ++p) {
      long long rg; int sh; bool zero;
      ws_rms(wsSS[p], g, rg, sh, zero);
      for (int w = 0; w < D / T; ++w) {
#pragma HLS PIPELINE II = 1
        for (int c = 0; c < T; ++c) {
#pragma HLS UNROLL
          const int j = w * T + c;
          H[s][p][j] = zero ? q16_t(0) : sat<16>(rshift_round((long long)H[s][p][j] * rg, sh));
        }
      }
    }
  } else {
  stok:
    for (int w = 0; w < D / T; ++w) {
      long long rg[T]; int sh[T]; bool zero[T];
#pragma HLS ARRAY_PARTITION variable = rg complete
#pragma HLS ARRAY_PARTITION variable = sh complete
#pragma HLS ARRAY_PARTITION variable = zero complete
      for (int c = 0; c < T; ++c) {
#pragma HLS UNROLL
        ws_rms(wsSS[w * T + c], g, rg[c], sh[c], zero[c]);
      }
      for (int pt = 0; pt < (L + T - 1) / T; ++pt) {
        q16_t tt[T][T];
#pragma HLS ARRAY_PARTITION variable = tt complete dim = 0
      rin:
        for (int c = 0; c < T; ++c) {  // channel rows in
#pragma HLS PIPELINE II = 1
          for (int k = 0; k < T; ++k) {
#pragma HLS UNROLL
            tt[c][k] = wsR[(w * T + c) * (ML_PAD / T) + pt][k];
          }
        }
      rout:
        for (int k = 0; k < T; ++k) {  // position rows out
#pragma HLS PIPELINE II = 1
          const int p = pt * T + k;
          for (int c = 0; c < T; ++c) {
#pragma HLS UNROLL
            if (p < L)
              H[s][p][w * T + c] = zero[c] ? q16_t(0) : sat<16>(rshift_round((long long)tt[c][k] * rg[c], sh[c]));
          }
        }
      }
    }
  }
}
#ifdef TRM_WS2
// ---------------------------------------------------------------------------
// S1-B: no transposes. Channel mixing stays weight-stationary (a T x T weight
// tile in the array, positions stream). Token mixing is activation-stationary:
// a T x T tile of the state (T positions x T channels) sits in the array and
// the weight rows stream through it (lec9 p11-23: the same array, another
// stationary operand). Both read and write the state only as row words
// (one position, T channels), so the register transposes and their muxes go.
// Bit-identical (integer sums do not depend on order).
// ---------------------------------------------------------------------------
constexpr int W2_N = TOK_HID;                        // most streams (token gate/up: 512 weight rows)
static q8_t x2[L * (D / T)][T];                      // requant8(H), row words [p][d-word]
static q8_t h2[(L * (CH_HID / T) > TOK_HID ? L * (CH_HID / T) : TOK_HID)][T];  // hidden
static acc_t a2G[T][W2_N], a2U[T][W2_N];

// One pass of the array over all reduction tiles.
// ch (weight-stationary): tile[r][c] = W[ot*T + r][it*T + c], stream n = position, word x2/h2[n][it].
// tok (activation-stationary): tile[r][c] = X[it*T + c][dt*T + r] (X = x2 for gate/up, h2 for down),
//   stream n = weight row, word W[n][it].
#ifdef TRM_WS_FLAT
// S4: one flattened pipeline over (tile, stream) with a double-buffered tile.
// Vector k of tile it+1 is written during stream k of tile it, so the array
// waits only for the first tile of a call and the DSP chain fills once per call.
// The buffer always holds loaded vectors as rows, B[k][j]; channel mixing uses
// B[r][c] (weight rows), token mixing uses B[c][r] (state rows are columns).
inline q8_t ws2_tile_word(bool tok, int m, int l, int ot, int it, int k, int c, int OUT) {
#pragma HLS INLINE
  const int o = ot * T + k, p = it * T + k;
  const q8_t wv = q8_t(ws_w(false, m, l, o < OUT ? o : 0, it * T + c));
  const q8_t av = m == W_D ? h2[p < TOK_HID ? p : 0][c] : x2[(p < L ? p : 0) * (D / T) + ot][c];
  return tok ? (m == W_D || p < L ? av : q8_t(0)) : (o < OUT ? wv : q8_t(0));
}

void ws2_tile(bool tok, int m, int l, int ot, int N, int nw, int OUT) {
#pragma HLS INLINE off
  q8_t B[2][T][T];
#pragma HLS ARRAY_PARTITION variable = B complete dim = 0
  const bool fromH = m == W_D;
  const int hstride = tok ? 1 : CH_HID / T;
first:
  for (int k = 0; k < T; ++k) {
#pragma HLS PIPELINE II = 1
    for (int c = 0; c < T; ++c) {
#pragma HLS UNROLL
      B[0][k][c] = ws2_tile_word(tok, m, l, ot, 0, k, c, OUT);
    }
  }
  int it = 0, n = 0;
flat:
  for (int idx = 0; idx < nw * N; ++idx) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = 776 max = 2048
#pragma HLS DEPENDENCE variable = a2G inter false
#pragma HLS DEPENDENCE variable = a2U inter false
#pragma HLS DEPENDENCE variable = B inter false
    const int cur = it & 1;
    const bool pf = n < T && it + 1 < nw;
    const int nk = n < T ? n : 0;
    q8_t xv[T], nv[T];
#pragma HLS ARRAY_PARTITION variable = xv complete
#pragma HLS ARRAY_PARTITION variable = nv complete
    // exactly one read of the weight store and one read of each activation
    // memory per cycle: the block decides which side (stream or prefetch) uses it
    const int itn = it + 1 < nw ? it + 1 : it;
    const int wrow = tok ? n : ot * T + nk;                  // weight row
    const int wword = tok ? it : itn;                         // weight word in that row
    const bool wok = tok || ot * T + nk < OUT;
    const int ap = tok ? itn * T + nk : n;                    // activation row (x2: position; h2: row)
    const int xaddr = (ap < L ? ap : 0) * (D / T) + (tok ? ot : it);
    const int haddr = tok ? (ap < TOK_HID ? ap : 0) : n * hstride + it;
    const bool aok = !tok || m == W_D || ap < L;
    const int in = tok ? (m == W_D ? TOK_HID : ML_PAD) : (m == W_D ? CH_HID : D);
    const int wbase = ws_base(tok, m, l) + (wrow < (tok && m == W_D ? L : 1 << 20) ? wrow : L - 1) * (in / T) + wword;
    for (int c = 0; c < T; ++c) {
#pragma HLS UNROLL
      const q8_t wv = wok ? q8_t(wAll[wbase][c]) : q8_t(0);
      const q8_t av = aok ? (fromH ? h2[haddr][c] : x2[xaddr][c]) : q8_t(0);
      xv[c] = tok ? wv : av;
      nv[c] = tok ? av : wv;
    }
    for (int c = 0; c < T; ++c) {
#pragma HLS UNROLL
      if (pf) B[cur ^ 1][nk][c] = nv[c];
    }
    for (int r = 0; r < T; ++r) {
#pragma HLS UNROLL
      acc_t part = 0;
#ifdef TRM_WS_CHAIN
#pragma HLS EXPRESSION_BALANCE off
      for (int c = 0; c < T; ++c) {
#pragma HLS UNROLL
        acc_t prod = (tok ? B[cur][c][r] : B[cur][r][c]) * xv[c];
#pragma HLS BIND_OP variable = prod op = mul impl = dsp
        part = part + prod;
      }
#else
      for (int c = 0; c < T; ++c) {
#pragma HLS UNROLL
        part += (tok ? B[cur][c][r] : B[cur][r][c]) * xv[c];
      }
#endif
      const acc_t prevG = a2G[r][n], prevU = a2U[r][n];
      if (m == W_U) a2U[r][n] = (it == 0 ? acc_t(0) : prevU) + part;
      else a2G[r][n] = (it == 0 ? acc_t(0) : prevG) + part;
    }
    const bool last = n == N - 1;
    n = last ? 0 : n + 1;
    it = last ? it + 1 : it;
  }
}
#else
void ws2_tile(bool tok, int m, int l, int ot, int N, int nw, int OUT) {
#pragma HLS INLINE off
  q8_t wt[T][T];  // int8 container: holds int8 activations (tok) or int8/int4 weights (ch)
#pragma HLS ARRAY_PARTITION variable = wt complete dim = 0
  const bool fromH = m == W_D;
  const int hstride = tok ? 1 : CH_HID / T;
it:
  for (int it = 0; it < nw; ++it) {
#pragma HLS LOOP_TRIPCOUNT min = 4 max = 24
  load:
    for (int k = 0; k < T; ++k) {
#pragma HLS PIPELINE II = 1
      if (!tok) {  // row k of a weight tile
        const int o = ot * T + k;
        for (int c = 0; c < T; ++c) {
#pragma HLS UNROLL
          wt[k][c] = o < OUT ? q8_t(ws_w(false, m, l, o, it * T + c)) : q8_t(0);
        }
      } else {  // column k of an activation tile: row (it*T + k) of x2 or h2, word ot (= d-tile)
        const int p = it * T + k;
        for (int r = 0; r < T; ++r) {
#pragma HLS UNROLL
          q8_t v = fromH ? h2[p][r] : (p < L ? x2[p * (D / T) + ot][r] : q8_t(0));
          wt[r][k] = v;
        }
      }
    }
  stream:
    for (int n = 0; n < N; ++n) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = 97 max = 512
#pragma HLS DEPENDENCE variable = a2G inter false
#pragma HLS DEPENDENCE variable = a2U inter false
      q8_t xv[T];
#pragma HLS ARRAY_PARTITION variable = xv complete
      for (int c = 0; c < T; ++c) {
#pragma HLS UNROLL
        xv[c] = tok ? q8_t(ws_w(true, m, l, n, it * T + c))
                    : (fromH ? h2[n * hstride + it][c] : x2[n * (D / T) + it][c]);
      }
      for (int r = 0; r < T; ++r) {
#pragma HLS UNROLL
        acc_t part = 0;
#ifdef TRM_WS_CHAIN
        // S1-E (lec8 systolic column): keep the sum a chain of multiply-adds, so
        // each step maps to one DSP48E2 (A*B + PCIN) and the partial sum moves
        // DSP to DSP; no LUT adder tree.
#pragma HLS EXPRESSION_BALANCE off
        for (int c = 0; c < T; ++c) {
#pragma HLS UNROLL
          acc_t prod = wt[r][c] * xv[c];
#pragma HLS BIND_OP variable = prod op = mul impl = dsp
          part = part + prod;
        }
#else
        for (int c = 0; c < T; ++c) {
#pragma HLS UNROLL
          part += wt[r][c] * xv[c];
        }
#endif
        if (m == W_U) a2U[r][n] = (it == 0 ? acc_t(0) : a2U[r][n]) + part;
        else a2G[r][n] = (it == 0 ? acc_t(0) : a2G[r][n]) + part;
      }
    }
  }
}

#endif  // TRM_WS_FLAT

// SwiGLU epilogue for both blocks (one instance, S1-D). tok: stream n = hidden row o,
// lane r = channel; ch: stream n = position, lane r = hidden row ot*T + r.
void ws2_act(bool tok, int l, int ot, int N, const SQ& q) {
#pragma HLS INLINE off
act2:
  for (int n = 0; n < N; ++n)
    for (int rg = 0; rg < T / WS_E; ++rg) {
#pragma HLS PIPELINE II = 1
#pragma HLS LOOP_TRIPCOUNT min = 97 max = 512
      for (int e = 0; e < WS_E; ++e) {
#pragma HLS UNROLL
        const int r = rg * WS_E + e;
        const int o = tok ? n : ot * T + r;
        q8_t gq = requant<8>(a2G[r][n], tok ? tokMg[l][o] : chMg[l][o], q.sg);
        q8_t uq = requant<8>(a2U[r][n], tok ? tokMu[l][o] : chMu[l][o], q.su);
        acc_t v = wsLut[tok ? 0 : 1][l][e][(int)gq + 128] * uq;
        h2[tok ? n : n * (CH_HID / T) + ot][r] = requant<8>(v, q.mh, q.sh);
      }
    }
}

void mix_ws2(int hi, int s, int l, bool tok) {
#pragma HLS ALLOCATION function instances = ws2_act limit = 1
#pragma HLS ALLOCATION function instances = ws2_tile limit = 1
  const SQ q = tok ? tokQ[l] : chQ[l];
  const gain_t g = tok ? gTok : gCh;
  // gather (same for both blocks): row words of requant8(H)
g2:
  for (int p = 0; p < L; ++p)
    for (int w = 0; w < D / T; ++w)
      for (int rg = 0; rg < T / WS_E; ++rg) {
#pragma HLS PIPELINE II = 1
        for (int e = 0; e < WS_E; ++e) {
#pragma HLS UNROLL
          const int c = rg * WS_E + e;
          x2[p * (D / T) + w][c] = requant<8>(acc_t(S2[hi][s][p][w * T + c]), q.m_in, q.s_in);
        }
      }
  if (tok) {
    // per channel tile dt: gate, up (tile = state, stream = 512 weight rows), SwiGLU,
    // down (tile = h, stream = 97 weight rows), residual, RMSNorm over positions
  dts:
    for (int dt = 0; dt < D / T; ++dt) {
      ws2_tile(true, W_G, l, dt, TOK_HID, ML_PAD / T, 0);
      ws2_tile(true, W_U, l, dt, TOK_HID, ML_PAD / T, 0);
      ws2_act(true, l, dt, TOK_HID, q);
      ws2_tile(true, W_D, l, dt, L, TOK_HID / T, 0);
      long long ss[T];
#pragma HLS ARRAY_PARTITION variable = ss complete
      for (int r = 0; r < T; ++r) {
#pragma HLS UNROLL
        ss[r] = 0;
      }
    tres:
      for (int p = 0; p < L; ++p)
        for (int rg = 0; rg < T / WS_E; ++rg) {
#pragma HLS PIPELINE II = 1
          for (int e = 0; e < WS_E; ++e) {
#pragma HLS UNROLL
            const int r = rg * WS_E + e;
            q16_t t = requant<16>(a2G[r][p], tokMd[l][p], q.sd);
            q16_t rv = sat<16>((long long)res_shift(S2[hi][s][p][dt * T + r], q.rsh) + (long long)t);
            S2[hi][s][p][dt * T + r] = rv;
            ss[r] += (long long)rv * (long long)rv;
          }
        }
      long long rgn[T]; int sh[T]; bool zero[T];
#pragma HLS ARRAY_PARTITION variable = rgn complete
#pragma HLS ARRAY_PARTITION variable = sh complete
#pragma HLS ARRAY_PARTITION variable = zero complete
    trms:
      for (int r = 0; r < T; ++r) {  // one rsqrt table and one multiplier, T cycles (S1-D)
#pragma HLS PIPELINE II = 1
        ws_rms(ss[r], g, rgn[r], sh[r], zero[r]);
      }
    tsc:
      for (int p = 0; p < L; ++p)
        for (int rg = 0; rg < T / WS_E; ++rg) {
#pragma HLS PIPELINE II = 1
        for (int e = 0; e < WS_E; ++e) {
#pragma HLS UNROLL
          const int r = rg * WS_E + e;
          q16_t rv = S2[hi][s][p][dt * T + r];
          S2[hi][s][p][dt * T + r] = zero[r] ? q16_t(0) : sat<16>(rshift_round((long long)rv * rgn[r], sh[r]));
        }
      }
    }
    return;
  }
  // channel mixing: weight-stationary over output tiles
  long long ssp[L];
  for (int p = 0; p < L; ++p) ssp[p] = 0;
  const int HO = CH_HID / T, OT = D / T;
cjobs:
  for (int j = 0; j < 2 * HO + OT; ++j) {
#pragma HLS LOOP_TRIPCOUNT min = 56 max = 56
    const bool down = j >= 2 * HO;
    const int m = down ? (int)W_D : (j & 1) ? (int)W_U : (int)W_G;
    const int ot = down ? j - 2 * HO : j >> 1;
    ws2_tile(false, m, l, ot, L, down ? CH_HID / T : D / T, down ? D : CH_HID);
    if (m == W_U) {
      ws2_act(false, l, ot, L, q);
    }
    if (down) {
      long long add = 0;
    cres:
      for (int p = 0; p < L; ++p)
        for (int rg = 0; rg < T / WS_E; ++rg) {
#pragma HLS PIPELINE II = 1
          if (rg == 0) add = 0;
          for (int e = 0; e < WS_E; ++e) {
#pragma HLS UNROLL
            const int r = rg * WS_E + e;
            const int o = ot * T + r;
            q16_t t = requant<16>(a2G[r][p], chMd[l][o], q.sd);
            q16_t rv = sat<16>((long long)res_shift(S2[hi][s][p][o], q.rsh) + (long long)t);
            S2[hi][s][p][o] = rv;
            add += (long long)rv * (long long)rv;
          }
          if (rg == T / WS_E - 1) ssp[p] += add;
        }
    }
  }
csc:
  for (int p = 0; p < L; ++p) {
    long long rg; int sh; bool zero;
    ws_rms(ssp[p], g, rg, sh, zero);
    for (int w = 0; w < D / T; ++w)
      for (int cg = 0; cg < T / WS_E; ++cg) {
#pragma HLS PIPELINE II = 1
      for (int e = 0; e < WS_E; ++e) {
#pragma HLS UNROLL
        const int jj = w * T + cg * WS_E + e;
        S2[hi][s][p][jj] = zero ? q16_t(0) : sat<16>(rshift_round((long long)S2[hi][s][p][jj] * rg, sh));
      }
    }
  }
}
#endif  // TRM_WS2
#endif  // TRM_WS

#ifndef TRM_WS2
// zmode: H = Z, O = Y, injection = sat(y + x). Otherwise H = Y, O = Z, injection = z.
// Same values as trm_top's INJ array, so the result is bit-identical.
void net(q16_t H[NS][L][D], q16_t O[NS][L][D], bool zmode) {
add:
  for (int p = 0; p < L; ++p)
    for (int j = 0; j < D; ++j) {
#pragma HLS PIPELINE II = 1
      for (int s = 0; s < NS; ++s) {
#pragma HLS UNROLL
        q16_t xv = p < PUZ_EMB ? puzW[s][p][j] : embW[s][(int)clues[s][p - PUZ_EMB] + 1][j];
        q16_t inj = zmode ? q16_t(sat<16>((long long)O[s][p][j] + (long long)xv)) : O[s][p][j];
        H[s][p][j] = sat<16>((long long)H[s][p][j] + (long long)inj);
      }
    }
layers:
  for (int l = 0; l < N_LAYERS; ++l) {
#if defined(TRM_WS)
    for (int s = 0; s < NS; ++s)
#ifdef TRM_WS2
      for (int m = 0; m < 2; ++m) mix_ws2(H, s, l, m == 0);  // S1-B: no transposes
#else
      for (int m = 0; m < 2; ++m) mix_ws(H, s, l, m == 0);  // slots one after another
#endif
#elif defined(TRM_SHARED)
    for (int m = 0; m < 2; ++m) mix(H, l, m == 0);  // one call site: one shared datapath
#else
    tok_mix(H, l);
    ch_mix(H, l);
#endif
  }
}

#endif  // !TRM_WS2

#ifdef TRM_WS2
// net() for the merged state: H = S2[hi], O = S2[1 - hi]
void net2(int hi, bool zmode) {
add2:
  for (int p = 0; p < L; ++p)
    for (int w = 0; w < D / WS_E; ++w) {  // WS_E lanes (S1-D)
#pragma HLS PIPELINE II = 1
      for (int s = 0; s < NS; ++s)
        for (int c = 0; c < WS_E; ++c) {
#pragma HLS UNROLL
          const int j = w * WS_E + c;
          q16_t xv = p < PUZ_EMB ? puzW[s][p][j] : embW[s][(int)clues[s][p - PUZ_EMB] + 1][j];
          q16_t ov = S2[1 - hi][s][p][j];
          q16_t inj = zmode ? q16_t(sat<16>((long long)ov + (long long)xv)) : ov;
          S2[hi][s][p][j] = sat<16>((long long)S2[hi][s][p][j] + (long long)inj);
        }
    }
  for (int l = 0; l < N_LAYERS; ++l)
    for (int s = 0; s < NS; ++s)
      for (int m = 0; m < 2; ++m) mix_ws2(hi, s, l, m == 0);
}
#endif

void run_round(const MultiCfg& cfg) {
rec:
  for (int t = 0; t < (int)cfg.t_rec; ++t) {
#pragma HLS LOOP_TRIPCOUNT min = 1 max = 3 avg = 3
  lat:
    for (int i = 0; i < (int)cfg.n_lat; ++i) {
#pragma HLS LOOP_TRIPCOUNT min = 1 max = 6 avg = 6
#ifdef TRM_WS2
      net2(1, true);
    }
    net2(0, false);
#else
      net(Z, Y, true);
    }
    net(Y, Z, false);
#endif
  }
}

// Heads for one slot: answer digits and halting logit (same as trm_top heads()).
acc_t heads(int s, digit_t ans[CELLS]) {
  q8_t a[D];
  acc_t lg[VOCAB];
#pragma HLS ARRAY_PARTITION variable = a type = cyclic factor = MV_PE
  acc_t qh = 0;
rows:
  for (int p = 0; p < L; ++p) {
    if (p != 0 && p < PUZ_EMB) continue;
  quant:
    for (int j = 0; j < D; ++j) {
#pragma HLS PIPELINE II = 1
#ifdef TRM_WS2
      a[j] = requant<8>(acc_t(S2[0][s][p][j]), mHead, sHead);
#else
      a[j] = requant<8>(acc_t(Y[s][p][j]), mHead, sHead);
#endif
    }
    if (p == 0) {
      qh = qBias;
    hq:
      for (int j = 0; j < D; ++j) {
#pragma HLS PIPELINE II = 1
        qh += a[j] * qW[j];
      }
    } else {
    lmrow:
      for (int v = 0; v < VOCAB; ++v) {
        acc_t acc = 0;
        for (int j = 0; j < D; ++j) {
#pragma HLS PIPELINE II = 1
          acc += a[j] * lmW[v][j];
        }
        lg[v] = acc;
      }
      int best = 0;
    amax:
      for (int v = 1; v < VOCAB; ++v)
        if (lg[v] > lg[best]) best = v;
      ans[p - PUZ_EMB] = best > 0 ? best - 1 : 0;
    }
  }
  return qh;
}

// Load job j into slot s.
void load_job(int s, const ap_uint<32>* jobs, int j) {
  const int base = j * JOB_WORDS;
  group[s] = jobs[base];
  digit_t perm[10];
pz:
  for (int i = 0; i < CELLS; ++i) {
#pragma HLS PIPELINE II = 1
    clues[s][i] = jobs[base + 1 + i];
    srcMap[s][i] = jobs[base + 1 + CELLS + 10 + i];
    prevAns[s][i] = 0;
  }
pm:
  for (int d = 0; d < 10; ++d) perm[d] = jobs[base + 1 + CELLS + d];
ip:
  for (int d = 0; d < 10; ++d) invPerm[s][(int)perm[d]] = d;
init:
  for (int p = 0; p < L; ++p)
    for (int k = 0; k < D; ++k) {
#pragma HLS PIPELINE II = 1
#ifdef TRM_WS2
      S2[0][s][p][k] = yInit[k];
      S2[1][s][p][k] = zInit[k];
#else
      Y[s][p][k] = yInit[k];
      Z[s][p][k] = zInit[k];
#endif
    }
  roundNo[s] = 0;
  stableCnt[s] = 0;
  jobIdx[s] = j;
  active[s] = true;
}

// Write the result record of slot s (answer mapped back to the original frame).
void write_result(int s, ap_uint<32>* res, int k, int reason, acc_t qh, const digit_t ans[CELLS]) {
  const int base = k * RES_WORDS;
  res[base + 0] = jobIdx[s];
  res[base + 1] = reason;
  res[base + 2] = roundNo[s];
  res[base + 3] = ap_uint<32>(ap_int<32>(qh));
back:
  for (int i = 0; i < CELLS; ++i) {
#pragma HLS PIPELINE II = 1
    res[base + 4 + (int)srcMap[s][i]] = invPerm[s][(int)ans[i]];
  }
}

}  // namespace

int trm::trm_multi_param_words() {
  return VOCAB * D + PUZ_EMB * D + 2 * D + VOCAB * D + D + 6 +
         N_LAYERS * (2 * TOK_HID * ML_PAD + L * TOK_HID + 256 + 2 * TOK_HID + L + 8 +
                     2 * CH_HID * D + D * CH_HID + 256 + 2 * CH_HID + D + 8);
}

void trm_multi(int mode, const ap_int<32>* wmem, const ap_uint<32>* jobs, int n_jobs,
               ap_uint<32>* res, const MultiCfg& cfg, MultiStats& st) {
#pragma HLS INTERFACE m_axi port = wmem offset = slave bundle = gmem depth = 1600000
#pragma HLS INTERFACE m_axi port = jobs offset = slave bundle = gmem1 depth = 11072
#pragma HLS INTERFACE m_axi port = res offset = slave bundle = gmem1 depth = 5440
#pragma HLS INTERFACE s_axilite port = mode
#pragma HLS INTERFACE s_axilite port = n_jobs
#pragma HLS INTERFACE s_axilite port = cfg
#pragma HLS INTERFACE s_axilite port = st
#pragma HLS INTERFACE s_axilite port = return
#ifndef TRM_WS
#pragma HLS ARRAY_RESHAPE variable = tokWg type = cyclic factor = MV_PE dim = 3
#pragma HLS BIND_STORAGE variable = tokWg type = ram_1p impl = uram
#pragma HLS ARRAY_RESHAPE variable = tokWu type = cyclic factor = MV_PE dim = 3
#pragma HLS BIND_STORAGE variable = tokWu type = ram_1p impl = uram
#pragma HLS ARRAY_RESHAPE variable = tokWd type = cyclic factor = MV_PE dim = 3
#pragma HLS BIND_STORAGE variable = tokWd type = ram_1p impl = uram
#pragma HLS ARRAY_RESHAPE variable = chWg type = cyclic factor = MV_PE dim = 3
#pragma HLS BIND_STORAGE variable = chWg type = ram_1p impl = uram
#pragma HLS ARRAY_RESHAPE variable = chWu type = cyclic factor = MV_PE dim = 3
#pragma HLS BIND_STORAGE variable = chWu type = ram_1p impl = uram
#pragma HLS ARRAY_RESHAPE variable = chWd type = cyclic factor = MV_PE dim = 3
#pragma HLS BIND_STORAGE variable = chWd type = ram_1p impl = uram
#else
#pragma HLS ARRAY_RESHAPE variable = wAll dim = 2 complete
#pragma HLS BIND_STORAGE variable = wAll type = ram_1p impl = uram
#endif
#ifndef TRM_WS2
#pragma HLS ARRAY_PARTITION variable = Y dim = 1 complete
#pragma HLS ARRAY_PARTITION variable = Z dim = 1 complete
#endif
#ifdef TRM_STATE_URAM
  // Slot states in UltraRAM: 4 int16 per 64-bit word, so one 97 x 256 state
  // takes 2 URAM blocks instead of 25 BRAM18 (needed for NS >= 4 on the K26).
#pragma HLS ARRAY_RESHAPE variable = Y dim = 3 type = cyclic factor = 4
#pragma HLS ARRAY_RESHAPE variable = Z dim = 3 type = cyclic factor = 4
#pragma HLS BIND_STORAGE variable = Y type = ram_2p impl = uram
#pragma HLS BIND_STORAGE variable = Z type = ram_2p impl = uram
#endif
#if defined(TRM_PP) && TRM_PP > 1
  // N4: token mixing reads PP channels of one position per cycle, channel
  // mixing PP positions of one channel. Cyclic banks in both dimensions give
  // both patterns one access per bank (PP x PP small banks per slot state).
#pragma HLS ARRAY_PARTITION variable = Y dim = 2 type = cyclic factor = PP
#pragma HLS ARRAY_PARTITION variable = Y dim = 3 type = cyclic factor = PP
#pragma HLS ARRAY_PARTITION variable = Z dim = 2 type = cyclic factor = PP
#pragma HLS ARRAY_PARTITION variable = Z dim = 3 type = cyclic factor = PP
#endif
#ifdef TRM_WS
  // weight-stationary engine: lane memories and T banks per state row
#ifdef TRM_WS2
#pragma HLS ARRAY_PARTITION variable = x2 dim = 2 complete
#pragma HLS ARRAY_PARTITION variable = h2 dim = 2 complete
#pragma HLS ARRAY_PARTITION variable = a2G dim = 1 complete
#pragma HLS ARRAY_PARTITION variable = a2U dim = 1 complete
#else
#pragma HLS ARRAY_PARTITION variable = wsX dim = 2 complete
#pragma HLS ARRAY_PARTITION variable = wsH dim = 2 complete
#pragma HLS ARRAY_PARTITION variable = wsR dim = 2 complete
#pragma HLS ARRAY_PARTITION variable = wsAccG dim = 1 complete
#pragma HLS ARRAY_PARTITION variable = wsAccU dim = 1 complete
#endif
#pragma HLS ARRAY_PARTITION variable = wsLut dim = 3 complete
#ifdef TRM_WS2
#pragma HLS ARRAY_PARTITION variable = S2 dim = 2 complete
#pragma HLS ARRAY_PARTITION variable = S2 dim = 4 type = cyclic factor = MV_PE
#else
#pragma HLS ARRAY_PARTITION variable = Y dim = 3 type = cyclic factor = MV_PE
#pragma HLS ARRAY_PARTITION variable = Z dim = 3 type = cyclic factor = MV_PE
#endif
#pragma HLS ARRAY_PARTITION variable = tokMg dim = 2 type = cyclic factor = MV_PE
#pragma HLS ARRAY_PARTITION variable = tokMu dim = 2 type = cyclic factor = MV_PE
#pragma HLS ARRAY_PARTITION variable = tokMd dim = 2 type = cyclic factor = MV_PE
#pragma HLS ARRAY_PARTITION variable = chMg dim = 2 type = cyclic factor = MV_PE
#pragma HLS ARRAY_PARTITION variable = chMu dim = 2 type = cyclic factor = MV_PE
#pragma HLS ARRAY_PARTITION variable = chMd dim = 2 type = cyclic factor = MV_PE
#endif
#pragma HLS ARRAY_PARTITION variable = embW dim = 1 complete
#pragma HLS ARRAY_PARTITION variable = puzW dim = 1 complete
#pragma HLS ARRAY_PARTITION variable = tokLut dim = 2 complete
#pragma HLS ARRAY_PARTITION variable = chLut dim = 2 complete
#pragma HLS ARRAY_PARTITION variable = clues dim = 1 complete
#pragma HLS ARRAY_PARTITION variable = active complete
#pragma HLS ARRAY_PARTITION variable = group complete
#pragma HLS ARRAY_PARTITION variable = roundNo complete
#pragma HLS ARRAY_PARTITION variable = stableCnt complete
  if (mode == MM_LOAD) {
    load_params(wmem);
    return;
  }
  // Groups that already certified; their queued jobs are skipped (race mode).
  ap_uint<16> doneGroup[NS];
  bool doneValid[NS];
#pragma HLS ARRAY_PARTITION variable = doneGroup complete
#pragma HLS ARRAY_PARTITION variable = doneValid complete
  int doneHead = 0;
  for (int s = 0; s < NS; ++s) {
    active[s] = false;
    doneValid[s] = false;
  }
  int next = 0, nres = 0;
  ap_uint<32> steps = 0, slotRounds = 0;

fill0:
  for (int s = 0; s < NS; ++s) {
    if (next < n_jobs) load_job(s, jobs, next++);
  }
main:
  for (int it = 0; it < MAX_JOBS * N_SUP; ++it) {
#pragma HLS LOOP_TRIPCOUNT min = 1 max = 16 avg = 16
    bool any = false;
    for (int s = 0; s < NS; ++s) any |= active[s];
    if (!any) break;
    run_round(cfg);  // lockstep: all slots share each weight fetch
    ++steps;
    int reason[NS];
    acc_t qh[NS];
    digit_t ans[NS][CELLS];
  finish:
    for (int s = 0; s < NS; ++s) {
      reason[s] = 0;
      if (!active[s]) continue;
      ++slotRounds;
      qh[s] = heads(s, ans[s]);
      roundNo[s] = roundNo[s] + 1;
      bool same = roundNo[s] > 1;
      for (int i = 0; i < CELLS; ++i) {
        if (ans[s][i] != prevAns[s][i]) same = false;
        prevAns[s][i] = ans[s][i];
      }
      bool chk = sudoku_check(ans[s], clues[s]);
      ap_uint<5> cnt = stableCnt[s];
      bool stop = stop_decide(cfg.stop, roundNo[s], qh[s], same, chk, cnt, cfg.n_sup);
      stableCnt[s] = cnt;
      if (chk && (cfg.stop.rule == RULE_CHECK || cfg.race))
        reason[s] = R_CERT;
      else if (stop)
        reason[s] = R_STOP;
    }
  kill:
    if (cfg.race) {
      for (int s = 0; s < NS; ++s) {
        if (reason[s] != R_CERT) continue;
        for (int t = 0; t < NS; ++t)
          if (t != s && active[t] && reason[t] == 0 && group[t] == group[s]) reason[t] = R_KILLED;
        doneGroup[doneHead] = group[s];
        doneValid[doneHead] = true;
        doneHead = doneHead == NS - 1 ? 0 : doneHead + 1;
      }
    }
  emit:
    for (int s = 0; s < NS; ++s) {
      if (reason[s] == 0) continue;
      write_result(s, res, nres++, reason[s], qh[s], ans[s]);
      active[s] = false;
    }
  refill:
    for (int s = 0; s < NS; ++s) {
      if (active[s]) continue;
      // Skip queued jobs whose group already certified.
      bool skip = true;
      while (skip && next < n_jobs) {
        ap_uint<16> g = jobs[next * JOB_WORDS];
        skip = false;
        if (cfg.race)
          for (int k = 0; k < NS; ++k)
            if (doneValid[k] && doneGroup[k] == g) skip = true;
        if (skip) ++next;
      }
      if (next < n_jobs) load_job(s, jobs, next++);
    }
  }
  st.steps = steps;
  st.slot_rounds = slotRounds;
  st.results = nres;
}
