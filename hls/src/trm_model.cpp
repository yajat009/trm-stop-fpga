// Full int8 TRM accelerator: on-chip weights, token/channel-mixing layers,
// z/y recursion state machine, output and halting heads, stop unit.
// Bit-exact contract: golden/trm_model.py (IntTRM).
#include "trm_model.h"

#include "matvec.h"
#include "requant.h"
#include "rmsnorm.h"
#include "sudoku_check.h"
#include "swiglu.h"

using namespace trm;

// ---------------------------------------------------------------------------
// On-chip parameter memory (URAM/BRAM after synthesis), filled by MODE_LOAD.
// ---------------------------------------------------------------------------
static q8_t tokWg[N_LAYERS][TOK_HID][L_PAD], tokWu[N_LAYERS][TOK_HID][L_PAD];
static q8_t tokWd[N_LAYERS][L][TOK_HID];
static q8_t chWg[N_LAYERS][CH_HID][D], chWu[N_LAYERS][CH_HID][D], chWd[N_LAYERS][D][CH_HID];
static q8_t tokLut[N_LAYERS][256], chLut[N_LAYERS][256];
static mult_t tokMg[N_LAYERS][TOK_HID], tokMu[N_LAYERS][TOK_HID], tokMd[N_LAYERS][L];
static mult_t chMg[N_LAYERS][CH_HID], chMu[N_LAYERS][CH_HID], chMd[N_LAYERS][D];
static SwiGluQ tokQ[N_LAYERS], chQ[N_LAYERS];
static q16_t embW[VOCAB][D], puzW[PUZ_EMB][D], yInit[D], zInit[D];
static q8_t lmW[VOCAB][D], qW[D];
static acc_t qBias;
static mult_t mHead;
static shift_t sHead;
static gain_t gTok, gCh;
static shift_t gShift;

// Puzzle state, kept across calls for host-controlled rounds.
static q16_t X[L][D], Y[L][D], Z[L][D], INJ[L][D];
static digit_t clues[CELLS], prevAns[CELLS];
static ap_uint<5> roundNo, stableCnt;

// ---------------------------------------------------------------------------
// Parameter stream loader. Order must match golden/run_model.py export().
// ---------------------------------------------------------------------------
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

void ld_q(Reader& r, SwiGluQ& q) {
  q.mh = r.next(); q.sg = r.next(); q.su = r.next(); q.sh = r.next(); q.sd = r.next();
  q.m_in = r.next(); q.s_in = r.next(); q.rsh = r.next();
}

int trm_load(const ap_int<32>* wmem) {
  Reader r{wmem, 0};
  ld<q16_t, VOCAB, D>(r, embW);
  ld<q16_t, PUZ_EMB, D>(r, puzW);
  ld<q16_t, D>(r, yInit);
  ld<q16_t, D>(r, zInit);
  ld<q8_t, VOCAB, D>(r, lmW);
  ld<q8_t, D>(r, qW);
  qBias = r.next(); mHead = r.next(); sHead = r.next();
  gTok = r.next(); gCh = r.next(); gShift = r.next();
  for (int l = 0; l < N_LAYERS; ++l) {
    ld<q8_t, TOK_HID, L_PAD>(r, tokWg[l]);
    ld<q8_t, TOK_HID, L_PAD>(r, tokWu[l]);
    ld<q8_t, L, TOK_HID>(r, tokWd[l]);
    ld<q8_t, 256>(r, tokLut[l]);
    ld<mult_t, TOK_HID>(r, tokMg[l]);
    ld<mult_t, TOK_HID>(r, tokMu[l]);
    ld<mult_t, L>(r, tokMd[l]);
    ld_q(r, tokQ[l]);
    ld<q8_t, CH_HID, D>(r, chWg[l]);
    ld<q8_t, CH_HID, D>(r, chWu[l]);
    ld<q8_t, D, CH_HID>(r, chWd[l]);
    ld<q8_t, 256>(r, chLut[l]);
    ld<mult_t, CH_HID>(r, chMg[l]);
    ld<mult_t, CH_HID>(r, chMu[l]);
    ld<mult_t, D>(r, chMd[l]);
    ld_q(r, chQ[l]);
  }
  return r.p;
}

// ---------------------------------------------------------------------------
// Network
// ---------------------------------------------------------------------------
inline q16_t res_shift(q16_t v, ap_uint<4> s) {
#pragma HLS INLINE
  return s == 0 ? v : q16_t(rshift_round((long long)v, (int)s));
}

// Token mixing: for each channel, SwiGLU over the 97 positions, residual, RMSNorm over positions.
void tok_mix(q16_t H[L][D], int l) {
  const SwiGluQ& q = tokQ[l];
tok_ch:
  for (int d = 0; d < D; ++d) {
    q8_t a[L_PAD];
    q16_t t[L], r[L], o[L];
#pragma HLS ARRAY_PARTITION variable = a type = cyclic factor = MV_PE
  gather:
    for (int p = 0; p < L_PAD; ++p) {
#pragma HLS PIPELINE II = 1
      a[p] = p < L ? requant<8>(acc_t(H[p][d]), q.m_in, q.s_in) : q8_t(0);
    }
    swiglu<L_PAD, L, TOK_HID, MV_PE>(a, tokWg[l], tokWu[l], tokWd[l], tokLut[l], tokMg[l],
                                     tokMu[l], tokMd[l], q, t);
  resid:
    for (int p = 0; p < L; ++p) {
#pragma HLS PIPELINE II = 1
      r[p] = sat<16>((long long)res_shift(H[p][d], q.rsh) + (long long)t[p]);
    }
    rmsnorm<L>(r, gTok, gShift, o);
  scatter:
    for (int p = 0; p < L; ++p) {
#pragma HLS PIPELINE II = 1
      H[p][d] = o[p];
    }
  }
}

// Channel mixing: for each position, SwiGLU over the 256 channels, residual, RMSNorm over channels.
void ch_mix(q16_t H[L][D], int l) {
  const SwiGluQ& q = chQ[l];
ch_pos:
  for (int p = 0; p < L; ++p) {
    q8_t a[D];
    q16_t c[D], r[D];
#pragma HLS ARRAY_PARTITION variable = a type = cyclic factor = MV_PE
  gather:
    for (int j = 0; j < D; ++j) {
#pragma HLS PIPELINE II = 1
      a[j] = requant<8>(acc_t(H[p][j]), q.m_in, q.s_in);
    }
    swiglu<D, D, CH_HID, MV_PE>(a, chWg[l], chWu[l], chWd[l], chLut[l], chMg[l], chMu[l],
                                chMd[l], q, c);
  resid:
    for (int j = 0; j < D; ++j) {
#pragma HLS PIPELINE II = 1
      r[j] = sat<16>((long long)res_shift(H[p][j], q.rsh) + (long long)c[j]);
    }
    rmsnorm<D>(r, gCh, gShift, H[p]);
  }
}

// h = layers(sat16(h + inj))
void net(q16_t H[L][D], q16_t I[L][D]) {
add:
  for (int p = 0; p < L; ++p)
    for (int j = 0; j < D; ++j) {
#pragma HLS PIPELINE II = 1
      H[p][j] = sat<16>((long long)H[p][j] + (long long)I[p][j]);
    }
layers:
  for (int l = 0; l < N_LAYERS; ++l) {
    tok_mix(H, l);
    ch_mix(H, l);
  }
}

void init_state(const digit_t puzzle[CELLS]) {
init:
  for (int p = 0; p < L; ++p)
    for (int j = 0; j < D; ++j) {
#pragma HLS PIPELINE II = 1
      X[p][j] = p < PUZ_EMB ? puzW[p][j] : embW[(int)puzzle[p - PUZ_EMB] + 1][j];
      Y[p][j] = yInit[j];
      Z[p][j] = zInit[j];
    }
copy:
  for (int i = 0; i < CELLS; ++i) {
    clues[i] = puzzle[i];
    prevAns[i] = 0;
  }
  roundNo = 0;
  stableCnt = 0;
}

// One supervision round: T times { n times z = net(z, y + x); y = net(y, z) }.
void run_round(const RunCfg& cfg) {
rec:
  for (int t = 0; t < (int)cfg.t_rec; ++t) {
#pragma HLS LOOP_TRIPCOUNT min = 1 max = 3 avg = 3
  inj:
    for (int p = 0; p < L; ++p)
      for (int j = 0; j < D; ++j) {
#pragma HLS PIPELINE II = 1
        INJ[p][j] = sat<16>((long long)Y[p][j] + (long long)X[p][j]);
      }
  lat:
    for (int i = 0; i < (int)cfg.n_lat; ++i) {
#pragma HLS LOOP_TRIPCOUNT min = 1 max = 6 avg = 6
      net(Z, INJ);
    }
    net(Y, Z);
  }
}

// Output heads on y: per-cell argmax digit, and the halting logit from position 0.
acc_t heads(digit_t ans[CELLS]) {
  q8_t a[D];
  acc_t lg[VOCAB];
#pragma HLS ARRAY_PARTITION variable = a type = cyclic factor = MV_PE
  acc_t qh = 0;
rows:
  for (int p = 0; p < PUZ_EMB + CELLS; ++p) {
    if (p != 0 && p < PUZ_EMB) continue;
  quant:
    for (int j = 0; j < D; ++j) {
#pragma HLS PIPELINE II = 1
      a[j] = requant<8>(acc_t(Y[p][j]), mHead, sHead);
    }
    if (p == 0) {
      qh = halt_logit<D>(a, qW, qBias);
    } else {
      matvec<D, VOCAB, MV_PE>(lmW, a, lg);
      int best = 0;
    amax:
      for (int v = 1; v < VOCAB; ++v)
        if (lg[v] > lg[best]) best = v;
      ans[p - PUZ_EMB] = best > 0 ? best - 1 : 0;
    }
  }
  return qh;
}

void finish_round(const RunCfg& cfg, digit_t answer[CELLS], RunOut& out) {
  digit_t ans[CELLS];
  acc_t qh = heads(ans);
  roundNo = roundNo + 1;
  bool same = roundNo > 1;
cmp:
  for (int i = 0; i < CELLS; ++i) {
    if (ans[i] != prevAns[i]) same = false;
    prevAns[i] = ans[i];
    answer[i] = ans[i];
  }
  bool chk = sudoku_check(ans, clues);
  out.rounds = roundNo;
  out.q_halt = qh;
  out.same_as_prev = same;
  out.check_ok = chk;
  out.stop = stop_decide(cfg.stop, roundNo, qh, same, chk, stableCnt, cfg.n_sup);
}

}  // namespace

int trm::trm_param_words() {
  return VOCAB * D + PUZ_EMB * D + 2 * D + VOCAB * D + D + 6 +
         N_LAYERS * (2 * TOK_HID * L_PAD + L * TOK_HID + 256 + 2 * TOK_HID + L + 8 +
                     2 * CH_HID * D + D * CH_HID + 256 + 2 * CH_HID + D + 8);
}

void trm_top(int mode, const ap_int<32>* wmem, const digit_t puzzle[CELLS], const RunCfg& cfg,
             digit_t answer[CELLS], RunOut& out) {
#pragma HLS INTERFACE m_axi port = wmem offset = slave bundle = gmem depth = 1600000
#pragma HLS INTERFACE s_axilite port = mode
#pragma HLS INTERFACE s_axilite port = cfg
#pragma HLS INTERFACE s_axilite port = out
#pragma HLS INTERFACE s_axilite port = puzzle
#pragma HLS INTERFACE s_axilite port = answer
#pragma HLS INTERFACE s_axilite port = return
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
#pragma HLS ARRAY_PARTITION variable = lmW type = cyclic factor = MV_PE dim = 2
  if (mode == MODE_LOAD) {
    trm_load(wmem);
    return;
  }
  if (mode == MODE_SOLVE || mode == MODE_FIRST_ROUND) init_state(puzzle);
  if (mode == MODE_SOLVE) {
  rounds:
    for (int r = 0; r < N_SUP; ++r) {
#pragma HLS LOOP_TRIPCOUNT min = 1 max = 16 avg = 16
      run_round(cfg);
      finish_round(cfg, answer, out);
      if (out.stop) break;
    }
  } else {
    run_round(cfg);
    finish_round(cfg, answer, out);
  }
}
