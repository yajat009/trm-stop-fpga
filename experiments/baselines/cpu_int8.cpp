// Plain C++ int8 TRM for CPUs: the same integer arithmetic as the FPGA engine
// and golden/trm_model.py IntTRM (requant, SiLU table, RMSNorm with the rsqrt
// table), so its answers and halting logits are bit-identical. It is the
// int8-vs-int8 CPU baseline (branch larger). Claude, 2026-12-04.
//
// Batch 1: one puzzle at a time. The int8 x int8 -> int32 products are
// written as plain loops so the compiler vectorizes them (NEON sdot on Apple
// M-series with -mcpu=native, AVX-512 / VNNI on Xeon with -march=native).
// OpenMP splits each matrix product over its output rows.
//
//   clang++ -O3 -mcpu=native -std=c++17 -fopenmp ... cpu_int8.cpp -o cpu_int8
//   ./cpu_int8 <params.txt> <puzzles.txt> <rounds> [threads] [--bench seconds]
// puzzles.txt: one puzzle per line, 81 digits (0 = empty).
// Output per puzzle and round: q_halt and the 81 answer digits (for the
// bit-exact check against the golden model), then the timing.
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

#include "../../hls/include/rsqrt_lut.h"
#if defined(__ARM_FEATURE_DOTPROD)
#include <arm_neon.h>
#elif defined(__AVX512BW__)
#include <immintrin.h>
#endif

namespace {
constexpr int D = 256, L = 97, PUZ = 16, CELLS = 81, LP = 128, TH = 512, CH = 768, VOCAB = 11, NL = 2;

std::map<std::string, std::vector<int64_t>> P;

const std::vector<int64_t>& par(const std::string& k) {
  auto it = P.find(k);
  if (it == P.end()) { std::fprintf(stderr, "missing %s\n", k.c_str()); std::exit(2); }
  return it->second;
}

inline int64_t rsr(int64_t v, int s) { return (v + (int64_t(1) << (s - 1))) >> s; }
inline int64_t sat(int64_t v, int bits) {
  const int64_t hi = (int64_t(1) << (bits - 1)) - 1, lo = -hi - 1;
  return v > hi ? hi : v < lo ? lo : v;
}
inline int64_t requant(int64_t acc, int64_t m, int s, int bits) { return sat(rsr(acc * m, s), bits); }

struct Block {  // one SwiGLU mixing block
  std::vector<int8_t> Wg, Wu, Wd;  // [HID][IN], [HID][IN], [OUT][HID]
  std::vector<int64_t> mg, mu, md;
  int8_t lut[256];
  int64_t mh, m_in;
  int sg, su, sh, sd, s_in, rsh;
  int IN, HID, OUT;
};
Block blk[NL][2];  // [layer][0 = token, 1 = channel]
std::vector<int16_t> embed, puzw, yinit, zinit;
std::vector<int8_t> lm, qw;
int64_t qb, mhead, ghead_unused, gtok, gch;
int shead, gshift;

std::vector<int8_t> i8(const std::vector<int64_t>& v) { return std::vector<int8_t>(v.begin(), v.end()); }
std::vector<int16_t> i16(const std::vector<int64_t>& v) { return std::vector<int16_t>(v.begin(), v.end()); }

void load(const char* path) {
  std::ifstream f(path);
  std::string line;
  while (std::getline(f, line)) {
    std::istringstream ss(line);
    std::string name; size_t n;
    ss >> name >> n;
    std::vector<int64_t> v(n);
    for (auto& x : v) ss >> x;
    P[name] = std::move(v);
  }
  embed = i16(par("embed")); puzw = i16(par("puz")); yinit = i16(par("y_init")); zinit = i16(par("z_init"));
  lm = i8(par("lm")); qw = i8(par("q_w"));
  qb = par("q_b")[0]; mhead = par("m_head")[0]; shead = (int)par("s_head")[0];
  gtok = par("g_tok")[0]; gch = par("g_ch")[0]; gshift = (int)par("gshift")[0];
  for (int l = 0; l < NL; ++l)
    for (int t = 0; t < 2; ++t) {
      std::string p = "l" + std::to_string(l) + (t ? ".ch." : ".tok.");
      Block& b = blk[l][t];
      b.Wg = i8(par(p + "Wg")); b.Wu = i8(par(p + "Wu")); b.Wd = i8(par(p + "Wd"));
      b.mg = par(p + "mg"); b.mu = par(p + "mu"); b.md = par(p + "md");
      auto lu = par(p + "lut");
      for (int i = 0; i < 256; ++i) b.lut[i] = (int8_t)lu[i];
      b.mh = par(p + "mh")[0]; b.sg = (int)par(p + "sg")[0]; b.su = (int)par(p + "su")[0];
      b.sh = (int)par(p + "sh")[0]; b.sd = (int)par(p + "sd")[0]; b.m_in = par(p + "m_in")[0];
      b.s_in = (int)par(p + "s_in")[0]; b.rsh = (int)par(p + "rsh")[0];
      b.IN = t ? D : LP; b.HID = t ? CH : TH; b.OUT = t ? D : L;
    }
}

// C[n][o] = sum_k A[n][k] * W[o][k]   (int8 x int8 -> int32, exact)
#if defined(__ARM_FEATURE_DOTPROD)
// NEON sdot micro-kernel: 4 streams x 4 outputs per step, 16 k per instruction
// group (K is a multiple of 16 for every matrix of this model).
inline int32_t hsum(int32x4_t v) { return vaddvq_s32(v); }
double g_gemm_s = 0;
void gemm_impl(const int8_t* A, int N, int K, const int8_t* W, int O, int32_t* C) {
  const int Ob = (O + 3) / 4;
#pragma omp parallel for schedule(static)
  for (int ob = 0; ob < Ob; ++ob) {
    const int o0 = ob * 4, on = O - o0 < 4 ? O - o0 : 4;
    const int8_t* w[4];
    for (int j = 0; j < 4; ++j) w[j] = W + (size_t)(o0 + (j < on ? j : 0)) * K;
    for (int n0 = 0; n0 < N; n0 += 4) {
      const int nn = N - n0 < 4 ? N - n0 : 4;
      const int8_t* a[4];
      for (int i = 0; i < 4; ++i) a[i] = A + (size_t)(n0 + (i < nn ? i : 0)) * K;
      int32x4_t acc[4][4];
      for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) acc[i][j] = vdupq_n_s32(0);
      for (int k = 0; k < K; k += 16) {
        int8x16_t av[4], wv[4];
        for (int i = 0; i < 4; ++i) av[i] = vld1q_s8(a[i] + k);
        for (int j = 0; j < 4; ++j) wv[j] = vld1q_s8(w[j] + k);
        for (int i = 0; i < 4; ++i)
          for (int j = 0; j < 4; ++j) acc[i][j] = vdotq_s32(acc[i][j], av[i], wv[j]);
      }
      for (int i = 0; i < nn; ++i)
        for (int j = 0; j < on; ++j) C[(size_t)(n0 + i) * O + o0 + j] = hsum(acc[i][j]);
    }
  }
}
#elif defined(__AVX512BW__)
// AVX-512 micro-kernel (Xeon): int8 -> int16, then VNNI vpdpwssd (or madd + add),
// 4 streams x 4 outputs, 32 k per step (K is a multiple of 32 for every matrix).
double g_gemm_s = 0;
inline __m512i dot16(__m512i acc, __m512i a, __m512i w) {
#if defined(__AVX512VNNI__)
  return _mm512_dpwssd_epi32(acc, a, w);
#else
  return _mm512_add_epi32(acc, _mm512_madd_epi16(a, w));
#endif
}
void gemm_impl(const int8_t* A, int N, int K, const int8_t* W, int O, int32_t* C) {
  const int Ob = (O + 3) / 4;
#pragma omp parallel for schedule(static)
  for (int ob = 0; ob < Ob; ++ob) {
    const int o0 = ob * 4, on = O - o0 < 4 ? O - o0 : 4;
    const int8_t* w[4];
    for (int j = 0; j < 4; ++j) w[j] = W + (size_t)(o0 + (j < on ? j : 0)) * K;
    for (int n0 = 0; n0 < N; n0 += 4) {
      const int nn = N - n0 < 4 ? N - n0 : 4;
      const int8_t* a[4];
      for (int i = 0; i < 4; ++i) a[i] = A + (size_t)(n0 + (i < nn ? i : 0)) * K;
      __m512i acc[4][4];
      for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j) acc[i][j] = _mm512_setzero_si512();
      for (int k = 0; k < K; k += 32) {
        __m512i av[4], wv[4];
        for (int i = 0; i < 4; ++i) av[i] = _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i*)(a[i] + k)));
        for (int j = 0; j < 4; ++j) wv[j] = _mm512_cvtepi8_epi16(_mm256_loadu_si256((const __m256i*)(w[j] + k)));
        for (int i = 0; i < 4; ++i)
          for (int j = 0; j < 4; ++j) acc[i][j] = dot16(acc[i][j], av[i], wv[j]);
      }
      for (int i = 0; i < nn; ++i)
        for (int j = 0; j < on; ++j) C[(size_t)(n0 + i) * O + o0 + j] = _mm512_reduce_add_epi32(acc[i][j]);
    }
  }
}
#else
double g_gemm_s = 0;
void gemm_impl(const int8_t* A, int N, int K, const int8_t* W, int O, int32_t* C) {
#pragma omp parallel for schedule(static)
  for (int o = 0; o < O; ++o) {
    const int8_t* w = W + (size_t)o * K;
    for (int n = 0; n < N; ++n) {
      const int8_t* a = A + (size_t)n * K;
      int32_t s = 0;
#pragma clang loop vectorize(enable)
      for (int k = 0; k < K; ++k) s += (int16_t)a[k] * (int16_t)w[k];
      C[(size_t)n * O + o] = s;
    }
  }
}
#endif
void gemm(const int8_t* A, int N, int K, const int8_t* W, int O, int32_t* C) {
  auto t0 = std::chrono::steady_clock::now();
  gemm_impl(A, N, K, W, O, C);
  g_gemm_s += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

void rmsnorm_rows(int64_t* R, int N, int M, int64_t g, int16_t* out, bool transposed_out) {
#pragma omp parallel for schedule(static)
  for (int n = 0; n < N; ++n) {
    const int64_t* r = R + (size_t)n * M;
    int64_t ss = 0;
    for (int j = 0; j < M; ++j) ss += r[j] * r[j];
    if (ss == 0) {
      for (int j = 0; j < M; ++j) (transposed_out ? out[(size_t)j * D + n] : out[(size_t)n * M + j]) = 0;
      continue;
    }
    int e = 63 - __builtin_clzll((unsigned long long)ss);
    int k = e & ~1;
    int64_t m = k >= 8 ? ss >> (k - 8) : ss << (8 - k);
    int64_t rg = (int64_t)trm::RSQRT_LUT[m - 256] * g;
    int sh = 15 + gshift + (k >> 1);
    for (int j = 0; j < M; ++j) {
      int16_t v = (int16_t)sat(rsr(r[j] * rg, sh), 16);
      if (transposed_out) out[(size_t)j * D + n] = v;
      else out[(size_t)n * M + j] = v;
    }
  }
}

struct Work {
  std::vector<int8_t> a, h;
  std::vector<int32_t> g, u, dn;
  std::vector<int64_t> r;
  Work() : a(D * LP), h(D * CH), g(D * CH), u(D * CH), dn(D * D), r(D * D) {}
};

// One mixing block on state H[L][D] (int16).
void mix(int16_t* H, const Block& b, bool tok, Work& w) {
  const int N = tok ? D : L;
  if (tok) {
#pragma omp parallel for schedule(static)
    for (int d = 0; d < D; ++d)
      for (int p = 0; p < LP; ++p)
        w.a[(size_t)d * LP + p] = p < L ? (int8_t)requant(H[p * D + d], b.m_in, b.s_in, 8) : 0;
  } else {
#pragma omp parallel for schedule(static)
    for (int i = 0; i < L * D; ++i) w.a[i] = (int8_t)requant(H[i], b.m_in, b.s_in, 8);
  }
  gemm(w.a.data(), N, b.IN, b.Wg.data(), b.HID, w.g.data());
  gemm(w.a.data(), N, b.IN, b.Wu.data(), b.HID, w.u.data());
#pragma omp parallel for schedule(static)
  for (int n = 0; n < N; ++n)
    for (int o = 0; o < b.HID; ++o) {
      size_t i = (size_t)n * b.HID + o;
      int64_t gq = requant(w.g[i], b.mg[o], b.sg, 8), uq = requant(w.u[i], b.mu[o], b.su, 8);
      w.h[i] = (int8_t)requant((int64_t)b.lut[gq + 128] * uq, b.mh, b.sh, 8);
    }
  gemm(w.h.data(), N, b.HID, b.Wd.data(), b.OUT, w.dn.data());
#pragma omp parallel for schedule(static)
  for (int n = 0; n < N; ++n)
    for (int o = 0; o < b.OUT; ++o) {
      int64_t t = requant(w.dn[(size_t)n * b.OUT + o], b.md[o], b.sd, 16);
      int64_t hv = tok ? H[o * D + n] : H[n * D + o];
      int64_t base = b.rsh == 0 ? hv : rsr(hv, b.rsh);
      w.r[(size_t)n * b.OUT + o] = sat(base + t, 16);
    }
  rmsnorm_rows(w.r.data(), N, b.OUT, tok ? gtok : gch, H, tok);
}

void net(int16_t* H, const int16_t* O, const uint8_t* clues, bool zmode, Work& w) {
#pragma omp parallel for schedule(static)
  for (int p = 0; p < L; ++p)
    for (int j = 0; j < D; ++j) {
      int64_t xv = p < PUZ ? puzw[p * D + j] : embed[(clues[p - PUZ] + 1) * D + j];
      int64_t inj = zmode ? sat(O[p * D + j] + xv, 16) : O[p * D + j];
      H[p * D + j] = (int16_t)sat(H[p * D + j] + inj, 16);
    }
  for (int l = 0; l < NL; ++l) {
    mix(H, blk[l][0], true, w);
    mix(H, blk[l][1], false, w);
  }
}

int64_t heads(const int16_t* Y, uint8_t* ans) {
  int8_t a[D];
  int64_t q = 0;
  for (int p = 0; p < L; ++p) {
    if (p != 0 && p < PUZ) continue;
    for (int j = 0; j < D; ++j) a[j] = (int8_t)requant(Y[p * D + j], mhead, shead, 8);
    if (p == 0) {
      q = qb;
      for (int j = 0; j < D; ++j) q += (int64_t)a[j] * qw[j];
    } else {
      int best = 0;
      int64_t bv = 0;
      for (int v = 0; v < VOCAB; ++v) {
        int64_t s = 0;
        for (int j = 0; j < D; ++j) s += (int64_t)a[j] * lm[v * D + j];
        if (v == 0 || s > bv) { bv = s; best = v; }
      }
      ans[p - PUZ] = best > 0 ? best - 1 : 0;
    }
  }
  return q;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc < 4) { std::fprintf(stderr, "usage: cpu_int8 params.txt puzzles.txt rounds [threads] [--bench s]\n"); return 1; }
  load(argv[1]);
  const int rounds = std::atoi(argv[3]);
  int threads = argc > 4 ? std::atoi(argv[4]) : 0;
  double bench = 0;
  for (int i = 1; i < argc; ++i) if (!std::strcmp(argv[i], "--bench") && i + 1 < argc) bench = std::atof(argv[i + 1]);
#ifdef _OPENMP
  if (threads > 0) omp_set_num_threads(threads);
  threads = omp_get_max_threads();
#else
  threads = 1;
#endif
  std::vector<std::vector<uint8_t>> puzzles;
  {
    std::ifstream f(argv[2]);
    std::string s;
    while (f >> s) {
      std::vector<uint8_t> p(CELLS);
      for (int i = 0; i < CELLS; ++i) p[i] = s[i] - '0';
      puzzles.push_back(p);
    }
  }
  Work w;
  std::vector<int16_t> Y(L * D), Z(L * D);
  uint8_t ans[CELLS];
  auto run_round = [&](const uint8_t* clues) {
    for (int t = 0; t < 3; ++t) {
      for (int i = 0; i < 6; ++i) net(Z.data(), Y.data(), clues, true, w);
      net(Y.data(), Z.data(), clues, false, w);
    }
  };
  auto init = [&]() {
    for (int p = 0; p < L; ++p)
      for (int j = 0; j < D; ++j) { Y[p * D + j] = yinit[j]; Z[p * D + j] = zinit[j]; }
  };
  if (bench <= 0) {
    for (auto& pz : puzzles) {
      init();
      for (int r = 1; r <= rounds; ++r) {
        run_round(pz.data());
        int64_t q = heads(Y.data(), ans);
        std::printf("%d %lld ", r, (long long)q);
        for (int i = 0; i < CELLS; ++i) std::printf("%d", ans[i]);
        std::printf("\n");
      }
    }
    return 0;
  }
  // timing: whole rounds (21 passes + heads) on the first puzzle, batch 1
  init();
  run_round(puzzles[0].data());  // warm-up
  int n = 0;
  auto t0 = std::chrono::steady_clock::now();
  double el = 0;
  do {
    run_round(puzzles[0].data());
    heads(Y.data(), ans);
    ++n;
    el = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  } while (el < bench);
  std::printf("{\"impl\": \"cpp_int8\", \"threads\": %d, \"rounds\": %d, \"ms_per_round\": %.3f, \"gemm_share\": %.2f}\n", threads, n, 1e3 * el / n, g_gemm_s / (el + 1e-9));
  return 0;
}
