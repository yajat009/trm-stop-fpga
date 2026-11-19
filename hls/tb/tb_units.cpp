// Bit-exact unit tests: every HLS top vs golden/trm_int.py vectors.
// Usage: tb_units <vector_dir>
#include <cstdio>
#include <string>
#include <vector>

#include "requant.h"
#include "units_top.h"
#include "vectors.h"

using namespace trm;

static int g_fail = 0;
#define CHECK(cond, ...)                         \
  do {                                           \
    if (!(cond)) {                               \
      if (g_fail < 20) std::printf(__VA_ARGS__); \
      ++g_fail;                                  \
    }                                            \
  } while (0)

static std::string dir;
static Vectors load(const char* name) {
  Vectors v;
  if (!v.load(dir + "/" + name)) std::exit(2);
  return v;
}

static void test_requant() {
  Vectors v = load("requant.txt");
  const auto &acc = v.get("acc", 0), &m = v.get("m", 0), &s = v.get("s", 0);
  const auto &o8 = v.get("o8", 0), &o16 = v.get("o16", 0);
  for (size_t i = 0; i < acc.size(); ++i) {
    long long r8 = requant<8>(acc_t(acc[i]), mult_t(m[i]), shift_t(s[i]));
    long long r16 = requant<16>(acc_t(acc[i]), mult_t(m[i]), shift_t(s[i]));
    CHECK(r8 == o8[i] && r16 == o16[i], "requant[%zu]: got %lld/%lld want %lld/%lld\n", i, r8, r16,
          o8[i], o16[i]);
  }
  std::printf("requant   : %zu cases\n", acc.size());
}

static void test_matvec() {
  Vectors v = load("matvec.txt");
  static q8_t W[CH_HID][D];
  q8_t x[D];
  acc_t y[CH_HID];
  for (int c = 0; c < v.cases(); ++c) {
    const auto &Wv = v.get("W", c), &xv = v.get("x", c), &yv = v.get("y", c);
    for (int o = 0; o < CH_HID; ++o)
      for (int i = 0; i < D; ++i) W[o][i] = Wv[o * D + i];
    for (int i = 0; i < D; ++i) x[i] = xv[i];
    top_matvec(W, x, y);
    for (int o = 0; o < CH_HID; ++o)
      CHECK(y[o] == yv[o], "matvec c%d o%d: got %d want %lld\n", c, o, (int)y[o], yv[o]);
  }
  std::printf("matvec    : %d cases\n", v.cases());
}

static void test_rmsnorm() {
  Vectors v = load("rmsnorm.txt");
  q16_t x[D], out[D], xt[L], outt[L];
  for (int c = 0; c < v.cases(); ++c) {
    const auto &xv = v.get("x", c), &yv = v.get("y", c);
    const gain_t g = v.scalar("g", c);
    const shift_t gs = v.scalar("gshift", c);
    if ((int)xv.size() == D) {
      for (int i = 0; i < D; ++i) x[i] = xv[i];
      top_rmsnorm(x, g, gs, out);
      for (int i = 0; i < D; ++i)
        CHECK(out[i] == yv[i], "rmsnorm c%d j%d: got %d want %lld\n", c, i, (int)out[i], yv[i]);
    } else {
      for (int i = 0; i < L; ++i) xt[i] = xv[i];
      top_rmsnorm_tok(xt, g, gs, outt);
      for (int i = 0; i < L; ++i)
        CHECK(outt[i] == yv[i], "rmsnorm97 c%d j%d: got %d want %lld\n", c, i, (int)outt[i], yv[i]);
    }
  }
  std::printf("rmsnorm   : %d cases (N = 256 and 97)\n", v.cases());
}

static void test_swiglu() {
  Vectors v = load("swiglu.txt");
  static q8_t Wg[CH_HID][D], Wu[CH_HID][D], Wd[D][CH_HID];
  static mult_t mg[CH_HID], mu[CH_HID], md[D];
  q8_t x[D], lut[256];
  q16_t out[D];
  for (int c = 0; c < v.cases(); ++c) {
    const auto &xv = v.get("x", c), &gv = v.get("Wg", c), &uv = v.get("Wu", c),
               &dv = v.get("Wd", c), &lv = v.get("lut", c), &yv = v.get("y", c);
    for (int o = 0; o < CH_HID; ++o)
      for (int i = 0; i < D; ++i) { Wg[o][i] = gv[o * D + i]; Wu[o][i] = uv[o * D + i]; }
    for (int o = 0; o < D; ++o)
      for (int i = 0; i < CH_HID; ++i) Wd[o][i] = dv[o * CH_HID + i];
    for (int i = 0; i < D; ++i) x[i] = xv[i];
    for (int i = 0; i < 256; ++i) lut[i] = lv[i];
    for (int i = 0; i < CH_HID; ++i) { mg[i] = v.get("mg", c)[i]; mu[i] = v.get("mu", c)[i]; }
    for (int i = 0; i < D; ++i) md[i] = v.get("md", c)[i];
    SwiGluQ q;
    q.sg = v.scalar("sg", c); q.su = v.scalar("su", c);
    q.mh = v.scalar("mh", c); q.sh = v.scalar("sh", c); q.sd = v.scalar("sd", c);
    q.m_in = 1; q.s_in = 1; q.rsh = 0;
    top_swiglu(x, Wg, Wu, Wd, lut, mg, mu, md, q, out);
    for (int i = 0; i < D; ++i)
      CHECK(out[i] == yv[i], "swiglu c%d j%d: got %d want %lld\n", c, i, (int)out[i], yv[i]);
  }
  std::printf("swiglu    : %d cases\n", v.cases());
}

static void test_sudoku() {
  Vectors v = load("sudoku.txt");
  digit_t grid[81], clues[81];
  int n_ok = 0;
  for (int c = 0; c < v.cases(); ++c) {
    const auto &gv = v.get("grid", c), &cv = v.get("clues", c);
    for (int i = 0; i < 81; ++i) { grid[i] = gv[i]; clues[i] = cv[i]; }
    bool want = v.scalar("ok", c) != 0;
    bool got = top_sudoku_check(grid, clues);
    n_ok += want;
    CHECK(got == want, "sudoku c%d: got %d want %d\n", c, got, want);
  }
  std::printf("sudoku    : %d cases (%d valid)\n", v.cases(), n_ok);
}

static void test_stop() {
  Vectors v = load("stop.txt");
  for (int c = 0; c < v.cases(); ++c) {
    const auto &cfgv = v.get("cfg", c), &q = v.get("q", c), &same = v.get("same", c),
               &chk = v.get("chk", c), &stop = v.get("stop", c);
    StopCfg cfg;
    cfg.rule = cfgv[0]; cfg.k = cfgv[1]; cfg.halt_thresh = cfgv[2]; cfg.stable_n = cfgv[3];
    ap_uint<5> cnt = 0;
    for (size_t r = 0; r < q.size(); ++r) {
      bool got = top_stop_unit(cfg, ap_uint<5>(r + 1), acc_t(q[r]), same[r] != 0, chk[r] != 0, cnt);
      CHECK(got == (stop[r] != 0), "stop c%d r%zu: got %d want %lld\n", c, r + 1, got, stop[r]);
    }
  }
  std::printf("stop unit : %d cases\n", v.cases());
}

int main(int argc, char** argv) {
  dir = argc > 1 ? argv[1] : "../build/vectors";
  test_requant();
  test_matvec();
  test_rmsnorm();
  test_swiglu();
  test_sudoku();
  test_stop();
  if (g_fail) {
    std::printf("FAIL: %d mismatches\n", g_fail);
    return 1;
  }
  std::printf("PASS: all units bit-exact vs golden model\n");
  return 0;
}
