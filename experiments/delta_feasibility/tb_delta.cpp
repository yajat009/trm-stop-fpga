// Checks for the delta probe. Self-contained (no vector files).
#include <cstdio>
#include <cstdlib>

#include "delta_top.h"

using namespace trm;

static q8_t W[CH_HID][D], WT[D][CH_HID];

int main() {
  std::srand(298);
  for (int o = 0; o < CH_HID; ++o)
    for (int i = 0; i < D; ++i) WT[i][o] = W[o][i] = q8_t(std::rand() % 255 - 127);
  int fails = 0;
  for (int pe = 0; pe < 3; ++pe) {
    for (int thr = 0; thr <= 4; thr += 2) {
      q8_t x[D], sent[D];
      acc_t y[CH_HID];
      for (int i = 0; i < D; ++i) { x[i] = q8_t(std::rand() % 255 - 127); sent[i] = 0; }
      long long emitted = 0, total = 0;
      for (int step = 0; step < 12; ++step) {
        // Inputs drift: each changes with probability 30%, by a small amount.
        if (step)
          for (int i = 0; i < D; ++i)
            if (std::rand() % 10 < 3) {
              int v = (int)x[i] + std::rand() % 7 - 3;
              x[i] = q8_t(v > 127 ? 127 : v < -127 ? -127 : v);
            }
        int n = pe == 2 ? top_delta_pe128(WT, x, thr, step == 0, y) : pe ? top_delta_pe64(WT, x, thr, step == 0, y) : top_delta_pe32(WT, x, thr, step == 0, y);
        emitted += n; total += D;
        // Reference: mirror the encoder rule, then y must equal W * sent exactly.
        for (int i = 0; i < D; ++i) {
          int d = (int)x[i] - (int)sent[i];
          if ((d < 0 ? -d : d) > thr) sent[i] = x[i];
        }
        for (int o = 0; o < CH_HID; ++o) {
          long long ref = 0, dense = 0;
          for (int i = 0; i < D; ++i) { ref += (int)W[o][i] * (int)sent[i]; dense += (int)W[o][i] * (int)x[i]; }
          if ((long long)y[o] != ref) { if (fails < 10) std::printf("pe%d thr%d step%d o%d: %lld vs %lld\n", 32 << pe, thr, step, o, (long long)y[o], ref); ++fails; }
          if (thr == 0 && ref != dense) ++fails;
        }
      }
      std::printf("PE=%d thr=%d: %.1f%% of inputs sent over 12 steps\n", 32 << pe, thr, 100.0 * emitted / total);
    }
  }
  // Dense baselines must equal W x exactly.
  {
    q8_t x[D];
    acc_t y64[CH_HID], y128[CH_HID];
    for (int i = 0; i < D; ++i) x[i] = q8_t(std::rand() % 255 - 127);
    top_dense_pe64(W, x, y64);
    top_dense_pe128(W, x, y128);
    for (int o = 0; o < CH_HID; ++o) {
      long long ref = 0;
      for (int i = 0; i < D; ++i) ref += (int)W[o][i] * (int)x[i];
      if ((long long)y64[o] != ref || (long long)y128[o] != ref) ++fails;
    }
  }
  std::printf("%s: delta accumulators %s\n", fails ? "FAIL" : "PASS",
              fails ? "wrong" : "equal W*last_sent exactly (and the dense result at thr=0)");
  return fails != 0;
}
