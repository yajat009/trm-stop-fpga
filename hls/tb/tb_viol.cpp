// tb for top_check_viol: compares with golden vectors (experiments/novelty/make_viol_tb.py).
#include <cstdio>
#include <fstream>
#include "check_viol.h"
using namespace trm;
void top_check_viol(const digit_t grid[81], const digit_t clues[81], bool& ok, ap_uint<5>& viol);
int main(int argc, char** argv) {
  std::ifstream f(argc > 1 ? argv[1] : "build/viol/vectors.txt");
  int n; f >> n;
  int fails = 0;
  for (int t = 0; t < n; ++t) {
    digit_t g[81], c[81]; int v;
    for (int i = 0; i < 81; ++i) { f >> v; g[i] = v; }
    for (int i = 0; i < 81; ++i) { f >> v; c[i] = v; }
    int eok, ev; f >> eok >> ev;
    bool ok; ap_uint<5> viol;
    top_check_viol(g, c, ok, viol);
    if (ok != (eok != 0) || (int)viol != ev) { ++fails; std::printf("case %d MISMATCH ok %d/%d viol %d/%d\n", t, ok, eok, (int)viol, ev); }
  }
  std::printf("%s: %d/%d cases bit-exact\n", fails ? "FAIL" : "PASS", n - fails, n);
  return fails ? 1 : 0;
}
