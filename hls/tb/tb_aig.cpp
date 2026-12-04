// Testbench for aig_check: vectors from experiments/logicsyn/make_aig_tb.py.
// Each line: k target_hex expected lit0 .. lit48
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <ap_int.h>
bool aig_check(ap_uint<64> target, const ap_uint<6> lits[49], ap_uint<3> k);
int main(int argc, char** argv) {
  std::ifstream f(std::string(argc > 1 ? argv[1] : "build/aig_vec") + "/vectors.txt");
  std::string line; int n = 0, bad = 0;
  while (std::getline(f, line)) {
    std::istringstream ss(line);
    int k, exp; std::string hex; ss >> k >> hex >> exp;
    ap_uint<6> lits[49];
    for (int i = 0; i < 49; ++i) { int v; ss >> v; lits[i] = v; }
    unsigned long long t = std::stoull(hex, nullptr, 16);
    bool got = aig_check(ap_uint<64>(t), lits, k);
    if ((int)got != exp) ++bad;
    ++n;
  }
  std::printf("%s: %d vectors, %d mismatches\n", (bad || !n) ? "FAIL" : "PASS", n, bad);
  return bad || !n;
}
