// Full-model test: trm_top vs golden/run_model.py trace, bit for bit.
// Checks host-controlled rounds (MODE_FIRST_ROUND / MODE_NEXT_ROUND) and the
// on-chip loop (MODE_SOLVE, fixed-budget stop) for every puzzle in the trace.
// Usage: tb_model <model_dir>   (params.txt, trace.txt from run_model.py)
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "trm_model.h"
#include "vectors.h"

using namespace trm;

int main(int argc, char** argv) {
  std::string dir = argc > 1 ? argv[1] : "build/model";
  // Parameter stream: every record of params.txt, in file order.
  std::vector<ap_int<32>> wmem;
  {
    std::ifstream f(dir + "/params.txt");
    if (!f) { std::printf("cannot open %s/params.txt\n", dir.c_str()); return 2; }
    std::string line;
    while (std::getline(f, line)) {
      std::istringstream ss(line);
      std::string name; size_t n; long long v;
      ss >> name >> n;
      for (size_t i = 0; i < n; ++i) { ss >> v; wmem.push_back(ap_int<32>(v)); }
    }
  }
  if ((int)wmem.size() != trm_param_words()) {
    std::printf("param stream has %zu words, loader expects %d\n", wmem.size(), trm_param_words());
    return 1;
  }
  Vectors tr;
  if (!tr.load(dir + "/trace.txt")) return 2;
  const auto& c = tr.rec.at("cfg");
  RunCfg cfg;
  cfg.n_sup = c[0]; cfg.t_rec = c[1]; cfg.n_lat = c[2];
  cfg.stop.rule = RULE_FIXED; cfg.stop.k = c[0]; cfg.stop.halt_thresh = 0; cfg.stop.stable_n = 1;

  digit_t puzzle[CELLS], ans[CELLS];
  RunOut out;
  trm_top(MODE_LOAD, wmem.data(), puzzle, cfg, ans, out);

  int fails = 0, checked = 0;
  const int np = tr.cases();
  for (int i = 0; i < np; ++i) {
    const auto& pz = tr.get("puzzle", i);
    for (int k = 0; k < CELLS; ++k) puzzle[k] = pz[k];
    // Host-controlled rounds.
    std::vector<digit_t> last(CELLS);
    for (int r = 1; r <= (int)cfg.n_sup; ++r) {
      std::string key = "r" + std::to_string(r) + "_" + std::to_string(i);
      if (!tr.rec.count(key)) break;
      const auto& g = tr.rec.at(key);
      trm_top(r == 1 ? MODE_FIRST_ROUND : MODE_NEXT_ROUND, nullptr, puzzle, cfg, ans, out);
      int bad = 0;
      for (int k = 0; k < CELLS; ++k) bad += ans[k] != g[k];
      bool ok = bad == 0 && out.q_halt == g[81] && out.same_as_prev == (g[82] != 0) &&
                out.check_ok == (g[83] != 0) && out.stop == (g[84] != 0) && out.rounds == r;
      std::printf("puzzle %d round %d: %s (q_halt %lld vs %lld, %d cell mismatches)\n", i, r,
                  ok ? "match" : "MISMATCH", (long long)out.q_halt, g[81], bad);
      fails += !ok;
      ++checked;
      for (int k = 0; k < CELLS; ++k) last[k] = ans[k];
    }
    // On-chip loop with the fixed-budget stop rule must end at the same answer.
    trm_top(MODE_SOLVE, nullptr, puzzle, cfg, ans, out);
    int bad = 0;
    for (int k = 0; k < CELLS; ++k) bad += ans[k] != last[k];
    bool ok = bad == 0 && out.stop && out.rounds == cfg.n_sup;
    std::printf("puzzle %d solve mode: %s (stopped after %d rounds)\n", i, ok ? "match" : "MISMATCH",
                (int)out.rounds);
    fails += !ok;
    ++checked;
  }
  std::printf("%s: %d/%d checks bit-exact vs golden model\n", fails ? "FAIL" : "PASS", checked - fails,
              checked);
  return fails ? 1 : 0;
}
