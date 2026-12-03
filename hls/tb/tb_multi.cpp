// trm_multi test: records must equal experiments/novelty/ref_controller.py
// (driven by the numpy golden model), bit for bit.
// Usage: tb_multi <dir>  (params.txt, jobs.txt, expected.txt from make_multi_tb.py)
#include <cstdio>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "trm_multi.h"

using namespace trm;

int main(int argc, char** argv) {
  std::string dir = argc > 1 ? argv[1] : "build/multi_fast";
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
  if ((int)wmem.size() != trm_multi_param_words()) {
    std::printf("param stream has %zu words, loader expects %d\n", wmem.size(), trm_multi_param_words());
    return 1;
  }
  std::ifstream fj(dir + "/jobs.txt");
  long long n_sup, t_rec, n_lat, rule, k, thresh, stable_n, race, n_jobs;
  fj >> n_sup >> t_rec >> n_lat >> rule >> k >> thresh >> stable_n >> race >> n_jobs;
  std::vector<ap_uint<32>> jobs(n_jobs * JOB_WORDS);
  for (auto& w : jobs) { long long v; fj >> v; w = v; }
  if (race) {  // trm_multi.h: in race mode the copies of a group must be queued contiguously
    for (long long i = 1; i < n_jobs; ++i)
      for (long long j = 0; j + 1 < i; ++j)
        if (jobs[i * JOB_WORDS] == jobs[j * JOB_WORDS] && jobs[(i - 1) * JOB_WORDS] != jobs[i * JOB_WORDS]) {
          std::printf("FAIL: group %u is not queued contiguously\n", (unsigned)jobs[i * JOB_WORDS]);
          return 1;
        }
  }
  MultiCfg cfg;
  cfg.n_sup = n_sup; cfg.t_rec = t_rec; cfg.n_lat = n_lat; cfg.race = race;
  cfg.stop.rule = rule; cfg.stop.k = k; cfg.stop.halt_thresh = thresh; cfg.stop.stable_n = stable_n;
  std::vector<ap_uint<32>> res(n_jobs * RES_WORDS);
  MultiStats st;
  trm_multi(MM_LOAD, wmem.data(), jobs.data(), 0, res.data(), cfg, st);
  trm_multi(MM_RUN, wmem.data(), jobs.data(), (int)n_jobs, res.data(), cfg, st);

  std::ifstream fe(dir + "/expected.txt");
  long long nrec, steps, slot_rounds;
  fe >> nrec >> steps >> slot_rounds;
  int fails = 0;
  if ((long long)st.results != nrec || (long long)st.steps != steps || (long long)st.slot_rounds != slot_rounds) {
    std::printf("STATS MISMATCH: results %d/%lld steps %d/%lld slot_rounds %d/%lld\n", (int)st.results, nrec,
                (int)st.steps, steps, (int)st.slot_rounds, slot_rounds);
    ++fails;
  }
  for (long long r = 0; r < nrec; ++r) {
    int bad = 0;
    long long v[RES_WORDS];
    for (int i = 0; i < RES_WORDS; ++i) fe >> v[i];
    for (int i = 0; i < RES_WORDS; ++i) {
      long long got = i == 3 ? (long long)ap_int<32>(res[r * RES_WORDS + i]) : (long long)res[r * RES_WORDS + i];
      if (got != v[i] && bad < 4) std::printf("  word %d got %lld want %lld\n", i, got, v[i]);
      bad += got != v[i];
    }
    std::printf("record %lld: job %lld reason %lld rounds %lld q %lld: %s\n", r, v[0], v[1], v[2], v[3],
                bad ? "MISMATCH" : "match");
    fails += bad != 0;
  }
  std::printf("%s: NS=%d, %lld records, %d steps, %d slot-rounds\n", fails ? "FAIL" : "PASS", NS, nrec,
              (int)st.steps, (int)st.slot_rounds);
  return fails ? 1 : 0;
}
