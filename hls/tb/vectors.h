// Reader for golden/gen_vectors.py output: "name count v0 v1 ..." per line.
#pragma once
#include <cstdio>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>

struct Vectors {
  std::map<std::string, std::vector<long long>> rec;
  bool load(const std::string& path) {
    std::ifstream f(path);
    if (!f) { std::fprintf(stderr, "cannot open %s\n", path.c_str()); return false; }
    std::string line;
    while (std::getline(f, line)) {
      std::istringstream ss(line);
      std::string name; size_t n;
      if (!(ss >> name >> n)) continue;
      std::vector<long long> v(n);
      for (size_t i = 0; i < n; ++i) ss >> v[i];
      rec[name] = std::move(v);
    }
    return true;
  }
  int cases() const { return (int)rec.at("n")[0]; }
  const std::vector<long long>& get(const std::string& name, int i) const {
    return rec.at(name + "_" + std::to_string(i));
  }
  long long scalar(const std::string& name, int i) const { return get(name, i)[0]; }
};
