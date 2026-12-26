// SPDX-License-Identifier: Apache-2.0
// Layouts of a seat for the programs here: a small one for a shared card, or the model's own out of a file (store.py writes it).
#pragma once
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "../store.h"

// A line of keys or values as the launches here need it.
struct Far {
  int64_t at;  // bytes from the first line of a seat
  int32_t places, bytes;  // of a group
};

struct Layout {
  std::vector<std::vector<ink::store::RingC>> rings;
  std::vector<std::vector<ink::store::LineC>> lines;
  ink::store::PlanC plan{};

  // Three stages with 4, 8 and 4 lines and a few rings each, a little apart so that nothing hides a write beside its place. In FP16 a row has 16,384 places; `eight`: the lines are in 8 bits but
  // the last two, and a row has 14,560: 1,820 groups of eight places in 2 MiB.
  static Layout small(int seats, int rows, int longest, int pages, int marks, bool eight) {
    Layout l;
    l.plan.stages = 3, l.plan.seats = seats, l.plan.rows = rows, l.plan.longest = longest, l.plan.seconds_a_token = 1.0 / 15000;
    const int windows[] = {5, 3, 9};
    const ink::store::LineC half{1, 256, 4 << 20}, bits8{8, 1152, 2 << 20};
    for (int n : {4, 8, 4}) l.lines.emplace_back(n, eight ? bits8 : half);
    if (eight) l.lines[2][2] = l.lines[2][3] = half;
    for (int s = 0; s < 3; ++s) {
      std::vector<ink::store::RingC> r;
      int64_t at = 0;
      auto put = [&](int32_t rows_, int32_t bytes, int32_t keep, int32_t history) {
        r.push_back({at, rows_, bytes, keep, history});
        at += int64_t(rows_) * bytes + 512;
      };
      for (int i = 0; i < windows[s]; ++i) put(1088, 256, 1024, 0);
      put(32, 1024, 4, 1), put(32, 9216, 4, 1), put(32, 9216, 4, 1);
      int64_t mark = 0;
      for (const auto& x : r) mark += int64_t(x.keep) * x.row_bytes;
      int64_t unit = 0;
      for (const auto& x : l.lines[s]) unit += x.page();
      l.plan.stage[s].units = pages + marks * int((mark + unit - 1) / unit);
      l.plan.stage[s].fixed_bytes = at;
      l.rings.push_back(std::move(r));
    }
    return l;
  }
  static Layout file(const char* path) {
    Layout l;
    FILE* f = std::fopen(path, "r");
    auto next = [&] {
      long long x;
      if (!f || std::fscanf(f, "%lld", &x) != 1) std::printf("FAIL no plan in %s\n", path), std::exit(1);
      return x;
    };
    l.plan.stages = int(next()), l.plan.seats = int(next()), l.plan.longest = int(next()), l.plan.rows = int(next()), l.plan.seconds_a_token = 1.0 / double(next());
    for (int s = 0; s < l.plan.stages; ++s) {
      ink::store::StageC& st = l.plan.stage[s];
      std::vector<ink::store::LineC> lines;
      lines.resize(size_t(next()));
      for (auto& x : lines) x.places = int(next()), x.bytes = int(next()), x.piece = next();
      l.lines.push_back(std::move(lines));
      st.fixed_bytes = next(), st.units = int(next());
      std::vector<ink::store::RingC> r;
      for (int n = int(next()); n; --n) {
        ink::store::RingC x{};
        x.at = next(), x.rows = int(next()), x.row_bytes = int(next()), x.keep = int(next()), x.history = int(next());
        r.push_back(x);
      }
      l.rings.push_back(std::move(r));
    }
    std::fclose(f);
    return l;
  }
  const ink::store::PlanC& ready(int devices) {
    for (int s = 0; s < plan.stages; ++s) {
      ink::store::StageC& st = plan.stage[s];
      st.ring = rings[s].data(), st.rings = int(rings[s].size()), st.line = lines[s].data(), st.lines = int(lines[s].size());
    }
    for (int c = 0; c < plan.stages * ink::store::Board; ++c) plan.device[c] = c % devices;
    return plan;
  }
  std::vector<Far> far(int stage) const {
    std::vector<Far> out;
    int64_t at = 0;
    for (const auto& x : lines[stage]) out.push_back({at, x.places, x.bytes}), at += x.upto(plan.longest);
    return out;
  }
  int64_t seat_bytes(int stage) const {
    int64_t n = 0;
    for (const auto& x : lines[stage]) n += x.upto(plan.longest);
    return n;
  }
  ink::store::Rows rows() const {
    std::vector<ink::store::LineC> all;
    for (const auto& stage : lines) all.insert(all.end(), stage.begin(), stage.end());
    return {all, plan.longest};
  }
};
