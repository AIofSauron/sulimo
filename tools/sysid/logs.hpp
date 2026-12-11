// A recorded run's CSVs (csv/*.csv, onboard/export_aigplog.py), read by column name, for the
// simulator's fits (docs/architecture/simulator.md §6). Header-only.
#pragma once

#include <algorithm>
#include <cmath>
#include <fstream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace aigp {
namespace sysid {

// one CSV: its columns as doubles (a column that is not a number reads NaN), and its text columns
struct Table {
    std::vector<std::string> names;
    std::map<std::string, std::vector<double>> num;
    std::map<std::string, std::vector<std::string>> text;
    size_t rows = 0;

    bool has(const std::string& c) const { return num.count(c) > 0; }
    const std::vector<double>& col(const std::string& c) const {
        auto it = num.find(c);
        if (it == num.end()) throw std::runtime_error("logs: no column " + c);
        return it->second;
    }
    const std::vector<std::string>& str(const std::string& c) const {
        auto it = text.find(c);
        if (it == text.end()) throw std::runtime_error("logs: no column " + c);
        return it->second;
    }
};

inline Table read_csv(const std::string& path) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("logs: cannot read " + path);
    Table t;
    std::string line;
    std::getline(f, line);
    if (!line.empty() && line.back() == '\r') line.pop_back();   // a CSV written with CRLF
    std::stringstream hs(line);
    for (std::string c; std::getline(hs, c, ',');) t.names.push_back(c);
    for (const std::string& c : t.names) {
        t.num[c].clear();
        t.text[c].clear();
    }
    while (std::getline(f, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        if (line.empty()) continue;
        std::stringstream ss(line);
        size_t k = 0;
        for (std::string v; k < t.names.size(); ++k) {
            if (!std::getline(ss, v, ',')) v.clear();
            char* end = nullptr;
            const double x = std::strtod(v.c_str(), &end);
            t.num[t.names[k]].push_back(end != v.c_str() ? x : NAN);
            t.text[t.names[k]].push_back(v);
        }
        ++t.rows;
    }
    return t;
}

// the value of column `y` at time `t` by linear interpolation on column `x` (sorted)
inline double at(const std::vector<double>& x, const std::vector<double>& y, double t) {
    if (x.empty()) return NAN;
    if (t <= x.front()) return y.front();
    if (t >= x.back()) return y.back();
    const size_t k = std::upper_bound(x.begin(), x.end(), t) - x.begin();
    const double a = (t - x[k - 1]) / (x[k] - x[k - 1]);
    return y[k - 1] + a * (y[k] - y[k - 1]);
}

}  // namespace sysid
}  // namespace aigp
