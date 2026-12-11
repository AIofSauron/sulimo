// runs_v2.cpp -- see runs_v2.hpp
#include "runs_v2.hpp"

#include <algorithm>
#include <climits>
#include <cstring>

namespace gv2 {

void mask_runs8(const cv::Mat& m, MaskRuns& out) {
    CV_Assert(m.type() == CV_8U);
    const int W = m.cols, H = m.rows;
    out.W = W;
    out.H = H;
    out.runs.clear();
    out.row0.assign(static_cast<size_t>(H) + 1, 0);
    for (int y = 0; y < H; y++) {
        out.row0[static_cast<size_t>(y)] = static_cast<int>(out.runs.size());
        const uint8_t* p = m.ptr<uint8_t>(y);
        int x = 0;
        while (x < W) {
            while (x + 8 <= W) {   // all-zero words
                uint64_t w;
                std::memcpy(&w, p + x, 8);
                if (w != 0) break;
                x += 8;
            }
            while (x < W && p[x] == 0) x++;
            if (x >= W) break;
            const int x0 = x;
            while (x + 8 <= W) {   // words with no zero byte
                uint64_t w;
                std::memcpy(&w, p + x, 8);
                if (((w - 0x0101010101010101ULL) & ~w & 0x8080808080808080ULL) != 0) break;
                x += 8;
            }
            while (x < W && p[x] != 0) x++;
            out.runs.push_back({y, x0, x - 1, 0});
        }
    }
    out.row0[static_cast<size_t>(H)] = static_cast<int>(out.runs.size());
    const int nr = static_cast<int>(out.runs.size());
    thread_local std::vector<int> par;
    par.resize(static_cast<size_t>(nr));
    for (int i = 0; i < nr; i++) par[static_cast<size_t>(i)] = i;
    auto find = [&](int i) {
        while (par[static_cast<size_t>(i)] != i) {
            par[static_cast<size_t>(i)] = par[static_cast<size_t>(par[static_cast<size_t>(i)])];
            i = par[static_cast<size_t>(i)];
        }
        return i;
    };
    for (int y = 1; y < H; y++) {
        int i = out.row0[static_cast<size_t>(y)], j = out.row0[static_cast<size_t>(y) - 1];
        const int ie = out.row0[static_cast<size_t>(y) + 1], je = out.row0[static_cast<size_t>(y)];
        while (i < ie && j < je) {
            const MaskRuns::Run &a = out.runs[static_cast<size_t>(i)], &b = out.runs[static_cast<size_t>(j)];
            if (a.x0 <= b.x1 + 1 && b.x0 <= a.x1 + 1) {   // 8-adjacent
                const int ra = find(i), rb = find(j);
                if (ra != rb) par[static_cast<size_t>(std::max(ra, rb))] = std::min(ra, rb);
            }
            if (a.x1 < b.x1) i++;
            else j++;
        }
    }
    out.n = 0;
    for (int i = 0; i < nr; i++) {
        const int r = find(i);
        out.runs[static_cast<size_t>(i)].comp = r == i ? out.n++ : out.runs[static_cast<size_t>(r)].comp;   // r < i: already numbered
    }
    out.area.assign(static_cast<size_t>(out.n), 0);
    out.left.assign(static_cast<size_t>(out.n), INT_MAX);
    out.top.assign(static_cast<size_t>(out.n), INT_MAX);
    out.right.assign(static_cast<size_t>(out.n), -1);
    out.bottom.assign(static_cast<size_t>(out.n), -1);
    for (const MaskRuns::Run& r : out.runs) {
        const size_t k = static_cast<size_t>(r.comp);
        out.area[k] += r.x1 - r.x0 + 1;
        out.left[k] = std::min(out.left[k], r.x0);
        out.right[k] = std::max(out.right[k], r.x1);
        out.top[k] = std::min(out.top[k], r.y);
        out.bottom[k] = std::max(out.bottom[k], r.y);
    }
}

int count_nonzero_span(const cv::Mat& m, int y, int x0, int x1) {
    const uint8_t* p = m.ptr<uint8_t>(y);
    int c = 0;
    for (int x = x0; x <= x1; x++) c += p[x] != 0;
    return c;
}

bool any_zero_span(const cv::Mat& m, int y, int x0, int x1) {
    const uint8_t* p = m.ptr<uint8_t>(y);
    for (int x = x0; x <= x1; x++)
        if (p[x] == 0) return true;
    return false;
}

}  // namespace gv2
