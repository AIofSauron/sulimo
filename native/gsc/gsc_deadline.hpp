// gsc_deadline.hpp -- frame_deadline_ms inside GSC's chain (Chain::set_deadline; native/common/frame_deadline.hpp): which groups of a
// picture run, in which order, and which are dropped when the cut passes. Header only (no CUDA, no OpenCV): Chain::publish uses it,
// and tools/test_gsc_deadline.py runs it on a simulated late frame.
//
//   - Near groups are PROTECTED: a group whose predicted range (GroupInfo::range_m) is under protect_m (6 m) is never cut, nor is
//     the group with the most cells. The range is known only where the two pre-solve estimates agree: the median depth vote and the
//     range the group's pixel extent implies, within x 1.5 (Chain::publish). They run first, most cells first, and the frame overruns
//     rather than drop one (an overrun is flagged and counted; newest-frame then skips a picture, which costs less than a near fix:
//     consistency over coverage). Close fixes are the valuable ones.
//   - The rest run oldest first (age: the frames in a row a group there was dropped, so no far gate starves over a pass of busy
//     frames), then most cells first (the evidence: a sparse spurious group never outranks a real gate).
//   Measured (2026-11-17, ml_gsc 0200 / 0135, every group run, 13 549 groups): the groups that published nothing (61 %) were sparse
//   (fill 0.02 against 0.4 - 0.5) with the vote and the extent x 5 apart (votes 0.3 - 0.5 m, which outranked the real gate under a
//   nearest-vote order); the groups that gave a valid row had 685 - 4086 cells (p50) and their two estimates within 7 %; most cells
//   first put the valid group first in its frame 88 - 95 % of the time (the nearest vote: 35 - 37 %).
//   - Admission: of the unprotected groups only as many start as the time left allows, at a running estimate of the time one wave of
//     `threads` groups takes (none measured yet: every group starts).
//   - The cut: a stage item of an unprotected group that would START after the cut drops its group WHOLE -- a group is never
//     published on part of its evidence (a print score without its E2h, say). Items already running finish.
//   - Off (no deadline): the identity order, every group, nothing dropped: the chain's result exactly as without it.
#pragma once

#include <algorithm>
#include <atomic>
#include <cmath>
#include <memory>
#include <vector>

#include "../common/frame_deadline.hpp"

namespace gsc {

struct GroupInfo {
    double range_m = 1e9;      // the predicted range where the depth vote and the extent agree (Chain::publish), else 1e9 (unknown)
    double d_vote_m = 0;       // the median depth vote
    double r_ext_m = 0;        // the range the pixel extent implies (stage 1's apparent-size model, f 2.7 / extent)
    double extent_px = 0;      // the larger side of its cells' bounding box (net pixels)
    double u = 0, v = 0;       // the median of its cells' centre votes (net pixels), to find it again on the next frame
    size_t cells = 0;
    int age = 0;               // the frames in a row a group here was dropped (0: it ran on the last frame, or is new)
};

class GroupCut {
public:
    // threads: the stage loops' threads; wave_ms: the running estimate of one wave (<= 0: not measured yet); protect_m: the range
    // under which a group is never cut
    GroupCut(const aigp::dl::Deadline& dl, const std::vector<GroupInfo>& info, int threads, double wave_ms, double protect_m = 6.0)
        : dl_(dl), ng_(static_cast<int>(info.size())), threads_(std::max(1, threads)), order_(info.size()), rank_(info.size(), 0),
          admitted_(info.size(), 1), protected_(info.size(), 0), late_(new std::atomic<char>[std::max<size_t>(1, info.size())]) {
        for (int g = 0; g < ng_; ++g) {
            order_[g] = g;
            late_[g].store(0);
        }
        n_admit_ = ng_;
        if (dl_.on && ng_ > 0) {
            int big = 0;
            for (int g = 1; g < ng_; ++g)
                if (info[g].cells > info[big].cells) big = g;
            for (int g = 0; g < ng_; ++g) protected_[g] = (g == big || info[g].range_m < protect_m) ? 1 : 0;
            std::stable_sort(order_.begin(), order_.end(), [&](int a, int b) {
                if (protected_[a] != protected_[b]) return protected_[a] > protected_[b];
                if (!protected_[a] && info[a].age != info[b].age) return info[a].age > info[b].age;
                return info[a].cells > info[b].cells;
            });
            n_protected_ = 0;
            for (int g = 0; g < ng_; ++g) n_protected_ += protected_[g];
            if (wave_ms > 0.0) {
                // the protected groups take their waves first; the others fill what is left
                const int waves = std::max(0, static_cast<int>(std::floor(dl_.left_ms() / wave_ms)));
                n_admit_ = std::clamp(std::max(n_protected_, waves * threads_), n_protected_, ng_);
            }
        }
        for (int i = 0; i < ng_; ++i) rank_[order_[i]] = i;
        for (int i = n_admit_; i < ng_; ++i) admitted_[order_[i]] = 0;
    }

    int size() const { return ng_; }
    int order(int i) const { return order_[i]; }     // the i-th group to run
    int rank(int g) const { return rank_[g]; }
    int n_admit() const { return n_admit_; }
    int n_protected() const { return n_protected_; }
    bool is_protected(int g) const { return protected_[g] != 0; }
    bool on() const { return dl_.on; }

    // at the start of a stage item of group g (any thread): true = skip it, the group is out of this frame
    bool out_of_frame(int g) {
        if (!admitted_[g] || late_[g].load(std::memory_order_relaxed)) return true;
        if (dl_.on && !protected_[g] && dl_.passed()) {
            late_[g].store(1, std::memory_order_relaxed);
            return true;
        }
        return false;
    }
    // after the stage loops: the group was not admitted, or was cut
    bool dropped(int g) const { return !admitted_[g] || late_[g].load(std::memory_order_relaxed); }
    int n_cut_admit() const { return ng_ - n_admit_; }
    int n_cut_late() const {
        int n = 0;
        for (int g = 0; g < ng_; ++g) n += late_[g].load() ? 1 : 0;
        return n;
    }

    // the wave estimate for the next frame from this one's work time (the chain's total less its picture preparation): up fast,
    // down slowly; a frame that ran out (a late cut) raises it by 10 %
    double next_wave_ms(double wave_ms, double work_ms) const {
        if (!dl_.on || n_admit_ <= 0) return wave_ms;
        const double waves = std::ceil(static_cast<double>(n_admit_) / static_cast<double>(threads_));
        const double meas = std::max(0.0, work_ms) / std::max(1.0, waves);
        if (n_cut_late() > 0) return wave_ms > 0.0 ? wave_ms * 1.1 : meas;
        if (wave_ms <= 0.0) return meas;
        return wave_ms + (meas > wave_ms ? 0.5 : 0.1) * (meas - wave_ms);
    }

private:
    aigp::dl::Deadline dl_;
    int ng_, threads_, n_admit_ = 0, n_protected_ = 0;
    std::vector<int> order_, rank_;
    std::vector<char> admitted_, protected_;
    std::unique_ptr<std::atomic<char>[]> late_;
};

}  // namespace gsc
