// frame_deadline.hpp -- the per-frame, per-stage deadline (frame_deadline_ms, Neel 2026-11-17: "33.3 ms for all detector types and
// combinations"; docs/runbooks/use-gsc.md, "The frame deadline"). Each pipeline stage (V3 / the main net, GSC's net, GSC's chain, GSC's
// publisher) finishes its work on a frame within frame_deadline_ms of the moment IT picked that frame up, so every stage keeps up
// with the 30 Hz camera and nothing queues. The work that can be cut is cut largest / nearest first, and the top item is always
// finished (minimum-1: a frame never publishes nothing because of the deadline); an overrun is flagged and counted. The delay itself
// is not this header's business: every row keeps its capture stamp and the fusion applies it in the past (the ESKF rewind).
//
// Wall clock (std::chrono::steady_clock) on whatever machine runs it: a deadline met on the laptop is not met on the Orin.
// Header only, no dependencies: the detector (native/detector_v2), GSC (native/gsc) and the ROS nodes share it.
#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <vector>

namespace aigp {
namespace dl {

using clk = std::chrono::steady_clock;

inline clk::duration ms_dur(double ms) {
    return std::chrono::duration_cast<clk::duration>(std::chrono::duration<double, std::milli>(ms));
}
inline double ms_between(clk::time_point a, clk::time_point b) { return std::chrono::duration<double, std::milli>(b - a).count(); }

// An absolute cut time; off = no deadline (frame_deadline_ms 0: every item is done, the flown behaviour exactly)
struct Deadline {
    bool on = false;
    clk::time_point t{};
    static Deadline after(clk::time_point start, double ms) {
        Deadline d;
        if (ms > 0.0 && std::isfinite(ms)) {
            d.on = true;
            d.t = start + ms_dur(ms);
        }
        return d;
    }
    bool passed(clk::time_point now) const { return on && now > t; }
    bool passed() const { return on && clk::now() > t; }
    double left_ms(clk::time_point now) const { return on ? ms_between(now, t) : INFINITY; }
    double left_ms() const { return left_ms(clk::now()); }
    // a millisecond budget measured from `start` (the existing DET_V2 / VIS budgets) capped at this deadline: the smaller of the two;
    // budget_ms <= 0 (off) and a deadline: the deadline alone. Never below 1e-9 when anything caps it (the budget code's "> 0 = on").
    double cap_budget_ms(double budget_ms, clk::time_point start) const {
        if (!on) return budget_ms;
        const double left = std::max(ms_between(start, t), 1e-9);
        return budget_ms > 0.0 ? std::min(budget_ms, left) : left;
    }
};

// The time a stage keeps back for what follows its last cut point (the merge, the post stages, the publish): an integral controller
// on the frames that were cut. Such a frame should end `margin_ms` before its deadline; the reserve moves by gain x the miss, inside
// [lo, hi]. It learns the machine it runs on (the Orin's tail is about 3x the laptop's) without a tuned constant.
class Reserve {
public:
    Reserve(double init_ms = 4.0, double lo_ms = 0.0, double hi_ms = 15.0, double gain = 0.3, double margin_ms = 0.5)
        : r_(init_ms), lo_(lo_ms), hi_(hi_ms), gain_(gain), margin_(margin_ms) {}
    double ms() const { return r_; }
    // end_minus_deadline_ms: when the cut frame ended against its (stage) deadline; > 0 an overrun
    void update(double end_minus_deadline_ms) {
        if (!std::isfinite(end_minus_deadline_ms)) return;
        r_ = std::clamp(r_ + gain_ * (end_minus_deadline_ms + margin_), lo_, hi_);
    }
    void set_hi(double hi_ms) { hi_ = std::max(lo_, hi_ms); r_ = std::min(r_, hi_); }

private:
    double r_, lo_, hi_, gain_, margin_;
};

// Camera frames a stage never saw (newest-frame: a slow frame is replaced by the next), counted from the capture stamps' gaps
// against the camera period (learnt from the smallest gaps; 30 Hz to start)
class StampGaps {
public:
    explicit StampGaps(double period_s = 1.0 / 30.0) : period_(period_s) {}
    // t: this frame's capture stamp (s); returns the frames skipped before it
    long add(double t) {
        long skip = 0;
        if (last_ > -1e300 && t > last_) {
            const double dt = t - last_;
            if (dt < 1.5 * period_) period_ += 0.05 * (dt - period_);       // a normal gap: track the camera's period
            skip = std::max(0L, static_cast<long>(std::lround(dt / period_)) - 1);
        }
        if (t > last_) last_ = t;
        skipped_ += skip;
        return skip;
    }
    long skipped() const { return skipped_; }
    double period_s() const { return period_; }

private:
    double period_, last_ = -1e301;
    long skipped_ = 0;
};

// p (0..100) of a sample, linear between ranks (numpy's default); NaN for none
inline double pct(std::vector<double> v, double p) {
    if (v.empty()) return NAN;
    std::sort(v.begin(), v.end());
    const double r = p / 100.0 * static_cast<double>(v.size() - 1);
    const size_t lo = static_cast<size_t>(std::floor(r)), hi = std::min(lo + 1, v.size() - 1);
    return v[lo] + (r - static_cast<double>(lo)) * (v[hi] - v[lo]);
}

// A stage's deadline record: frames, frames cut (some work dropped), frames over the deadline (the top item alone overran, or an
// uncuttable part did), the stage's own time from pick-up a frame (bounded sample)
struct StageStats {
    long frames = 0, cut = 0, overrun = 0;
    std::vector<double> ms;                // pick-up -> done, a frame
    void add(double stage_ms, bool was_cut, bool over) {
        ++frames;
        cut += was_cut ? 1 : 0;
        overrun += over ? 1 : 0;
        if (ms.size() < 200000) ms.push_back(stage_ms);
    }
};

}  // namespace dl
}  // namespace aigp
