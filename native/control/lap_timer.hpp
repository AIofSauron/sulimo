// lap_timer.hpp -- the lap times of a course run, from the estimated position (2026-12-10, Alexander: the console shows the lap time).
//
// A lap runs from one crossing of the course's first gate to the next: the time the position passes the gate's plane in its through
// direction, within `lateral_m` of the opening's centre, interpolated between two ticks. It is only a measurement: logger_node owns it
// (the `lap` event of events.txt and the console) and nothing that flies reads it.
#pragma once

#include <array>
#include <cmath>
#include <optional>

namespace ctl {

class LapTimer {
   public:
    using P3 = std::array<double, 3>;

    // the first gate's opening centre and through axis (the bundle's guidance.course.gates[0]), in the estimate's frame
    LapTimer(const P3& centre, const P3& axis, double lateral_m = 2.0, double min_lap_s = 3.0)
        : c_(centre), a_(axis), lateral_(lateral_m), min_lap_(min_lap_s) {}

    // every COURSE tick's position: the lap's time in seconds on the tick that completes one
    std::optional<double> at(double t, const P3& p) {
        double s = 0.0;
        for (size_t i = 0; i < 3; ++i) s += a_[i] * (p[i] - c_[i]);
        std::optional<double> lap;
        if (has_prev_ && prev_s_ < 0.0 && s >= 0.0) {
            const double f = -prev_s_ / (s - prev_s_);
            double d2 = 0.0;
            for (size_t i = 0; i < 3; ++i) {
                const double q = prev_p_[i] + f * (p[i] - prev_p_[i]) - c_[i];
                d2 += q * q;
            }
            const double tc = prev_t_ + f * (t - prev_t_);
            if (std::sqrt(d2) <= lateral_ && (!crossed_ || tc - *crossed_ >= min_lap_)) {
                if (crossed_) lap = tc - *crossed_;
                crossed_ = tc;
            }
        }
        has_prev_ = true;
        prev_t_ = t;
        prev_s_ = s;
        prev_p_ = p;
        return lap;
    }

    void reset() {
        has_prev_ = false;
        crossed_.reset();
    }

   private:
    P3 c_, a_;
    double lateral_, min_lap_;
    bool has_prev_ = false;
    double prev_t_ = 0.0, prev_s_ = 0.0;
    P3 prev_p_{};
    std::optional<double> crossed_;
};

}  // namespace ctl
