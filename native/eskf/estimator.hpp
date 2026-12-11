// estimator.hpp -- start_sequence.Estimator's work in C++: stage 2c of the C++ port
// (docs/architecture/cpp-port-and-ros2.md). The FC's raw IMU counts to SI in the body frame,
// the predict and the pad updates' cadence, the `est` record every fifth sample, the recent
// motion window, the FC attitude channel, and the rest window's statistics for the seed --
// operation for operation over the filter's C++ core (eskf15_core.hpp with the stage-2a
// orchestration). The Python face is onboard/seqlib/native_est.py (NativeEstimator), which
// keeps the lock, the clock readings and the logging.
//
// Numerics: numpy's where the original is numpy -- np.radians / np.degrees as x * (pi/180) and
// x * (180/pi), ndarray.mean / .std along axis 0 of (N, 3) sequential by rows, np.trace as
// 0.0 plus numpy's pairwise sum, int(t * 1e6) truncating.
#pragma once

#include <deque>
#include <optional>
#include <tuple>
#include <vector>

#include "eskf15_core.hpp"

namespace eskf {
namespace est {

struct Consts {
    double g = 9.80665;               // seqlib.consts.G
    double acc_1g = 512.0;            // ACC_1G
    double gyro_per_dps = 16.4;       // GYRO_PER_DPS
    double pad_update_min_dt = 0.02;  // PAD_UPDATE_MIN_DT
    double imu_lag_s = 0.0;           // ESKF15_IMU_LAG_S: on_imu predicts each sample this long before its reply
    double acc_lag_s = 0.0;           // ESKF15_ACC_LAG_S: the accelerometer's age beyond imu_lag_s, led out of the
                                      // specific force the predict integrates (a + acc_lag_s * da/dt) once the filter
                                      // is armed (the liftoff); on the pad the raw sample. 0: off
    double acc_lead_max_dt = 0.05;    // a sample this long after the previous one (a gap) is predicted without the lead
};

struct EstRecord {                    // the `est` topic's 19 values, in its field order
    double v[19];
};

struct RestStats {                    // Estimator.rest_window's dict
    long n = 0;
    V3 a_mean, w_mean;
    double a_norm = 0, a_std = 0, w_std = 0;
    MatX w_samples;                   // N x 3
};

class EstimatorCore {
   public:
    EstimatorCore(Core& e, const M3& axes, Consts c);

    // Estimator.on_imu: `predicted` says whether the filter predicted (the caller times that);
    // the record is the `est` topic's, every fifth predicted sample.
    std::optional<EstRecord> on_imu(double t, const std::array<double, 3>& acc, const std::array<double, 3>& gyr,
                                    bool& predicted);
    void on_attitude(double t, double roll_deg, double pitch_deg);
    void convert(const std::array<double, 3>& acc, const std::array<double, 3>& gyr, V3& a, V3& w) const;
    // (max |w| deg/s, max ||a| - g| m/s2) over the last window_s before `now`; nullopt: no samples
    std::optional<std::pair<double, double>> motion(double now, double window_s) const;
    // (p, v, euler rad, sigma_p)
    std::tuple<V3, V3, V3, double> pose() const;
    void rest_begin();
    RestStats rest_end();
    double seed(const V3& a_mean, const MatX* w_samples, double yaw_rad);
    void set_armed();

    Core& e;
    M3 axes;
    Consts c;
    bool has_t_prev = false;
    double t_prev = 0.0;
    bool has_a_prev = false;          // the previous sample's specific force (acc_lag_s's derivative)
    V3 a_prev;
    long n = 0;
    bool collect_rest = false;
    std::vector<std::pair<V3, V3>> rest_buf;
    bool on_pad = false;
    long n_pad_zupt = 0;
    double t_pad_update = -std::numeric_limits<double>::infinity();
    bool predict_enabled = false;
    std::deque<std::array<double, 3>> recent;   // (t, |w| deg/s, ||a| - g|), at most 256

   private:
    EstRecord record() const;
};

}  // namespace est
}  // namespace eskf
