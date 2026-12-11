// estimator.cpp -- see estimator.hpp. Each method is start_sequence.Estimator's of the same name.
#include "estimator.hpp"

#include <cmath>
#include <limits>

namespace eskf {
namespace est {

namespace {
constexpr double NPY_PI = 3.141592653589793238462643383279502884;
constexpr double DEG2RAD = NPY_PI / 180.0;    // np.radians, math.radians
constexpr double RAD2DEG = 180.0 / NPY_PI;    // np.degrees

// np.trace of a 3x3 diagonal block: 0.0 + numpy's pairwise_sum of three (npcompat.hpp np_sum)
double trace3(const Eigen::Map<const M15>& P, int i0) {
    double res = 0.0;
    res += P(i0, i0);
    res += P(i0 + 1, i0 + 1);
    res += P(i0 + 2, i0 + 2);
    double acc = 0.0;
    acc += res;
    return acc;
}

double pymax0(double x) { return 0.0 > x ? 0.0 : x; }        // max(x, 0.0)

// numpy maximum.reduce over three: NaN propagates
double npmax3(double a, double b, double c) {
    double m = a;
    for (double x : {b, c}) m = (m >= x || std::isnan(m)) ? m : x;
    return m;
}

// (N, 3).mean(axis=0) / .std(axis=0): sequential by rows (numpy reduces a strided axis in order)
V3 col_mean(const std::vector<V3>& X) {
    V3 s = X[0];
    for (size_t i = 1; i < X.size(); ++i)
        for (int k = 0; k < 3; ++k) s(k) = s(k) + X[i](k);
    const double N = static_cast<double>(X.size());
    return V3(s(0) / N, s(1) / N, s(2) / N);
}
V3 col_std(const std::vector<V3>& X) {
    const V3 m = col_mean(X);                  // numpy _var: the mean the same way
    const double N = static_cast<double>(X.size());
    V3 s;
    for (size_t i = 0; i < X.size(); ++i)
        for (int k = 0; k < 3; ++k) {
            const double d = X[i](k) - m(k);
            const double sq = d * d;
            s(k) = i == 0 ? sq : s(k) + sq;
        }
    return V3(std::sqrt(s(0) / N), std::sqrt(s(1) / N), std::sqrt(s(2) / N));
}
}  // namespace

EstimatorCore::EstimatorCore(Core& e_, const M3& axes_, Consts c_) : e(e_), axes(axes_), c(c_) {}

void EstimatorCore::convert(const std::array<double, 3>& acc, const std::array<double, 3>& gyr, V3& a, V3& w) const {
    const double ka = c.g / c.acc_1g;
    a = mv3(axes, V3(acc[0] * ka, acc[1] * ka, acc[2] * ka));
    const V3 wr((gyr[0] / c.gyro_per_dps) * DEG2RAD, (gyr[1] / c.gyro_per_dps) * DEG2RAD,
                (gyr[2] / c.gyro_per_dps) * DEG2RAD);
    w = mv3(axes, wr);
}

std::optional<EstRecord> EstimatorCore::on_imu(double t, const std::array<double, 3>& acc,
                                               const std::array<double, 3>& gyr, bool& predicted) {
    predicted = false;
    t = t - c.imu_lag_s;                       // when the FC sampled it, not when its reply arrived
    V3 a, w;
    convert(acc, gyr, a, w);
    recent.push_back({t, norm3(w) * RAD2DEG, std::fabs(norm3(a) - c.g)});
    if (recent.size() > 256) recent.pop_front();
    if (collect_rest) rest_buf.emplace_back(a, w);
    const V3 a_raw = a;
    const bool had_a_prev = has_a_prev;
    const V3 a_last = a_prev;
    has_a_prev = true;
    a_prev = a_raw;
    if (!predict_enabled || !has_t_prev) {
        has_t_prev = true;
        t_prev = t;
        return std::nullopt;
    }
    const double dt = t - t_prev;
    t_prev = t;
    // ESKF15_ACC_LAG_S: Betaflight low-passes the accelerometer (acc_lpf_hz) more than the gyro, so its specific force
    // is older than the sample's time by acc_lag_s. A first-order lead takes that age out of what the predict
    // integrates once the drone flies (e.armed: from the liftoff). On the pad the specific force is the ground's
    // constant reaction: there is nothing to lead, and the one-sample lead only multiplies the armed pad's vibration
    // and the replies' stamp jitter (lag/dt up to 9x: 0.25 -> 1.1 m/s2 sd idle, 1.1 -> 7 in the ramp on Gollum's logs),
    // which the pad ZUPT turned into up to 1.9 deg of roll / pitch by the liftoff. So before the liftoff the predict,
    // the at-rest test and the rest updates all read the raw sample. Off (0) the predict's input is the sample itself.
    V3 a_pred = a_raw;
    if (c.acc_lag_s > 0.0 && e.armed && had_a_prev && dt > 0.0 && dt <= c.acc_lead_max_dt) {
        const double k = c.acc_lag_s / dt;
        a_pred = V3(a_raw(0) + k * (a_raw(0) - a_last(0)), a_raw(1) + k * (a_raw(1) - a_last(1)),
                    a_raw(2) + k * (a_raw(2) - a_last(2)));
    }
    // the at-rest test reads the raw sample (a_rest), as the rest updates below do
    e.predict(a_pred, w, dt, TUs::of_int(static_cast<int64_t>(t * 1e6)), &a_raw);    // int(t * 1e6)
    if (!e.armed && t - t_pad_update >= c.pad_update_min_dt) {
        t_pad_update = t;
        if (!e.update_at_rest(a, w, nullptr) && on_pad) {
            if (e.update_zupt(nullptr)) ++n_pad_zupt;
        }
    }
    predicted = true;
    ++n;
    if (n % 5 == 0) return record();
    return std::nullopt;
}

EstRecord EstimatorCore::record() const {
    EstRecord r;
    const V3 p = e.get3(e.p), v = e.get3(e.v), eu = quat_to_euler(e.getq());
    const auto P = e.Pm();
    const double sig = std::sqrt(pymax0(trace3(P, IP)));
    const double sig_v = std::sqrt(pymax0(trace3(P, IV)));
    const V3 ab = e.get3(e.ab), wb = e.get3(e.wb);
    int k = 0;
    for (int i = 0; i < 3; ++i) r.v[k++] = p(i);
    for (int i = 0; i < 3; ++i) r.v[k++] = v(i);
    for (int i = 0; i < 3; ++i) r.v[k++] = eu(i) * RAD2DEG;
    r.v[k++] = sig;
    r.v[k++] = e.at_rest ? 1.0 : 0.0;
    r.v[k++] = e.armed ? 1.0 : 0.0;
    r.v[k++] = sig_v;
    for (int i = 0; i < 3; ++i) r.v[k++] = ab(i);
    for (int i = 0; i < 3; ++i) r.v[k++] = wb(i) * RAD2DEG;
    return r;
}

void EstimatorCore::on_attitude(double t, double roll_deg, double pitch_deg) {
    if (!predict_enabled) return;
    Rec out;
    e.update_level_fc(roll_deg * DEG2RAD, -(pitch_deg * DEG2RAD), nullptr,
                      TUs::of_int(static_cast<int64_t>(t * 1e6)), out);
}

std::optional<std::pair<double, double>> EstimatorCore::motion(double now, double window_s) const {
    bool any = false;
    double wmax = 0, amax = 0;
    for (const auto& r : recent) {
        if (!(now - r[0] <= window_s)) continue;
        if (!any) {
            wmax = r[1];
            amax = r[2];
            any = true;
        } else {
            wmax = r[1] > wmax ? r[1] : wmax;             // Python max over a generator
            amax = r[2] > amax ? r[2] : amax;
        }
    }
    if (!any) return std::nullopt;
    return std::make_pair(wmax, amax);
}

std::tuple<V3, V3, V3, double> EstimatorCore::pose() const {
    const auto P = e.Pm();
    return {e.get3(e.p), e.get3(e.v), quat_to_euler(e.getq()), std::sqrt(pymax0(trace3(P, IP)))};
}

void EstimatorCore::rest_begin() {
    rest_buf.clear();
    collect_rest = true;
}

RestStats EstimatorCore::rest_end() {
    collect_rest = false;
    RestStats s;
    s.n = static_cast<long>(rest_buf.size());
    if (rest_buf.empty()) return s;
    std::vector<V3> A, W;
    for (const auto& aw : rest_buf) {
        A.push_back(aw.first);
        W.push_back(aw.second);
    }
    s.a_mean = col_mean(A);
    s.a_norm = norm3(s.a_mean);
    const V3 as = col_std(A);
    s.a_std = npmax3(as(0), as(1), as(2));
    s.w_mean = col_mean(W);
    const V3 ws = col_std(W);
    s.w_std = npmax3(ws(0), ws(1), ws(2));
    s.w_samples.resize(static_cast<Eigen::Index>(W.size()), 3);
    for (size_t i = 0; i < W.size(); ++i)
        for (int k = 0; k < 3; ++k) s.w_samples(static_cast<Eigen::Index>(i), k) = W[i](k);
    return s;
}

double EstimatorCore::seed(const V3& a_mean, const MatX* w_samples, double yaw_rad) {
    e.seed_from_rest(a_mean, w_samples, &yaw_rad);
    const double resid = e.at_rest_residual(a_mean);
    predict_enabled = true;
    has_t_prev = false;
    return resid;
}

void EstimatorCore::set_armed() {
    on_pad = false;
    e.set_armed(true);
}

}  // namespace est
}  // namespace eskf
