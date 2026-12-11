// control_core.cpp -- see control_core.hpp. Each function names the Python it ports and keeps
// its evaluation order: Python evaluates a * b * c as (a * b) * c, and so does every line here.
#include "control_core.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "pynum.hpp"

namespace ctl {

// ------------------------------------------------------ aigp.control.kernels --
std::pair<double, double> tilt_from_accel(double a_n, double a_e, double yaw, double tilt_max) {
    const double cy = pyn::cos(yaw), sy = pyn::sin(yaw);
    const double a_fwd = cy * a_n + sy * a_e;
    const double a_rgt = -sy * a_n + cy * a_e;
    const double roll_des = pyn::clamp(pyn::atan2(a_rgt, G), -tilt_max, tilt_max);
    const double pitch_des = pyn::clamp(-pyn::atan2(a_fwd, G), -tilt_max, tilt_max);
    return {roll_des, pitch_des};
}

std::pair<double, double> tilt_from_accel_vector(double a_n, double a_e, double a_d, double yaw, double tilt_max) {
    const double cy = pyn::cos(yaw), sy = pyn::sin(yaw);
    const double a_fwd = cy * a_n + sy * a_e;
    const double a_rgt = -sy * a_n + cy * a_e;
    const double up = pyn::max(G - a_d, 1e-6);
    const double roll_des = pyn::clamp(pyn::atan2(a_rgt, pyn::hypot(a_fwd, up)), -tilt_max, tilt_max);
    const double pitch_des = pyn::clamp(-pyn::atan2(a_fwd, up), -tilt_max, tilt_max);
    return {roll_des, pitch_des};
}

std::pair<V3, V3> rate_shape(const V3& w_cmd, const V3& w_raw_in, double dt, const V3& lim,
                             double ang_accel_max, double rate_tau) {
    V3 w_raw, out;
    const double lo = -ang_accel_max * dt, hi = ang_accel_max * dt;
    const double k = pyn::fdiv(dt, rate_tau + dt);      // two Python floats
    for (int i = 0; i < 3; ++i) {
        w_raw[i] = pyn::clip(w_raw_in[i], -lim[i], lim[i]);
        const double dw = pyn::clip_s(w_raw[i] - w_cmd[i], lo, hi);       // scalar bounds
        out[i] = w_cmd[i] + k * dw;
    }
    return {out, w_raw};
}

// ------------------------------------------------ hover_controller plant layer --
RateCurve::RateCurve(double rc_rate_, double srate_, double expo_, double rate_limit_)
    : rc_rate(rc_rate_), srate(srate_), expo(expo_), rate_limit(pyn::min(rate_limit_, SETPOINT_RATE_LIMIT)) {}

double RateCurve::rate_dps(double x) const {
    x = pyn::clamp(x, -1.0, 1.0);
    const double ax = std::fabs(x);
    const double ef = expo / 100.0;
    const double xf = x * pyn::pow(ax, 3.0) * ef + x * (1.0 - ef);
    double rc = rc_rate / 100.0;
    if (rc > 2.0) rc += RC_RATE_INCREMENTAL * (rc - 2.0);
    double r = 200.0 * rc * xf;
    if (srate != 0.0) r *= pyn::fdiv(1.0, pyn::max(0.01, pyn::min(1.0, 1.0 - ax * srate / 100.0)));
    return pyn::clamp(r, -rate_limit, rate_limit);
}

double RateCurve::stick_for_rate(double dps) const {
    const double want = std::fabs(dps);
    double x;
    if (want >= max_rate_dps()) {
        x = 1.0;
    } else if (expo == 0.0) {
        double rc = rc_rate / 100.0;
        if (rc > 2.0) rc += RC_RATE_INCREMENTAL * (rc - 2.0);
        x = pyn::fdiv(want, 200.0 * rc + want * srate / 100.0);
    } else {
        double lo = 0.0, hi = 1.0;
        for (int i = 0; i < 40; ++i) {
            const double mid = 0.5 * (lo + hi);
            if (rate_dps(mid) < want) lo = mid;
            else hi = mid;
            if (hi - lo < 1e-6) break;
        }
        x = 0.5 * (lo + hi);
    }
    return dps < 0 ? -x : x;
}

std::string decode_rc_tuning(const std::vector<uint8_t>& t, std::array<RateCurve, 3>& curves) {
    if (t.size() < 23) return "MSP_RC_TUNING: " + std::to_string(t.size()) + " bytes, want 23";
    if (t[22] != 0) return "rates_type " + std::to_string(t[22]) + " is not BETAFLIGHT (0)";
    if (t[0] == 0 || t[12] == 0 || t[11] == 0) return "an rc_rate of zero: a stick could not command any rate";
    const auto limit = [&](size_t i) { return static_cast<double>(t[i] | (t[i + 1] << 8)); };
    curves = {RateCurve(t[0], t[2], t[1], limit(16)), RateCurve(t[12], t[3], t[13], limit(18)), RateCurve(t[11], t[4], t[10], limit(20))};
    return "";
}

V3 RateSticks::sticks(const V3& w) const {
    const double wd0 = w[0] * pyn::RAD_TO_DEG, wd1 = w[1] * pyn::RAD_TO_DEG, wd2 = w[2] * pyn::RAD_TO_DEG;
    return {stick_signs[0] * curves[0].stick_for_rate(wd0),
            stick_signs[1] * curves[1].stick_for_rate(-wd1),      // stick forward = nose down = -q
            stick_signs[2] * curves[2].stick_for_rate(wd2)};
}

namespace {

// World-down unit vector expressed in body FRD: d_b = R_nb^T * [0, 0, 1]^T = row 2 of R_nb.
V3 down_body_from_quat(const std::array<double, 4>& q) {
    const double n = std::sqrt(q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]);
    if (n < 1e-12) return {0.0, 0.0, 1.0};
    const double w = q[0] / n, x = q[1] / n, y = q[2] / n, z = q[3] / n;
    return {2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)};
}

// Shortest-arc SO(3) body rates (rad/s, FRD) to align body +z with world-down d_b, with optional angular-rate damping.
// Globally singularity-free through +-90 deg pitch and 180 deg inverted flight (no Euler pitch sign flip).
V3 so3_upright_rates(const V3& d_b, double kp, double kd, const V3& w_body) {
    const double bz = pyn::clamp(d_b[2], -1.0, 1.0);
    const double tilt = std::acos(bz);
    const double n_xy = std::hypot(d_b[0], d_b[1]);
    // e3_b x d_b = (-d_b.y, +d_b.x, 0): positive roll (+d_b.y) commands negative wx (roll left),
    // positive nose-up pitch (-d_b.x) commands negative wy (pitch nose down). Exact 180 deg fallback rolls upright.
    const double ax = (n_xy > 1e-6) ? (-d_b[1] / n_xy) : -1.0;
    const double ay = (n_xy > 1e-6) ? (d_b[0] / n_xy) : 0.0;
    return {kp * tilt * ax - kd * w_body[0], kp * tilt * ay - kd * w_body[1], -kd * w_body[2]};
}

}  // namespace

double body_down_z_rp(double roll_deg, double pitch_deg) {
    const double r = roll_deg * pyn::DEG_TO_RAD;
    const double p = -pitch_deg * pyn::DEG_TO_RAD;      // Betaflight pitch nose-down + -> FRD nose-up +
    return std::cos(r) * std::cos(p);
}

double body_down_z_quat(const std::array<double, 4>& q) {
    return down_body_from_quat(q)[2];
}

V3 level_sticks_quat(const RateSticks& plant, double kp, double rate_max_dps, const std::array<double, 4>& q) {
    const V3 d_b = down_body_from_quat(q);
    const double wmax = rate_max_dps / pyn::RAD_TO_DEG;
    const V3 w = so3_upright_rates(d_b, kp, 0.0, {0.0, 0.0, 0.0});
    return plant.sticks({pyn::clamp(w[0], -wmax, wmax), pyn::clamp(w[1], -wmax, wmax), 0.0});
}

V3 level_sticks(const RateSticks& plant, double kp, double rate_max_dps, double roll_deg, double pitch_deg) {
    const double r = roll_deg * pyn::DEG_TO_RAD;
    const double p = -pitch_deg * pyn::DEG_TO_RAD;
    const double bz = std::cos(r) * std::cos(p);
    if (bz > 0.05) {
        // Upright (< ~87 deg tilt): exact legacy formula, bit-for-bit identical
        const auto rate = [&](double tilt_deg) { return pyn::clamp(-kp * tilt_deg, -rate_max_dps, rate_max_dps) / pyn::RAD_TO_DEG; };
        return plant.sticks({rate(roll_deg), rate(-pitch_deg), 0.0});
    }
    const V3 d_b{-std::sin(p), std::cos(p) * std::sin(r), bz};
    const double wmax = rate_max_dps / pyn::RAD_TO_DEG;
    const V3 w = so3_upright_rates(d_b, kp, 0.0, {0.0, 0.0, 0.0});
    return plant.sticks({pyn::clamp(w[0], -wmax, wmax), pyn::clamp(w[1], -wmax, wmax), 0.0});
}

double thrust_to_throttle(double thrust_mps2, double hover_throttle, double idle, double max_throttle, double exp) {
    // exp 1: the linear map, bit for bit as it always was; else thrust ~ throttle^exp, inverted
    if (exp == 1.0) return pyn::clamp(hover_throttle * thrust_mps2 / G, idle, max_throttle);
    return pyn::clamp(hover_throttle * pyn::pow(std::max(thrust_mps2, 0.0) / G, 1.0 / exp), idle, max_throttle);
}

namespace bf {
namespace {
double clampd(double x, double lo, double hi) { return std::min(std::max(x, lo), hi); }
}  // namespace

std::array<int, 12> throttle_lut(double thr_mid, double thr_expo) {
    std::array<int, 12> lut{};
    const int mid = static_cast<int>(std::lround(thr_mid)), expo = static_cast<int>(std::lround(thr_expo));
    for (int i = 0; i < 12; ++i) {
        const int tmp = 10 * i - mid;
        int y = 1;
        if (tmp > 0) y = 100 - mid;
        if (tmp < 0) y = mid;
        const int v = 10 * mid + tmp * (100 - expo + expo * (tmp * tmp) / (y * y)) / 10;
        lut[static_cast<size_t>(i)] = 1000 + 1000 * v / 1000;
    }
    return lut;
}

double stick_to_mixer(double throttle, double min_check, bool throttle_curve, const std::array<int, 12>& lut) {
    // the receiver's microseconds, Betaflight's throttle from min_check up
    const double us = 1000.0 + 1000.0 * throttle;
    if (!throttle_curve) return clampd((us - min_check) / (2000.0 - min_check), 0.0, 1.0);
    // rc.c updateRcCommands: rcData (integer us) from min_check to [0, 1000], then rcLookupThrottle's
    // interpolation in the table; mixer.c calculateThrottleAndCurrentMotorEndpoints: (rcCommand - 1000) / 1000
    const int mincheck = static_cast<int>(std::lround(min_check));
    const int rc = std::min(std::max(static_cast<int>(std::lround(us)), mincheck), 2000);
    const int tmp = (rc - mincheck) * 1000 / (2000 - mincheck);
    const int tmp2 = tmp / 100;
    const size_t j = static_cast<size_t>(tmp2);
    const int cmd = lut[j] + (tmp - tmp2 * 100) * (lut[j + 1] - lut[j]) / 100;
    return clampd((cmd - 1000) / 1000.0, 0.0, 1.0);
}

double tl_compensate(double throttle, double thrust_linear) {
    if (thrust_linear <= 0.0) return throttle;
    const double tl = thrust_linear / 100.0, c = tl - 0.5 * tl * tl;
    const double r = 1.0 - throttle;
    return throttle / (1.0 + c * r * r);
}

double tl_apply(double x, double thrust_linear) {
    if (thrust_linear <= 0.0 || x <= 0.0) return x;
    const double r = 1.0 - x;
    return x * (1.0 + r * r * (thrust_linear / 100.0));
}

double motor_output(double throttle, double min_check, double idle, bool throttle_curve, double thrust_linear,
                    double dyn_idle_min_rpm, const std::array<int, 12>& lut) {
    if (!throttle_curve && thrust_linear <= 0.0 && dyn_idle_min_rpm <= 0.0) {
        // the receiver's microseconds, Betaflight's throttle from min_check up, then the idle
        const double us = 1000.0 + 1000.0 * throttle;
        const double t = clampd((us - min_check) / (2000.0 - min_check), 0.0, 1.0);
        return idle + (1.0 - idle) * t;
    }
    // the mixer with nothing mixed in: the dynamic idle's 1 % floor, thrust_linear, the endpoints (with
    // dynamic idle the bottom is DSHOT_MIN_THROTTLE, mixer_init.c mixerInitProfile; its raise is 0 at a hover)
    double t = stick_to_mixer(throttle, min_check, throttle_curve, lut);
    if (dyn_idle_min_rpm > 0.0) t = std::max(t, 0.01);
    const double x = tl_apply(tl_compensate(t, thrust_linear), thrust_linear);
    const double low = dyn_idle_min_rpm > 0.0 ? 0.0 : idle;
    return clampd(low + (1.0 - low) * x, low, 1.0);
}
}  // namespace bf

FcThrottlePath::FcThrottlePath(double mc, double idle_, bool curve, double mid, double expo, double tl, double dyn,
                               double n, double u_hover_ref)
    : min_check(mc), idle(idle_), throttle_curve(curve), thr_mid(mid), thr_expo(expo), thrust_linear(tl),
      dyn_idle_min_rpm(dyn), motor_exp(n), u_ref(u_hover_ref), table(bf::throttle_lut(mid, expo)) {
    if (!(motor_exp > 0.0 && std::isfinite(motor_exp)))
        throw std::invalid_argument("FcThrottlePath: the motor's thrust exponent must be > 0");
    if (!(1000.0 <= min_check && min_check < 2000.0)) throw std::invalid_argument("FcThrottlePath: min_check outside 1000..2000");
    if (!(0.0 < u_ref && u_ref < 1.0)) throw std::invalid_argument("FcThrottlePath: the hover throttle must be in (0, 1)");
    f_ref = collective(u_ref);
}

double FcThrottlePath::collective(double u) const {
    return bf::motor_output(u, min_check, idle, throttle_curve, thrust_linear, dyn_idle_min_rpm, table);
}

double FcThrottlePath::thrust_ratio(double u, double u_hover) const {
    return pyn::pow(collective(u) / f_ref * (u_ref / u_hover), motor_exp);
}

double FcThrottlePath::throttle_for(double thrust_mps2, double u_hover, double lo, double hi) const {
    const double target = f_ref * pyn::pow(pyn::max(thrust_mps2, 0.0) / G, 1.0 / motor_exp) * (u_hover / u_ref);
    if (collective(lo) >= target) return lo;
    if (collective(hi) <= target) return hi;
    double a = lo, b = hi;
    for (int k = 0; k < 60; ++k) {
        const double m = 0.5 * (a + b);
        if (collective(m) < target) a = m;
        else b = m;
    }
    return b;
}

double hover_throttle_at(std::optional<double> v_bat, double u_ref, std::optional<double> v_ref,
                         double exp, double lo, double hi) {
    if (!v_ref || *v_ref <= 0.0 || !v_bat || !(*v_bat > 0.0)) return u_ref;
    return pyn::clamp(u_ref * pyn::pow(pyn::fdiv(*v_ref, *v_bat), exp), lo * u_ref, hi * u_ref);
}

std::array<double, 3> alt_gains_from(double omega, double zeta, double hover_throttle, double thrust_map_exp) {
    const double s = pyn::fdiv(hover_throttle, thrust_map_exp * G);
    return {pyn::pow(omega, 2.0) * s, 2.0 * zeta * omega * s, pyn::pow(omega, 3.0) / 8.0 * s};
}

// ------------------------------------------------------- aigp.traj.yaw ----------
double YawReference::yaw_ref() const { return pyn::wrap_pi(psi); }

std::pair<double, double> YawReference::step(std::optional<double> target, double rate_max, double dt, bool hold) {
    if (!target || hold) {
        d_yaw = 0.0;
        return {psi, 0.0};
    }
    const double st = rate_max * dt;
    const double d = pyn::clamp(pyn::wrap_pi(*target - psi), -st, st);
    psi += d;
    d_yaw = d;
    return {psi, d};
}

// ---------------------------------------------------- yaw_plan.Plan (runtime) ----
YawPlan::YawPlan(double s_race0_, double v_ref_mps_, double rate_dps_, std::string knots_,
                 const std::vector<double>& s_abs, const std::vector<double>& yaw_deg,
                 std::vector<std::optional<std::string>> primary_)
    : s_race0(s_race0_), v_ref_mps(v_ref_mps_), rate_dps(rate_dps_), knots(std::move(knots_)),
      primary(std::move(primary_)) {
    s.reserve(s_abs.size());
    for (double v : s_abs) s.push_back(v - s_race0);                 // np.array(...) - s_race0
    yaw.reserve(yaw_deg.size());
    for (double v : yaw_deg) yaw.push_back(v * (pyn::PI / 180.0));     // np.radians: npy_deg2rad
}

double YawPlan::operator()(double s_race) const { return pyn::interp(s_race, s, yaw); }

const std::optional<std::string>& YawPlan::primary_at(double s_race) const {
    const std::ptrdiff_t n = static_cast<std::ptrdiff_t>(s.size());
    std::ptrdiff_t i = pyn::searchsorted_left(s.data(), n, s_race);
    if (i > n - 1) i = n - 1;
    if (i < 0) i = 0;
    return primary[static_cast<size_t>(i)];
}

// ------------------------------------------------ start_sequence.FlightLaw ------
void FlightLaw::reset(std::optional<double> thr_now) {
    thr_prev = thr_now;
    alt_i = 0.0;
    lifted = false;
    i_active = false;
}

double FlightLaw::stick_for_rate(double rate_dps) const {
    const double R = a.rc_rate, s = a.srate;
    const double den = 200.0 * R + std::fabs(rate_dps) * s;
    const double f = den > 0 ? rate_dps / den : 0.0;
    return pyn::max(-1.0, pyn::min(1.0, f));
}

std::pair<double, double> FlightLaw::sticks_level(double roll_deg, double pitch_deg) const {
    if (a.angle) return {0.0, 0.0};
    double rr = -a.att_kp * roll_deg;
    double rp = -a.att_kp * pitch_deg;
    const double lim = a.max_rate_dps;
    rr = pyn::max(-lim, pyn::min(lim, rr));
    rp = pyn::max(-lim, pyn::min(lim, rp));
    const double sr = stick_for_rate(rr), sp = stick_for_rate(rp);
    return {sr * a.stick_signs[0], sp * a.stick_signs[1]};
}

std::pair<double, double> FlightLaw::limits() const {
    const double u_max = pyn::min(a.max_throttle, a.hover_throttle + a.thr_band);
    const double u_min = !lifted ? a.idle_throttle : pyn::max(a.idle_throttle, a.hover_throttle - a.thr_band);
    return {u_min, u_max};
}

double FlightLaw::throttle(double z_ref_up, double vz_ref_up, double z_up, double vz_up, double dt, bool integrate) {
    if (z_up > a.liftoff_m) lifted = true;
    const double e = z_ref_up - z_up;
    const auto [u_min, u_max] = limits();
    const double u_unsat = a.hover_throttle + a.alt_kp * e + a.alt_kd * (vz_ref_up - vz_up) + alt_i;
    const bool pushing_past = (u_unsat >= u_max && e > 0) || (u_unsat <= u_min && e < 0);
    i_active = integrate && lifted && std::fabs(e) < a.alt_i_band_m && !pushing_past && dt > 0;
    if (i_active) alt_i = pyn::max(-a.alt_i_max, pyn::min(a.alt_i_max, alt_i + a.alt_ki_level * e * dt));
    double u = pyn::max(u_min, pyn::min(u_max, a.hover_throttle + a.alt_kp * e + a.alt_kd * (vz_ref_up - vz_up) + alt_i));
    if (thr_prev && dt > 0) {
        const double st = a.thr_slew * dt;
        u = pyn::max(*thr_prev - st, pyn::min(*thr_prev + st, u));
    }
    thr_prev = u;
    return u;
}

FlightLawOut FlightLaw::step(double dt, double roll_deg, double pitch_deg, double z_ref_up, double vz_ref_up,
                             double z_up, double vz_up, bool integrate) {
    const auto [sr, sp] = sticks_level(roll_deg, pitch_deg);
    const double thr = throttle(z_ref_up, vz_ref_up, z_up, vz_up, dt, integrate);
    const auto [u_min, u_max] = limits();
    return {sr, sp, thr, u_min, u_max, alt_i, i_active, lifted};
}

// ============================================================== 3b: the course ==
namespace {

constexpr double BACK_M = 0.5;           // course_progress's constants
constexpr double FWD_MARGIN_M = 0.5;
constexpr double V_SLACK_MPS = 2.0;
constexpr double CROSS_MARGIN_M = 0.5;
constexpr double PLANE_MARGIN_M = 0.5;
constexpr double PASS_RANGE_M = 7.0;
constexpr double BLIND_S = 0.5;

double (*volatile p_hypot)(double, double) = &::hypot;   // np.hypot: libm's

V3 sub(const V3& a, const V3& b) { return {a[0] - b[0], a[1] - b[1], a[2] - b[2]}; }

// np.argmin of doubles (numpy 1.21 DOUBLE_argmin): the first minimum, or the first NaN
size_t argmin(const std::vector<double>& v) {
    double mp = v[0];
    size_t mi = 0;
    if (std::isnan(mp)) return 0;
    for (size_t i = 1; i < v.size(); ++i) {
        if (!(v[i] >= mp)) {
            mp = v[i];
            mi = i;
            if (std::isnan(mp)) break;
        }
    }
    return mi;
}

}  // namespace

// ------------------------------------------------------ course_path.CoursePath --
size_t CoursePath::index_at(double s_) const {
    // min(int(np.searchsorted(self.s, np.clip(s, 0.0, self.length))), len(self.s) - 1)
    const auto n_ = static_cast<std::ptrdiff_t>(n());
    const std::ptrdiff_t i = pyn::searchsorted_left(s.data(), n_, pyn::clip_s(s_, 0.0, length));
    return static_cast<size_t>(i < n_ - 1 ? i : n_ - 1);
}

double CoursePath::project(const V3& p, double hint, double back, double fwd) const {
    const auto n_ = static_cast<std::ptrdiff_t>(n());
    std::ptrdiff_t i0 = pyn::searchsorted_left(s.data(), n_, hint - back);
    if (i0 > n_ - 1) i0 = n_ - 1;
    std::ptrdiff_t i1 = pyn::searchsorted_left(s.data(), n_, hint + fwd);
    if (i1 < i0 + 1) i1 = i0 + 1;
    // np.sum((pts[i0:i1] - p) ** 2, axis=1): each row 0.0 + dx^2 + dy^2 + dz^2 in order
    std::vector<double> d2(static_cast<size_t>(i1 - i0));
    for (std::ptrdiff_t i = i0; i < i1; ++i) {
        const V3& q = pts[static_cast<size_t>(i)];
        const double dx = q[0] - p[0], dy = q[1] - p[1], dz = q[2] - p[2];
        double r = 0.0;
        r += dx * dx;
        r += dy * dy;
        r += dz * dz;
        d2[static_cast<size_t>(i - i0)] = r;
    }
    return s[static_cast<size_t>(i0) + argmin(d2)];
}

double CoursePath::kappa_max(double s0, double s1) const {
    const auto n_ = static_cast<std::ptrdiff_t>(n());
    const std::ptrdiff_t i0 = pyn::searchsorted_left(s.data(), n_, pyn::max(s0, 0.0));
    std::ptrdiff_t i1 = pyn::searchsorted_left(s.data(), n_, pyn::min(s1, length));
    if (i1 < i0 + 1) i1 = i0 + 1;
    if (i1 > n_) i1 = n_;
    if (i0 >= i1) throw std::domain_error("zero-size array to reduction operation maximum which has no identity");
    double m = kappa[static_cast<size_t>(i0)];
    for (std::ptrdiff_t i = i0 + 1; i < i1; ++i) {
        const double x = kappa[static_cast<size_t>(i)];
        m = (m >= x || std::isnan(m)) ? m : x;                  // DOUBLE_maximum: NaN sticks
    }
    return m;
}

// ------------------------------------------- course_progress.CourseProgress -----
void CourseProgress::init() {
    n_cross = static_cast<long>(s_cross.size());
    n_open = static_cast<long>(pos_of_open.size());
    s = 0.0;
    k = 0;
    t_sight.assign(static_cast<size_t>(n_open), std::nullopt);
    r_sight.assign(static_cast<size_t>(n_open), std::nullopt);
    t_cross.reset();
    t_finish.reset();
    n_missed = 0;
}

void CourseProgress::note_sighting(long o, double range_m, double t) {
    auto& r = r_sight.at(static_cast<size_t>(o));
    t_sight.at(static_cast<size_t>(o)) = t;
    r = r ? pyn::min(*r, range_m) : range_m;
}

void CourseProgress::advance(const CoursePath& path, const V3& p_est, const V3& v_est, double dt, double t) {
    const V3 tangent = path.T[path.index_at(s)];
    const double v_along = pyn::max(0.0, pyn::dot3(v_est.data(), tangent.data()));
    const double fwd = (v_along + V_SLACK_MPS) * dt + FWD_MARGIN_M;
    const double w = pyn::max(BACK_M, fwd);
    const double s_proj = path.project(p_est, s, w, w);
    s = pyn::min(pyn::max(s_proj, s - BACK_M), s + fwd);
    if (resync)
        try_cross_resync(p_est, t, v_along);
    else
        try_cross(p_est, t);
}

// course_progress.Resync: the first corroborated crossing whose station is passed; those before it missed
void CourseProgress::try_cross_resync(const V3& p_est, double t, double v_along) {
    if (k >= n_cross) return;
    const double r_pass = pyn::max(PASS_RANGE_M, v_along * pass_time_s);
    for (long j = k; j < n_cross && s >= s_cross[static_cast<size_t>(j)] + CROSS_MARGIN_M; ++j) {
        const auto o = static_cast<size_t>(opening_of[static_cast<size_t>(j)]);
        if (!r_sight[o] || *r_sight[o] > r_pass) continue;
        const V3 d = sub(p_est, pos_of_open[o]);
        if (!(pyn::dot3(d.data(), axis_of_open[o].data()) >= PLANE_MARGIN_M)) continue;
        n_missed += j - k;
        for (long i = k; i <= j; ++i) r_sight[static_cast<size_t>(opening_of[static_cast<size_t>(i)])].reset();
        k = j + 1;
        t_cross = t;
        if (k >= n_cross) t_finish = t;
        return;
    }
}

void CourseProgress::try_cross(const V3& p_est, double t) {
    if (k >= n_cross) return;
    const auto o = static_cast<size_t>(opening_of[static_cast<size_t>(k)]);
    if (!r_sight[o] || *r_sight[o] > PASS_RANGE_M) return;
    const V3 d = sub(p_est, pos_of_open[o]);
    const bool past_plane = pyn::dot3(d.data(), axis_of_open[o].data()) >= PLANE_MARGIN_M;
    const bool past_station = s >= s_cross[static_cast<size_t>(k)] + CROSS_MARGIN_M;
    if (!(past_plane && past_station)) return;
    s = pyn::max(s, s_cross[static_cast<size_t>(k)] + CROSS_MARGIN_M);
    ++k;
    t_cross = t;
    r_sight.assign(static_cast<size_t>(n_open), std::nullopt);
    if (k >= n_cross) t_finish = t;
}

ProgressRecord CourseProgress::record(double t, bool flying) const {
    ProgressRecord r;
    bool any = false;
    double blind = -1.0;
    for (const auto& ts : t_sight) {                          // min(generator, default=-1.0)
        if (!ts) continue;
        const double v = t - *ts;
        if (!any) {
            blind = v;
            any = true;
        } else if (v < blind) {
            blind = v;
        }
    }
    const bool done = k >= n_cross;
    const long kk = k < n_cross - 1 ? k : n_cross - 1;
    const double s_next = s_cross[static_cast<size_t>(kk)];
    r.s_m = s;
    r.crossing = k;
    r.kk = kk;
    r.opening = opening_of[static_cast<size_t>(kk)];
    r.lap = lap_of[static_cast<size_t>(kk)];
    r.s_next_gate_m = s_next;
    r.d_next_gate_m = s_next - s;
    r.overshoot_m = pyn::max(0.0, s - s_next);
    r.finished = done;
    r.crossed_t = t_cross;
    r.finish_t = t_finish;
    r.blind_s = blind;
    r.confidence = !flying ? "preflight" : (0.0 <= blind && blind <= BLIND_S) ? "sighted" : "dead_reckoned";
    return r;
}

std::optional<long> CourseProgress::opening_of_label(const std::string& label) const {
    // {str(lg): opening_of[k] for k, lg in enumerate(lap_gate_of)}: a later k wins a repeated label
    std::optional<long> o;
    for (size_t i = 0; i < label_of.size(); ++i)
        if (label_of[i] == label) o = opening_of[i];
    return o;
}

// --------------------------------------------------------- aigp.traj.yaw sources --
std::optional<double> tangent_target(const CoursePath& path, double s, double horizon_m) {
    const V3& T = path.T[path.index_at(pyn::min(s + horizon_m, path.s_end))];
    if (pyn::hypot(T[0], T[1]) <= 0.01) return std::nullopt;
    return pyn::atan2(T[1], T[0]);
}

void YawSource::reset() {
    yaw_target.reset();
    yaw_gate.reset();
    handed_at.clear();
}

std::optional<double> YawSource::target(const YawCtx& ctx) {
    switch (mode) {
    case YawMode::TANGENT:
        return tangent_target(*ctx.path, ctx.s, horizon_m);
    case YawMode::NEXT_GATE: {
        const ProgressRecord* rec = ctx.rec;
        const CourseProgress* pr = ctx.progress;
        if (rec && pr && !rec->finished) {
            const V3& q = pr->pos_of_open[static_cast<size_t>(rec->opening)];
            const double d0 = q[0] - ctx.p[0], d1 = q[1] - ctx.p[1];
            if (p_hypot(d0, d1) > release_m) return pyn::atan2(d1, d0);
        }
        return tangent_target(*ctx.path, ctx.s, horizon_m);
    }
    case YawMode::HANDOFF: {
        const CourseProgress* pr = ctx.progress;
        if (!pr) return tangent_target(*ctx.path, ctx.s, horizon_m);
        long k = -1;
        for (size_t i = 0; i < pr->s_cross.size(); ++i)
            if (pr->s_cross[i] > ctx.closest) {
                k = static_cast<long>(i);
                break;
            }
        if (k < 0) return tangent_target(*ctx.path, ctx.s, horizon_m);
        const auto o = static_cast<size_t>(pr->opening_of[static_cast<size_t>(k)]);
        const V3& q = pr->pos_of_open[o];
        const V3& ax = pr->axis_of_open[o];
        const double dq[2] = {q[0] - ctx.p[0], q[1] - ctx.p[1]};
        const double to_plane = std::fabs(pyn::dot2(dq, ax.data()));
        std::optional<double> seen;
        for (const auto& f : *ctx.fix_t)
            if (f.first == pr->label_of[static_cast<size_t>(k)]) seen = f.second;
        auto it = handed_at.begin();
        for (; it != handed_at.end(); ++it)
            if (it->first == k) break;
        if (it != handed_at.end()) {
            if (seen && *seen > it->second) handed_at.erase(it);
        } else if (seen && ctx.t - *seen >= handoff_s && to_plane <= within_m) {
            handed_at.emplace_back(k, ctx.t);
        }
        bool handed = false;
        for (const auto& h : handed_at)
            if (h.first == k) handed = true;
        if (handed && k + 1 < pr->n_cross) ++k;
        yaw_gate = k;
        const V3& gp = pr->pos_of_open[static_cast<size_t>(pr->opening_of[static_cast<size_t>(k)])];
        const double d0 = gp[0] - ctx.p[0], d1 = gp[1] - ctx.p[1];
        return pyn::atan2(d1, d0);
    }
    case YawMode::PLAN:
    case YawMode::PLAN_OCCL:
    case YawMode::PLAN_LOCALIZE:
    case YawMode::PLAN_STACK:
    case YawMode::PLAN_STACK_BACK9T:
    case YawMode::PLAN_STACK_BACK_ALL: {
        if (!plan)
            throw std::runtime_error("yaw_mode 'plan' has no yaw plan: call set_yaw_plan(yaw_plan.load()) "
                                     "before stepping (start_sequence does this at PREFLIGHT)");
        const double s_race = ctx.s - ctx.path->s_race0;
        yaw_target = plan->primary_at(s_race);
        return (*plan)(s_race);
    }
    }
    return std::nullopt;
}

// ----------------------------------------------- geo_tracker.GeometricTracker --
void GeometricTracker::make_yaw_source() {
    YawSource y;
    y.mode = g.yaw_mode;
    y.horizon_m = g.yaw_horizon_m;
    if (g.yaw_mode == YawMode::NEXT_GATE) y.release_m = g.yaw_gate_release_m;
    if (g.yaw_mode == YawMode::HANDOFF) {
        y.handoff_s = g.yaw_handoff_s;
        y.within_m = g.yaw_handoff_within_m;
        // HandoffYaw(rate_dps=math.degrees(g.yaw_handoff_rate)): math.radians(float(rate_dps))
        y.rate_max = (g.yaw_handoff_rate * pyn::RAD_TO_DEG) * pyn::DEG_TO_RAD;
    }
    if (is_plan(g.yaw_mode)) y.plan = has_plan ? &plan : nullptr;
    yaw_source = y;
}

void GeometricTracker::set_plan(const YawPlan& p) {
    plan = p;
    has_plan = true;
    if (is_plan(g.yaw_mode)) make_yaw_source();
}

void GeometricTracker::set_speed_table(const std::vector<double>& s_race, const std::vector<double>& v) {
    if (s_race.size() != v.size() || s_race.size() < 2)
        throw std::invalid_argument("speed table: stations and speeds must pair, two or more");
    for (size_t i = 0; i < v.size(); ++i) {
        if (!std::isfinite(s_race[i]) || !std::isfinite(v[i]) || !(v[i] > 0.0) || (i > 0 && !(s_race[i] > s_race[i - 1])))
            throw std::invalid_argument("speed table: stations must increase and speeds be finite and positive");
    }
    speed_s.resize(s_race.size());
    for (size_t i = 0; i < s_race.size(); ++i) speed_s[i] = s_race[i] + path.s_race0;
    speed_v = v;
}

void GeometricTracker::reset(const V3& p, double yaw, double s0) {
    s = s0;
    s_prev = s;
    v_cmd = 0.0;
    t = 0.0;
    yaw_ref.reset(yaw);
    yaw_source.reset();
    yaw_hold = yaw_ref.psi;
    att_ref_prev.reset();
    att_des = {0.0, 0.0};
    ff = {0.0, 0.0};
    w_cmd = {0.0, 0.0, 0.0};
    done = false;
    a_int = {0.0, 0.0, 0.0};
    sat = {false, false, false};
    p_engage = p;
    lead_scale = 0.0;
    fix_t.clear();
}

void GeometricTracker::seed_integral(const std::optional<V2>& a_ne, std::optional<double> a_z) {
    V3 a{0.0, 0.0, 0.0};
    if (a_ne) {
        a[0] = (*a_ne)[0];
        a[1] = (*a_ne)[1];
    }
    if (a_z) a[2] = *a_z;
    for (int i = 0; i < 3; ++i) a_int[i] = pyn::clip(a[i], -g.a_int_max[i], g.a_int_max[i]);
    yaw_gate.reset();
    yaw_target.reset();
}

void GeometricTracker::note_fix(const std::string& label) {
    for (auto& f : fix_t)
        if (f.first == label) {
            f.second = t;
            return;
        }
    fix_t.emplace_back(label, t);
}

void GeometricTracker::note_sighting(const std::string& label, std::optional<double> range_m) {
    if (!has_progress || !range_m) return;
    const double r = *range_m;
    if (!std::isfinite(r)) return;
    const auto o = progress.opening_of_label(label);
    if (o) progress.note_sighting(*o, r, t);
}

// Steps 1 and 2 (geo_tracker._govern): the commanded speed and the reference station; the progress
// record into out
GeometricTracker::Governed GeometricTracker::govern(double dt, const V3& p, const V3& v, bool advance_progress,
                                                    TrackerOut& out) {
    // 1. governor
    double closest;
    out.has_rec = false;
    if (has_progress) {
        if (advance_progress) progress.advance(path, p, v, dt, t);
        closest = progress.s;
        out.rec = progress.record(t, true);
        out.has_rec = true;
    } else {
        closest = path.project(p, s, 1.0, 2.0);
    }
    const double kappa = pyn::max(path.kappa_max(s, s + g.curv_preview_m), 1e-4);
    const double v_curv = pyn::sqrt(pyn::fdiv(g.a_lat_max, kappa));
    const double remaining = pyn::max(path.s_end - s, 0.0);
    const double v_stop = pyn::sqrt(2.0 * g.a_stop * remaining);
    const double target = speed_s.empty() ? pyn::min3(g.cruise, pyn::max(v_curv, g.v_min), v_stop)
                                          : pyn::min(pyn::interp(s, speed_s, speed_v), v_stop);
    const double v_new = pyn::clamp(target, v_cmd - g.speed_rate * dt, v_cmd + g.speed_rate * dt);
    const double v_dot = pyn::fdiv(v_new - v_cmd, dt);
    v_cmd = v_new;

    // 2. march
    lead_scale = pyn::min(1.0, pyn::fdiv(t, g.lead_ramp_s));
    double s_ = s + v_cmd * dt;
    s_ = pyn::min(s_, closest + g.max_lead * lead_scale);
    s_ = pyn::max(s_, s_prev);
    s_ = pyn::clamp(s_, 0.0, path.length);
    s_prev = s;
    s = s_;
    return {closest, remaining, v_dot};
}

// The integral's growth (geo_tracker._integrate)
void GeometricTracker::integrate(const V3& e_x, double e_n, const V3& T_c, double dt) {
    const bool any_ki = g.ki[0] > 0 || g.ki[1] > 0 || g.ki[2] > 0;
    if (any_ki && e_n <= g.e_x_max && !done) {
        const double nt = pyn::max(pyn::norm2(T_c.data()), 1e-9);
        const double t_h[2] = {T_c[0] / nt, T_c[1] / nt};
        const double ep = pyn::dot2(e_x.data(), t_h);
        const double e_perp[2] = {e_x[0] - ep * t_h[0], e_x[1] - ep * t_h[1]};
        const double src[3] = {e_perp[0], e_perp[1], e_x[2]};
        for (int i = 0; i < 3; ++i) {
            double grow = g.ki[i] * src[i] * dt;
            if (sat[i]) grow = 0.0;
            a_int[i] = pyn::clip(a_int[i] + grow, -g.a_int_max[i], g.a_int_max[i]);
        }
    }
}

// Step 6 (geo_tracker._yaw_step): the source's target, the reference's slew; returns its step
double GeometricTracker::yaw_step(double closest, const V3& p, const TrackerOut& out, double dt) {
    const YawCtx ctx{&path, s, closest, p, has_progress ? &progress : nullptr, out.has_rec ? &out.rec : nullptr,
                     t, &fix_t};
    const std::optional<double> yaw_tgt = yaw_source.target(ctx);
    const double yaw_rate = yaw_source.rate_max ? pyn::min(g.yaw_rate_max, *yaw_source.rate_max) : g.yaw_rate_max;
    const double d_yaw = yaw_ref.step(yaw_tgt, yaw_rate, dt, done).second;
    yaw_hold = yaw_ref.psi;
    yaw_gate = yaw_source.yaw_gate;
    yaw_target = yaw_source.yaw_target;
    return d_yaw;
}

// Step 7 (geo_tracker._rates; `body_yaw`: OhioTracker._rates_body_yaw, the term body_yaw_rate): the rate
// demand, shaped into w_cmd; returns (w_cmd, w_raw clipped)
std::pair<V3, V3> GeometricTracker::rates(double dt, const V3& a_d, double roll, double pitch, double yaw, const V3& w,
                                          double roll_des, double pitch_des, double d_yaw, bool body_yaw,
                                          bool yaw_damp) {
    const double cyh = pyn::cos(yaw_hold), syh = pyn::sin(yaw_hold);
    const V2 ref{pyn::atan2(-syh * a_d[0] + cyh * a_d[1], G), -pyn::atan2(cyh * a_d[0] + syh * a_d[1], G)};
    if (att_ref_prev) {
        const double kf = pyn::fdiv(dt, g.ff_tau + dt);
        for (int i = 0; i < 2; ++i) {
            const double raw = (ref[i] - (*att_ref_prev)[i]) / dt;
            ff[i] += kf * (raw - ff[i]);
        }
    }
    att_ref_prev = ref;
    if (!body_yaw) {
        const V3 w_raw{g.k_att * (roll_des - roll) + g.k_ff * ff[0] - g.k_damp * w[0],
                       g.k_att * (pitch_des - pitch) + g.k_ff * ff[1] - g.k_damp * w[1],
                       g.kyaw * pyn::wrap_pi(yaw_hold - yaw) + pyn::fdiv(g.k_yaw_ff * d_yaw, dt) - g.k_damp * w[2]};
        const V3 lim{g.rate_max, g.rate_max, g.yaw_rate_max};
        return rate_shape(w_cmd, w_raw, dt, lim, g.ang_accel_max, g.rate_tau);
    }
    // the heading's demand made the body-z rate through the attitude: psi_dot = (q sin roll + r cos roll) / cos pitch
    const double psi_dot = g.kyaw * pyn::wrap_pi(yaw_hold - yaw) + pyn::fdiv(g.k_yaw_ff * d_yaw, dt);
    const double r = (psi_dot * pyn::cos(pitch) - w[1] * pyn::sin(roll)) / pyn::max(pyn::cos(roll), YAW_COS_ROLL_FLOOR);
    const V3 w_raw_in{g.k_att * (roll_des - roll) + g.k_ff * ff[0] - g.k_damp * w[0],
                      g.k_att * (pitch_des - pitch) + g.k_ff * ff[1] - g.k_damp * w[1],
                      yaw_damp ? r - g.k_damp * w[2] : r};
    const double az = std::isfinite(g.yaw_accel_max) ? g.yaw_accel_max : g.ang_accel_max;
    const V3 lim{g.rate_max, g.rate_max, g.yaw_rate_max};
    const V3 amax{g.ang_accel_max, g.ang_accel_max, az};
    // rate_shape with per-axis angular-acceleration bounds (np.clip with array bounds)
    V3 w_raw, o;
    const double k = pyn::fdiv(dt, g.rate_tau + dt);
    for (int i = 0; i < 3; ++i) {
        w_raw[i] = pyn::clip(w_raw_in[i], -lim[i], lim[i]);
        const double dw = pyn::clip(w_raw[i] - w_cmd[i], -amax[i] * dt, amax[i] * dt);
        o[i] = w_cmd[i] + k * dw;
    }
    return {o, w_raw};
}

TrackerOut GeometricTracker::step(double dt, const V3& p, const V3& v, double roll, double pitch, double yaw,
                                  const V3& w, bool advance_progress) {
    if (g.law == CourseLaw::OHIO) return step_ohio(dt, p, v, roll, pitch, yaw, w, advance_progress);
    if (g.law == CourseLaw::TIMED_LINE) return step_timed(dt, p, v, roll, pitch, yaw, w, advance_progress);
    TrackerOut out{};
    dt = pyn::clamp(dt, 1e-3, 0.05);
    t += dt;
    if (g.state_predict_s > 0.0) {
        roll += w[0] * g.state_predict_s;
        pitch += w[1] * g.state_predict_s;
        yaw += w[2] * g.state_predict_s;
    }

    // 1. governor, 2. march
    const Governed gv = govern(dt, p, v, advance_progress, out);
    const double closest = gv.closest, remaining = gv.remaining, v_dot = gv.v_dot;
    const double s_ = s;

    // 3. reference
    const size_t is = path.index_at(s_), ic = path.index_at(closest);
    const V3& x_s = path.pts[is];
    const V3& T_s = path.T[is];
    const V3& dT_s = path.dT[is];
    const V3& x_c = path.pts[ic];
    const V3& T_c = path.T[ic];
    const V3 dxs = sub(x_s, x_c);
    const double along = pyn::dot3(dxs.data(), T_c.data());
    V3 x_d, v_d, a_d;
    const double v2 = pyn::pow(v_cmd, 2.0);                    // self.v_cmd ** 2, a Python float
    for (int i = 0; i < 3; ++i) {
        x_d[i] = x_c[i] + T_c[i] * along;
        v_d[i] = T_c[i] * v_cmd;
        a_d[i] = pyn::clip_s(v2 * dT_s[i] + v_dot * T_s[i], -g.ff_acc_max, g.ff_acc_max);
    }
    if (remaining <= 0.05 && v_cmd < 0.05) done = true;
    if (done) {
        x_d = path.at_p(path.s_end);
        v_d = {0.0, 0.0, 0.0};
        a_d = {0.0, 0.0, 0.0};
    }

    // 4. outer loop, world NED
    const V3 e_x = sub(x_d, p);
    V3 e_v = sub(v_d, v);
    const double ev_n = pyn::norm3(e_v.data());
    if (ev_n > g.e_v_max) {
        const double k = pyn::fdiv(g.e_v_max, ev_n);
        for (int i = 0; i < 3; ++i) e_v[i] = e_v[i] * k;
    }
    const double e_n = pyn::norm3(e_x.data());
    integrate(e_x, e_n, T_c, dt);
    const double m = pyn::min(1.0, pyn::fdiv(g.e_x_max, pyn::max(e_n, 1e-9)));
    V3 a_cmd;
    for (int i = 0; i < 3; ++i) {
        double p_term = g.kx[i] * e_x[i] * m;
        if (g.catchup_v > 0.0) p_term = pyn::clamp(p_term, -g.kv[i] * g.catchup_v, g.kv[i] * g.catchup_v);
        a_cmd[i] = p_term + g.kv[i] * e_v[i] + a_d[i] + a_int[i];
    }
    const double a_h = pyn::norm2(a_cmd.data());
    const double a_z_lo = pyn::max(g.a_z_min, -g.a_z_lim), a_z_hi = pyn::min(g.a_z_max, g.a_z_lim);
    if (g.tilt_vector != 0.0) {
        // the vertical first, then what the tilt limit leaves of the horizontal at that thrust
        const bool sat_z = !(a_z_lo < a_cmd[2] && a_cmd[2] < a_z_hi);
        a_cmd[2] = pyn::clamp(a_cmd[2], a_z_lo, a_z_hi);
        const double a_h_max = pyn::max(G - a_cmd[2], 0.0) * pyn::tan(g.tilt_max);
        if (a_h > a_h_max) {
            const double k = pyn::fdiv(a_h_max, a_h);
            a_cmd[0] = a_cmd[0] * k;
            a_cmd[1] = a_cmd[1] * k;
        }
        sat = {a_h > a_h_max, a_h > a_h_max, sat_z};
    } else {
        const double a_h_max = G * pyn::tan(g.tilt_max);
        if (a_h > a_h_max) {
            const double k = pyn::fdiv(a_h_max, a_h);
            a_cmd[0] = a_cmd[0] * k;
            a_cmd[1] = a_cmd[1] * k;
        }
        sat = {a_h > a_h_max, a_h > a_h_max, !(a_z_lo < a_cmd[2] && a_cmd[2] < a_z_hi)};
        a_cmd[2] = pyn::clamp(a_cmd[2], a_z_lo, a_z_hi);
    }

    // 5. tilt decompose in the current yaw frame
    const auto rp = g.tilt_vector != 0.0 ? tilt_from_accel_vector(a_cmd[0], a_cmd[1], a_cmd[2], yaw, g.tilt_max)
                                         : tilt_from_accel(a_cmd[0], a_cmd[1], yaw, g.tilt_max);
    const double st = g.att_slew * dt;
    att_des[0] = att_des[0] + pyn::clip_s(rp.first - att_des[0], -st, st);
    att_des[1] = att_des[1] + pyn::clip_s(rp.second - att_des[1], -st, st);
    const double roll_des = att_des[0], pitch_des = att_des[1];

    // 6. yaw, 7. attitude -> body-rate demand
    const double d_yaw = yaw_step(closest, p, out, dt);
    const auto shaped = rates(dt, a_d, roll, pitch, yaw, w, roll_des, pitch_des, d_yaw, false, true);
    w_cmd = shaped.first;

    // 8. collective thrust per unit mass, tilt-compensated
    const double cos_tilt = pyn::max(pyn::cos(roll) * pyn::cos(pitch), g.cos_tilt_floor);
    const double up = G - a_cmd[2];              // numpy's: max() keeps it unless 0.0 is past it
    const double lift = (0.0 > up) ? pyn::fdiv(0.0, cos_tilt) : up / cos_tilt;
    const double thrust = pyn::clamp(lift, g.thrust_min, g.thrust_max);

    out.rates = w_cmd;
    out.rates_raw = shaped.second;
    out.thrust = thrust;
    out.x_d = x_d;
    out.v_d = v_d;
    out.a_d = a_d;
    out.ref_yaw = yaw_ref.yaw_ref();
    out.ref_yaw_rate = dt > 0 ? pyn::fdiv(d_yaw, dt) : 0.0;
    out.s = s;
    out.closest = closest;
    out.v_cmd = v_cmd;
    out.a_cmd = a_cmd;
    out.a_int = a_int;
    out.att_des = {roll_des, pitch_des};
    out.yaw_ref = yaw_ref.yaw_ref();
    out.e_x = e_x;
    out.cross_track = pyn::norm3(sub(p, x_c).data());
    out.done = done;
    out.remaining = remaining;
    out.yaw_gate = yaw_gate;
    out.yaw_target = yaw_target;
    return out;
}

// ------------------------------------------------- TIMED_LINE: geo_tracker.TimedLineTracker ----
// (64dec08's code: tab, ff_at, drag, thrust_vector, step_timed; ohio calls the first four)
double GeometricTracker::tab(double x) const {
    return pyn::min(pyn::interp(x, speed_s, speed_v), pyn::sqrt(2.0 * g.a_stop * pyn::max(path.s_end - x, 0.0)));
}

std::pair<V3, V3> GeometricTracker::ff_at(double s0, double v_dot, double lead) const {
    const double s_l = lead > 0.0 ? pyn::min(s0 + v_cmd * lead, path.length) : s0;
    double v_l = v_cmd, vd_l = v_dot;
    if (!speed_s.empty() && lead > 0.0) {
        const double h = 0.25;
        v_l = pyn::clamp(tab(s_l), v_cmd - g.speed_rate * lead, v_cmd + g.speed_rate * lead);
        vd_l = pyn::clamp((pyn::pow(tab(s_l + h), 2.0) - pyn::pow(tab(pyn::max(s_l - h, 0.0)), 2.0)) / (4.0 * h),
                          -g.speed_rate, g.speed_rate);
    }
    const size_t i = path.index_at(s_l);
    const V3& T = path.T[i];
    const V3& dT = path.dT[i];
    const double v2 = pyn::pow(v_l, 2.0);
    V3 a, vv;
    for (int k = 0; k < 3; ++k) {
        a[k] = pyn::clamp(v2 * dT[k] + vd_l * T[k], -g.ff_acc_max, g.ff_acc_max);
        vv[k] = T[k] * v_l;
    }
    return {a, vv};
}

V3 GeometricTracker::drag(const V3& v, const V3& f, double yaw) const {
    const auto rp = tilt_from_accel_vector(f[0], f[1], G + f[2], yaw, PI_2);
    const double cr = pyn::cos(rp.first), sr = pyn::sin(rp.first), cp = pyn::cos(rp.second), sp = pyn::sin(rp.second);
    const double cy = pyn::cos(yaw), sy = pyn::sin(yaw);
    const double R[3][3] = {{cp * cy, sr * sp * cy - cr * sy, cr * sp * cy + sr * sy},
                            {cp * sy, sr * sp * sy + cr * cy, cr * sp * sy - sr * cy},
                            {-sp, sr * cp, cr * cp}};
    double vb[3];
    for (int j = 0; j < 3; ++j) vb[j] = R[0][j] * v[0] + R[1][j] * v[1] + R[2][j] * v[2];
    const double sh = pyn::hypot(vb[0], vb[1]);
    const double db[3] = {-g.drag_kq * sh * vb[0], -g.drag_kq * sh * vb[1], -g.drag_dz * vb[2]};
    V3 out;
    for (int i = 0; i < 3; ++i) out[i] = R[i][0] * db[0] + R[i][1] * db[1] + R[i][2] * db[2];
    return out;
}

V3 GeometricTracker::thrust_vector(const V3& a, const V3& v, double yaw) const {
    V3 f{a[0], a[1], a[2] - G};
    if (g.drag_kq > 0.0 || g.drag_dz > 0.0) {
        V3 dr{0.0, 0.0, 0.0};
        for (int k = 0; k < 2; ++k) dr = drag(v, {f[0] - dr[0], f[1] - dr[1], f[2] - dr[2]}, yaw);
        f = {f[0] - dr[0], f[1] - dr[1], f[2] - dr[2]};
    }
    return f;
}

TrackerOut GeometricTracker::step_timed(double dt, const V3& p, const V3& v, double roll, double pitch, double yaw,
                                        const V3& w, bool advance_progress) {
    TrackerOut out{};
    dt = pyn::clamp(dt, 1e-3, 0.05);
    t += dt;
    if (g.state_predict_s > 0.0) {
        roll += w[0] * g.state_predict_s;
        pitch += w[1] * g.state_predict_s;
        yaw += w[2] * g.state_predict_s;
    }
    const Governed gv = govern(dt, p, v, advance_progress, out);
    const double closest = gv.closest, remaining = gv.remaining, v_dot = gv.v_dot;
    const double s0 = s;
    // 6 first: the heading reference's rate is part of the attitude's lead
    const double d_yaw = yaw_step(closest, p, out, dt);
    const double psi_dot = d_yaw / dt;

    // 3. the reference: the station's for the feedback, the line ahead for the feed-forward
    const size_t is = path.index_at(s0), ic = path.index_at(closest);
    const V3& x_s = path.pts[is];
    const V3& T_s = path.T[is];
    const V3& dT_s = path.dT[is];
    const V3& x_c = path.pts[ic];
    const V3& T_c = path.T[ic];
    const V3 dxs = sub(x_s, x_c);
    const double along = pyn::dot3(dxs.data(), T_c.data());
    V3 x_d, v_d, a_d;
    const double v2 = pyn::pow(v_cmd, 2.0);
    for (int i = 0; i < 3; ++i) {
        x_d[i] = x_c[i] + T_c[i] * along;
        v_d[i] = T_c[i] * v_cmd;
        a_d[i] = pyn::clip_s(v2 * dT_s[i] + v_dot * T_s[i], -g.ff_acc_max, g.ff_acc_max);
    }
    auto [a_h, v_ff] = ff_at(s0, v_dot, g.ff_lead_s);
    const V3 a_v = ff_at(s0, v_dot, g.ff_lead_thr_s).first;
    V3 a_ff{a_h[0], a_h[1], a_v[2]};
    if (remaining <= 0.05 && v_cmd < 0.05) done = true;
    if (done) {
        x_d = path.at_p(path.s_end);
        v_d = {0.0, 0.0, 0.0};
        a_d = {0.0, 0.0, 0.0};
        a_ff = {0.0, 0.0, 0.0};
        v_ff = {0.0, 0.0, 0.0};
    }

    // 4. the outer loop, as flown, on the feed-forward ahead
    const V3 e_x = sub(x_d, p);
    V3 e_v = sub(v_d, v);
    const double ev_n = pyn::norm3(e_v.data());
    if (ev_n > g.e_v_max) {
        const double k = pyn::fdiv(g.e_v_max, ev_n);
        for (int i = 0; i < 3; ++i) e_v[i] = e_v[i] * k;
    }
    const double e_n = pyn::norm3(e_x.data());
    integrate(e_x, e_n, T_c, dt);
    const double m = pyn::min(1.0, pyn::fdiv(g.e_x_max, pyn::max(e_n, 1e-9)));
    V3 a_cmd;
    for (int i = 0; i < 3; ++i) a_cmd[i] = g.kx[i] * e_x[i] * m + g.kv[i] * e_v[i] + a_ff[i] + a_int[i];
    const double a_z_lo = pyn::max(g.a_z_min, -g.a_z_lim), a_z_hi = pyn::min(g.a_z_max, g.a_z_lim);
    const bool sat_z = !(a_z_lo < a_cmd[2] && a_cmd[2] < a_z_hi);
    a_cmd[2] = pyn::clamp(a_cmd[2], a_z_lo, a_z_hi);
    // the thrust vector, the drag counted; the vertical first, then the cone the tilt leaves
    V3 f = thrust_vector(a_cmd, v_ff, yaw);
    const double up = pyn::max(-f[2], 0.0);
    const double a_hn = pyn::hypot(f[0], f[1]);
    const double a_h_max = up * pyn::tan(g.tilt_max);
    const bool sat_h = a_hn > a_h_max;
    if (sat_h) {
        const double k = a_h_max / a_hn;
        f = {f[0] * k, f[1] * k, f[2]};
    }
    sat = {sat_h, sat_h, sat_z};
    a_cmd = {f[0], f[1], G - up};

    // 5. the attitude along the vector, ANGLE's lag inverted on the line's own attitude
    auto rp = tilt_from_accel_vector(a_cmd[0], a_cmd[1], a_cmd[2], yaw, g.tilt_max);
    double roll_des = rp.first, pitch_des = rp.second;
    if (g.att_lead_s > 0.0 && !done) {
        double ph[2][2];
        const double leads[2] = {g.ff_lead_s, g.ff_lead_s + DT_LEAD};
        for (int k = 0; k < 2; ++k) {
            const auto alv = ff_at(s0, v_dot, leads[k]);
            const V3 f_l = thrust_vector(alv.first, alv.second, yaw + psi_dot * leads[k]);
            const auto r = tilt_from_accel_vector(f_l[0], f_l[1], G + f_l[2], yaw + psi_dot * leads[k], PI_2);
            ph[k][0] = r.first;
            ph[k][1] = r.second;
        }
        const double r1 = ph[0][0], p1 = ph[0][1], r2 = ph[1][0], p2 = ph[1][1];
        const double rd = (r2 - r1) / DT_LEAD, pd = (p2 - p1) / DT_LEAD;
        const double wp = rd - psi_dot * pyn::sin(p1);
        const double wq = pd * pyn::cos(r1) + psi_dot * pyn::sin(r1) * pyn::cos(p1);
        const double cap = g.tilt_max + LEAD_TILT_EXTRA;
        roll_des = pyn::clamp(roll_des + g.att_lead_s * wp, -cap, cap);
        pitch_des = pyn::clamp(pitch_des + g.att_lead_s * wq, -cap, cap);
    }
    const double st = g.att_slew * dt;
    att_des[0] = att_des[0] + pyn::clip_s(roll_des - att_des[0], -st, st);
    att_des[1] = att_des[1] + pyn::clip_s(pitch_des - att_des[1], -st, st);
    roll_des = att_des[0];
    pitch_des = att_des[1];

    // 7. the rate demand
    const auto shaped = rates(dt, a_d, roll, pitch, yaw, w, roll_des, pitch_des, d_yaw, g.yaw_flat != 0.0,
                              false);   // timed_line's body-z row has no damping
    w_cmd = shaped.first;

    // 8. the thrust: the vector's vertical over the measured tilt
    const double cos_tilt = pyn::max(pyn::cos(roll) * pyn::cos(pitch), g.cos_tilt_floor);
    const double thrust = pyn::clamp(up / cos_tilt, g.thrust_min, g.thrust_max);

    out.rates = w_cmd;
    out.rates_raw = shaped.second;
    out.thrust = thrust;
    out.x_d = x_d;
    out.v_d = v_d;
    out.a_d = a_ff;
    out.ref_yaw = yaw_ref.yaw_ref();
    out.ref_yaw_rate = dt > 0 ? pyn::fdiv(d_yaw, dt) : 0.0;
    out.s = s;
    out.closest = closest;
    out.v_cmd = v_cmd;
    out.a_cmd = a_cmd;
    out.a_int = a_int;
    out.att_des = {roll_des, pitch_des};
    out.yaw_ref = yaw_ref.yaw_ref();
    out.e_x = e_x;
    out.cross_track = pyn::norm3(sub(p, x_c).data());
    out.done = done;
    out.remaining = remaining;
    out.yaw_gate = yaw_gate;
    out.yaw_target = yaw_target;
    return out;
}

// ------------------------------------------------------- OHIO: geo_tracker.OhioTracker ----
void GeometricTracker::check_ohio() const {
    const OhioTerms& o = g.ohio;
    // aigp.registry.OHIO_TERM_NEEDS and OHIO_TERM_EXCLUSIVE (ohio_term_conflict)
    if (o.command_drag && !o.thrust_vector) throw std::invalid_argument("ohio term command_drag needs thrust_vector");
    if (o.vector_collective && !o.thrust_vector)
        throw std::invalid_argument("ohio term vector_collective needs thrust_vector");
    if (o.no_yaw_damping && !o.body_yaw_rate) throw std::invalid_argument("ohio term no_yaw_damping needs body_yaw_rate");
    if (o.command_drag && o.rotor_drag)
        throw std::invalid_argument("ohio terms command_drag and rotor_drag cannot be on together");
    if (o.command_drag && o.clamp_feedback_only)
        throw std::invalid_argument("ohio terms command_drag and clamp_feedback_only cannot be on together");
    if (o.vector_collective && o.clamp_feedback_only)
        throw std::invalid_argument("ohio terms vector_collective and clamp_feedback_only cannot be on together");
    // OhioTracker.__init__: each coefficient finite and >= 0; a term on needs one of its own > 0
    const char* terms[4] = {"rotor_drag", "dead_time_lead", "angle_lag_lead", "command_drag"};
    const bool on[4] = {o.rotor_drag, o.dead_time_lead, o.angle_lag_lead, o.command_drag};
    const double vals[4][3] = {{g.drag_dx, g.drag_dy, g.drag_kq}, {g.ff_lead_s, g.ff_lead_thr_s, 0.0},
                               {g.att_lead_s, 0.0, 0.0}, {g.drag_kq, g.drag_dz, 0.0}};
    for (int k = 0; k < 4; ++k) {
        bool any = false;
        for (int i = 0; i < 3; ++i) {
            if (!(vals[k][i] >= 0.0 && std::isfinite(vals[k][i])))
                throw std::invalid_argument(std::string("ohio: ") + terms[k] + "'s coefficients must be finite and >= 0");
            if (vals[k][i] > 0.0) any = true;
        }
        if (on[k] && !any)
            throw std::invalid_argument(std::string("ohio term ") + terms[k] + " is on with its coefficients 0: "
                                        "they come from the fitted plant, none is assumed");
    }
    if (g.tilt_vector != 0.0)
        throw std::invalid_argument("ohio: --course-tilt-vector is pq1's; ohio's thrust vector is its term thrust_vector");
    if (g.yaw_flat != 0.0)
        throw std::invalid_argument("ohio: --course-yaw-flat is timed_line's; ohio's are the terms body_yaw_rate and "
                                    "no_yaw_damping");
}

// rotor_drag's drag (OhioTracker._rotor_drag), the body-frame law Faessler et al. 2018's D = diag(dx, dy, 0)
V3 GeometricTracker::rotor_drag(const V3& v, const V3& f, double yaw) const {
    const auto rp = tilt_from_accel_vector(f[0], f[1], G + f[2], yaw, PI_2);
    const double cr = pyn::cos(rp.first), sr = pyn::sin(rp.first), cp = pyn::cos(rp.second), sp = pyn::sin(rp.second);
    const double cy = pyn::cos(yaw), sy = pyn::sin(yaw);
    const double R[3][3] = {{cp * cy, sr * sp * cy - cr * sy, cr * sp * cy + sr * sy},
                            {cp * sy, sr * sp * sy + cr * cy, cr * sp * sy - sr * cy},
                            {-sp, sr * cp, cr * cp}};
    double vb[3];
    for (int j = 0; j < 3; ++j) vb[j] = R[0][j] * v[0] + R[1][j] * v[1] + R[2][j] * v[2];
    const double sh = pyn::hypot(vb[0], vb[1]);
    const double db[3] = {-(g.drag_dx + g.drag_kq * sh) * vb[0], -(g.drag_dy + g.drag_kq * sh) * vb[1], 0.0};
    V3 out;
    for (int i = 0; i < 3; ++i) out[i] = R[i][0] * db[0] + R[i][1] * db[1] + R[i][2] * db[2];
    return out;
}

// -a_rd (OhioTracker._drag_comp): two fixed-point passes
V3 GeometricTracker::drag_comp(const V3& a, const V3& v, double yaw) const {
    const V3 f{a[0], a[1], a[2] - G};
    V3 dr{0.0, 0.0, 0.0};
    for (int k = 0; k < 2; ++k) dr = rotor_drag(v, {f[0] - dr[0], f[1] - dr[1], f[2] - dr[2]}, yaw);
    return {-dr[0], -dr[1], -dr[2]};
}

// OhioTracker._vector_f: timed_line's thrust_vector with command_drag, else a - g e3
V3 GeometricTracker::vector_f(const V3& a, const V3& v, double yaw) const {
    if (g.ohio.command_drag) return thrust_vector(a, v, yaw);
    return {a[0], a[1], a[2] - G};
}

std::pair<double, double> GeometricTracker::ref_att(double s0, double v_dot, double lead, double yaw_l) const {
    auto alv = ff_at(s0, v_dot, lead);
    V3 a_l = alv.first;
    if (g.ohio.vector_collective) {
        const V3 f_l = vector_f(a_l, alv.second, yaw_l);
        return tilt_from_accel_vector(f_l[0], f_l[1], G + f_l[2], yaw_l, PI_2);
    }
    if (g.ohio.command_drag) {
        const V3 f_l = vector_f(a_l, alv.second, yaw_l);
        a_l = {f_l[0], f_l[1], f_l[2] + G};
    } else if (g.ohio.rotor_drag) {
        const V3 c = drag_comp(a_l, alv.second, yaw_l);
        for (int i = 0; i < 3; ++i) a_l[i] = a_l[i] + c[i];
    }
    if (g.ohio.thrust_vector) return tilt_from_accel_vector(a_l[0], a_l[1], a_l[2], yaw_l, PI_2);
    return tilt_from_accel(a_l[0], a_l[1], yaw_l, PI_2);
}

// OhioTracker._feedback_room: (ff', k), the feed-forward kept whole and the largest k in [0, 1] with
// |ff + k fb| <= cap; a feed-forward over the cap by itself scaled to it, k = 0
std::pair<V2, double> GeometricTracker::feedback_room(const V2& ff, const V2& fb, double cap) {
    const double fn = pyn::hypot(ff[0], ff[1]);
    if (fn >= cap) {
        const double sc = fn > 0.0 ? cap / fn : 0.0;
        return {V2{ff[0] * sc, ff[1] * sc}, 0.0};
    }
    const double bb = fb[0] * fb[0] + fb[1] * fb[1];
    const double tn = pyn::hypot(ff[0] + fb[0], ff[1] + fb[1]);
    if (tn <= cap || bb <= 0.0) return {ff, 1.0};
    const double fbd = ff[0] * fb[0] + ff[1] * fb[1];
    const double k = (-fbd + pyn::sqrt(pyn::max(fbd * fbd - bb * (fn * fn - cap * cap), 0.0))) / bb;
    return {ff, pyn::min(pyn::max(k, 0.0), 1.0)};
}

// OhioTracker._cap: in place on a_cmd, true when it bound; pq1's (fbclamp false) or on the feedback alone
bool GeometricTracker::cap_h(V3& a_cmd, double a_h_max, bool fbclamp, const V3& fb, const V3& ff) const {
    if (!fbclamp) {
        const double a_h = pyn::norm2(a_cmd.data());
        if (a_h > a_h_max) {
            const double k = pyn::fdiv(a_h_max, a_h);
            a_cmd[0] = a_cmd[0] * k;
            a_cmd[1] = a_cmd[1] * k;
        }
        return a_h > a_h_max;
    }
    const auto rk = feedback_room({ff[0], ff[1]}, {fb[0], fb[1]}, a_h_max);
    const V2& f = rk.first;
    const double k = rk.second;
    if (k >= 1.0 && pyn::hypot(f[0], f[1]) == pyn::hypot(ff[0], ff[1])) return false;
    a_cmd[0] = f[0] + k * fb[0];
    a_cmd[1] = f[1] + k * fb[1];
    return true;
}

TrackerOut GeometricTracker::step_ohio(double dt, const V3& p, const V3& v, double roll, double pitch, double yaw,
                                       const V3& w, bool advance_progress) {
    const OhioTerms& on = g.ohio;
    TrackerOut out{};
    dt = pyn::clamp(dt, 1e-3, 0.05);
    t += dt;
    if (g.state_predict_s > 0.0) {
        roll += w[0] * g.state_predict_s;
        pitch += w[1] * g.state_predict_s;
        yaw += w[2] * g.state_predict_s;
    }
    const Governed gv = govern(dt, p, v, advance_progress, out);
    const double closest = gv.closest, remaining = gv.remaining, v_dot = gv.v_dot;
    const double s0 = s;
    // 6 first when the ANGLE lead needs this tick's heading rate, where timed_line has it: before `done` is
    // updated below, which the yaw reference reads
    std::optional<double> d_yaw_o;
    if (on.angle_lag_lead || on.yaw_reference_first) d_yaw_o = yaw_step(closest, p, out, dt);

    // 3. reference (pq1's), and with dead_time_lead the feed-forward ahead
    const size_t is = path.index_at(s0), ic = path.index_at(closest);
    const V3& x_s = path.pts[is];
    const V3& T_s = path.T[is];
    const V3& dT_s = path.dT[is];
    const V3& x_c = path.pts[ic];
    const V3& T_c = path.T[ic];
    const V3 dxs = sub(x_s, x_c);
    const double along = pyn::dot3(dxs.data(), T_c.data());
    V3 x_d, v_d, a_d;
    const double v2 = pyn::pow(v_cmd, 2.0);
    for (int i = 0; i < 3; ++i) {
        x_d[i] = x_c[i] + T_c[i] * along;
        v_d[i] = T_c[i] * v_cmd;
        a_d[i] = pyn::clip_s(v2 * dT_s[i] + v_dot * T_s[i], -g.ff_acc_max, g.ff_acc_max);
    }
    const double lead_h = on.dead_time_lead ? g.ff_lead_s : 0.0;
    V3 a_ff, v_ff;
    if (on.dead_time_lead) {
        auto ah = ff_at(s0, v_dot, lead_h);
        const V3 a_v = ff_at(s0, v_dot, g.ff_lead_thr_s).first;
        a_ff = {ah.first[0], ah.first[1], a_v[2]};
        v_ff = ah.second;
    } else {
        a_ff = a_d;
        v_ff = {T_s[0] * v_cmd, T_s[1] * v_cmd, T_s[2] * v_cmd};
    }
    if (remaining <= 0.05 && v_cmd < 0.05) done = true;
    if (done) {
        x_d = path.at_p(path.s_end);
        v_d = {0.0, 0.0, 0.0};
        a_d = {0.0, 0.0, 0.0};
        a_ff = a_d;
        v_ff = {0.0, 0.0, 0.0};
    }

    // 4. outer loop (pq1's), on the feed-forward, the drag cancelled
    const V3 e_x = sub(x_d, p);
    V3 e_v = sub(v_d, v);
    const double ev_n = pyn::norm3(e_v.data());
    if (ev_n > g.e_v_max) {
        const double k = pyn::fdiv(g.e_v_max, ev_n);
        for (int i = 0; i < 3; ++i) e_v[i] = e_v[i] * k;
    }
    const double e_n = pyn::norm3(e_x.data());
    integrate(e_x, e_n, T_c, dt);
    const double m = pyn::min(1.0, pyn::fdiv(g.e_x_max, pyn::max(e_n, 1e-9)));
    V3 a_cmd, fb{0.0, 0.0, 0.0}, ff = a_ff;
    for (int i = 0; i < 3; ++i) a_cmd[i] = g.kx[i] * e_x[i] * m + g.kv[i] * e_v[i] + a_ff[i] + a_int[i];
    if (on.rotor_drag && !done) {
        const V3 c = drag_comp(a_ff, v_ff, yaw);
        for (int i = 0; i < 3; ++i) {
            a_cmd[i] = a_cmd[i] + c[i];
            ff[i] = a_ff[i] + c[i];
        }
    }
    // clamp_feedback_only: the feedback apart as well, for the cap to act on it alone (a_cmd itself is pq1's sum)
    if (on.clamp_feedback_only)
        for (int i = 0; i < 3; ++i) fb[i] = g.kx[i] * e_x[i] * m + g.kv[i] * e_v[i] + a_int[i];
    const double a_z_lo = pyn::max(g.a_z_min, -g.a_z_lim), a_z_hi = pyn::min(g.a_z_max, g.a_z_lim);
    std::optional<double> up_o;                  // vector_collective: the thrust vector's own vertical
    if (on.thrust_vector) {
        const bool sat_z = !(a_z_lo < a_cmd[2] && a_cmd[2] < a_z_hi);
        a_cmd[2] = pyn::clamp(a_cmd[2], a_z_lo, a_z_hi);
        V3 f{0.0, 0.0, 0.0};
        if (on.command_drag || on.vector_collective) {
            f = vector_f(a_cmd, v_ff, yaw);
            if (!on.vector_collective) a_cmd = {f[0], f[1], f[2] + G};
        }
        if (on.vector_collective) {
            const double up = pyn::max(-f[2], 0.0);
            const double a_hn = pyn::hypot(f[0], f[1]);
            const double a_h_max = up * pyn::tan(g.tilt_max);
            const bool sat_h = a_hn > a_h_max;
            if (sat_h) {
                const double k = a_h_max / a_hn;
                f = {f[0] * k, f[1] * k, f[2]};
            }
            sat = {sat_h, sat_h, sat_z};
            a_cmd = {f[0], f[1], G - up};
            up_o = up;
        } else {
            const double a_h_max = pyn::max(G - a_cmd[2], 0.0) * pyn::tan(g.tilt_max);
            const bool sat_h = cap_h(a_cmd, a_h_max, on.clamp_feedback_only, fb, ff);
            sat = {sat_h, sat_h, sat_z};
        }
    } else {
        const double a_h_max = G * pyn::tan(g.tilt_max);
        const bool sat_h = cap_h(a_cmd, a_h_max, on.clamp_feedback_only, fb, ff);
        sat = {sat_h, sat_h, !(a_z_lo < a_cmd[2] && a_cmd[2] < a_z_hi)};
        a_cmd[2] = pyn::clamp(a_cmd[2], a_z_lo, a_z_hi);
    }

    // 5. the attitude, then ANGLE's lag inverted on the reference's own attitude
    auto rp = on.thrust_vector ? tilt_from_accel_vector(a_cmd[0], a_cmd[1], a_cmd[2], yaw, g.tilt_max)
                               : tilt_from_accel(a_cmd[0], a_cmd[1], yaw, g.tilt_max);
    double roll_des = rp.first, pitch_des = rp.second;
    if (on.angle_lag_lead && !done) {
        const double psi_dot = pyn::fdiv(*d_yaw_o, dt);
        const double leads[2] = {lead_h, lead_h + DT_LEAD};
        double ph[2][2];
        for (int k = 0; k < 2; ++k) {
            const auto r = ref_att(s0, v_dot, leads[k], yaw + psi_dot * leads[k]);
            ph[k][0] = r.first;
            ph[k][1] = r.second;
        }
        const double r1 = ph[0][0], p1 = ph[0][1], r2 = ph[1][0], p2 = ph[1][1];
        const double rd = (r2 - r1) / DT_LEAD, pd = (p2 - p1) / DT_LEAD;
        const double wp = rd - psi_dot * pyn::sin(p1);
        const double wq = pd * pyn::cos(r1) + psi_dot * pyn::sin(r1) * pyn::cos(p1);
        const double cap = g.tilt_max + LEAD_TILT_EXTRA;
        roll_des = pyn::clamp(roll_des + g.att_lead_s * wp, -cap, cap);
        pitch_des = pyn::clamp(pitch_des + g.att_lead_s * wq, -cap, cap);
    }
    const double st = g.att_slew * dt;
    att_des[0] = att_des[0] + pyn::clip_s(roll_des - att_des[0], -st, st);
    att_des[1] = att_des[1] + pyn::clip_s(pitch_des - att_des[1], -st, st);
    roll_des = att_des[0];
    pitch_des = att_des[1];

    // 6 (pq1's place), 7. the rate demand
    const double d_yaw = d_yaw_o ? *d_yaw_o : yaw_step(closest, p, out, dt);
    const auto shaped = rates(dt, a_d, roll, pitch, yaw, w, roll_des, pitch_des, d_yaw, on.body_yaw_rate,
                              !on.no_yaw_damping);
    w_cmd = shaped.first;

    // 8. the collective (pq1's and timed_line's): the vector's vertical over the measured tilt
    const double cos_tilt = pyn::max(pyn::cos(roll) * pyn::cos(pitch), g.cos_tilt_floor);
    double thrust;
    if (up_o) {
        thrust = pyn::clamp(*up_o / cos_tilt, g.thrust_min, g.thrust_max);
    } else {
        const double up = G - a_cmd[2];          // numpy's: max() keeps it unless 0.0 is past it
        const double lift = (0.0 > up) ? pyn::fdiv(0.0, cos_tilt) : up / cos_tilt;
        thrust = pyn::clamp(lift, g.thrust_min, g.thrust_max);
    }

    out.rates = w_cmd;
    out.rates_raw = shaped.second;
    out.thrust = thrust;
    out.x_d = x_d;
    out.v_d = v_d;
    out.a_d = a_ff;
    out.ref_yaw = yaw_ref.yaw_ref();
    out.ref_yaw_rate = dt > 0 ? pyn::fdiv(d_yaw, dt) : 0.0;
    out.s = s;
    out.closest = closest;
    out.v_cmd = v_cmd;
    out.a_cmd = a_cmd;
    out.a_int = a_int;
    out.att_des = {roll_des, pitch_des};
    out.yaw_ref = yaw_ref.yaw_ref();
    out.e_x = e_x;
    out.cross_track = pyn::norm3(sub(p, x_c).data());
    out.done = done;
    out.remaining = remaining;
    out.yaw_gate = yaw_gate;
    out.yaw_target = yaw_target;
    return out;
}


// ============================================================ 3c: the hover law ==
namespace {

// Python's int(x // y) on floats (float_floor_div, then int()): the raise of int() included
long py_int_floordiv(double vx, double wx) {
    if (wx == 0.0) throw pyn::ZeroDivisionError("float floor division by zero");
    double mod = std::fmod(vx, wx);
    double div = (vx - mod) / wx;
    if (mod != 0.0) {
        if ((wx < 0) != (mod < 0)) {
            mod += wx;
            div -= 1.0;
        }
    }
    double floordiv;
    if (div != 0.0) {
        floordiv = std::floor(div);
        if (div - floordiv > 0.5) floordiv += 1.0;
    } else {
        floordiv = std::copysign(0.0, vx / wx);
    }
    if (std::isnan(floordiv)) throw std::domain_error("cannot convert float NaN to integer");
    if (std::isinf(floordiv)) throw std::overflow_error("cannot convert float infinity to integer");
    return static_cast<long>(floordiv);
}

}  // namespace

// ---------------------------------------------- hover_controller.HoverController --
void HoverController::reset(double throttle_now) {
    p_ref = {0.0, 0.0};
    yaw_ref = 0.0;
    pos_int = {0.0, 0.0};
    alt_int = 0.0;
    att_ref = {0.0, 0.0};
    w_cmd = {0.0, 0.0, 0.0};
    thr_prev = throttle_now;
}

HoverOut HoverController::step(double dt, const V3& p, const V3& v, double roll, double pitch, double yaw,
                               const V3& w, double z_up, double vz_up, double z_ref_up, double vz_ref_up,
                               const V2& v_ref_ne, const V2& a_ff_ne, std::optional<Hold> hold_now,
                               std::optional<double> hover_throttle, const std::array<double, 4>* q_est) {
    HoverOut o{};
    dt = pyn::max(1e-3, pyn::min(dt, 0.1));
    const V3 d_b = q_est ? down_body_from_quat(*q_est)
                         : V3{-std::sin(pitch), std::cos(pitch) * std::sin(roll), std::cos(pitch) * std::cos(roll)};
    if (d_b[2] <= 0.05) {
        // Inverted or near-90 deg tilt (e.g. LAND triggered mid-Split-S): recover upright on SO(3)
        // with zero Euler pitch sign flip, freeze altitude integrator, and cut throttle to idle immediately
        // so thrust is never amplified downward into the floor.
        const V3 w_raw = so3_upright_rates(d_b, g.att_kp, g.att_kd, w);
        const V3 lim{g.rate_max, g.rate_max, g.yaw_rate_max};
        const auto shaped = rate_shape(w_cmd, w_raw, dt, lim, g.ang_accel_max, g.rate_tau);
        w_cmd = shaped.first;
        att_ref = {0.0, 0.0};
        const double thr = g.idle_throttle;
        thr_prev = thr;
        o.sticks = plant.sticks(w_cmd);
        o.throttle = thr;
        o.w_cmd = w_cmd;
        o.w_raw = shaped.second;
        o.att_ref = att_ref;
        o.e_att = {0.0, 0.0, 0.0};
        o.a_ne = {0.0, 0.0};
        o.pos_err = {0.0, 0.0};
        o.pos_int = pos_int;
        o.alt_int = alt_int;
        o.tilt = std::acos(pyn::clamp(d_b[2], -1.0, 1.0));
        return o;
    }

    // 1. position -> horizontal acceleration demand (NED)
    V2 e{p_ref[0] - p[0], p_ref[1] - p[1]};
    const double en = pyn::norm2(e.data());
    if (en > g.pos_err_max) {
        const double k = pyn::fdiv(g.pos_err_max, en);
        e = {e[0] * k, e[1] * k};
    }
    const V2 ev{v_ref_ne[0] - v[0], v_ref_ne[1] - v[1]};
    V2 a_ne = a_ff_ne;
    const Hold h = hold_now ? *hold_now : hold;
    if (h == Hold::POSITION) {
        for (int i = 0; i < 2; ++i) pos_int[i] = pyn::clip_s(pos_int[i] + e[i] * dt * g.pos_ki, -g.pos_int_max, g.pos_int_max);
        for (int i = 0; i < 2; ++i) a_ne[i] += g.pos_kp * e[i] + g.pos_kd * ev[i] + pos_int[i];
    } else if (h == Hold::VELOCITY) {
        for (int i = 0; i < 2; ++i) a_ne[i] += g.pos_kd * ev[i];
    }
    const double a_max = G * pyn::tan(g.tilt_max);
    const double an = pyn::norm2(a_ne.data());
    if (an > a_max) {
        const double k = pyn::fdiv(a_max, an);
        a_ne = {a_ne[0] * k, a_ne[1] * k};
    }

    // 2. acceleration -> attitude reference in the heading frame
    const auto rp = tilt_from_accel(a_ne[0], a_ne[1], yaw, g.tilt_max);
    const double st = g.tilt_slew * dt;
    const V2 d{pyn::clip_s(rp.first - att_ref[0], -st, st), pyn::clip_s(rp.second - att_ref[1], -st, st)};
    const V3 w_ff{d[0] / dt, d[1] / dt, 0.0};
    att_ref = {att_ref[0] + d[0], att_ref[1] + d[1]};

    // 3. attitude -> body-rate demand, damped, bounded, smoothed
    const V3 e_att{att_ref[0] - roll, att_ref[1] - pitch, pyn::wrap_pi(yaw_ref - yaw)};
    const V3 kp{g.att_kp, g.att_kp, g.yaw_kp};
    V3 w_raw;
    for (int i = 0; i < 3; ++i) w_raw[i] = w_ff[i] + kp[i] * e_att[i] - g.att_kd * w[i];
    const V3 lim{g.rate_max, g.rate_max, g.yaw_rate_max};
    const auto shaped = rate_shape(w_cmd, w_raw, dt, lim, g.ang_accel_max, g.rate_tau);
    w_cmd = shaped.first;

    // 4. altitude -> throttle, tilt-compensated
    const double ez = z_ref_up - z_up;
    alt_int = pyn::clamp(alt_int + g.alt_ki * ez * dt, -g.alt_int_max, g.alt_int_max);
    const double u_hover = hover_throttle ? *hover_throttle : g.hover_throttle;
    const double thr_v = u_hover + g.alt_kp * ez + g.alt_kd * (vz_ref_up - vz_up) + alt_int;
    const double tilt = pyn::acos(pyn::clamp(pyn::cos(roll) * pyn::cos(pitch), -1.0, 1.0));
    double thr = thr_v / pyn::cos(pyn::min(tilt, g.tilt_comp_max));
    thr = pyn::clamp(thr, pyn::max(g.idle_throttle, g.thr_floor_frac * u_hover), g.max_throttle);
    thr = pyn::clamp(thr, thr_prev - g.thr_slew * dt, thr_prev + g.thr_slew * dt);
    thr_prev = thr;

    // 5. rates -> sticks through the FC's rate curves
    o.sticks = plant.sticks(w_cmd);
    o.throttle = thr;
    o.w_cmd = w_cmd;
    o.w_raw = shaped.second;
    o.att_ref = att_ref;
    o.e_att = e_att;
    o.a_ne = a_ne;
    o.pos_err = e;
    o.pos_int = pos_int;
    o.alt_int = alt_int;
    o.tilt = tilt;
    return o;
}

// ------------------------------------------------------------------ the circles --
V2 circle_centre(const V2& p0, double yaw0, double radius, double direction, std::optional<double> centre_bearing) {
    const double b = centre_bearing ? *centre_bearing : direction * pyn::PI / 2.0;
    return {p0[0] + radius * pyn::cos(yaw0 + b), p0[1] + radius * pyn::sin(yaw0 + b)};
}

CircleReference::CircleReference(const V2& p0_, double yaw0_, double radius, double speed, double laps,
                                 double direction, double ramp_s, CircleYaw mode, std::optional<double> centre_bearing)
    : p0(p0_), yaw0(yaw0_), R(radius), dir(direction >= 0 ? 1.0 : -1.0), yaw_mode(mode) {
    if (radius <= 0 || speed <= 0 || laps <= 0) throw std::domain_error("radius, speed and laps must be positive");
    centre = circle_centre(p0, yaw0, R, dir, centre_bearing);
    theta0 = pyn::atan2(p0[1] - centre[1], p0[0] - centre[0]);
    w_max = pyn::fdiv(speed, R);
    total = 2.0 * pyn::PI * laps;
    alpha = pyn::fdiv(w_max, pyn::max(ramp_s, 1e-3));
    if (total < pyn::fdiv(w_max * w_max, alpha)) w_max = pyn::sqrt(total * alpha);
    t_ramp = pyn::fdiv(w_max, alpha);
    phi_ramp = 0.5 * alpha * pyn::pow(t_ramp, 2.0);
    phi_cruise = total - 2.0 * phi_ramp;
    t_cruise = pyn::fdiv(phi_cruise, w_max);
    duration = 2.0 * t_ramp + t_cruise;
}

std::array<double, 3> CircleReference::profile(double t) const {
    const double a = alpha, wm = w_max, tr = t_ramp, tc = t_cruise;
    if (t <= 0.0) return {0.0, 0.0, 0.0};
    if (t < tr) return {0.5 * a * t * t, a * t, a};
    if (t < tr + tc) return {phi_ramp + wm * (t - tr), wm, 0.0};
    if (t < duration) {
        const double tau = t - tr - tc;
        return {phi_ramp + phi_cruise + wm * tau - 0.5 * a * tau * tau, wm - a * tau, -a};
    }
    return {total, 0.0, 0.0};
}

CircleSample CircleReference::at(double t) const {
    const auto pr = profile(t);
    const double phi = pr[0], w = pr[1], wdot = pr[2];
    const double th = theta0 + dir * phi;
    const double c = pyn::cos(th), s_ = pyn::sin(th);
    CircleSample o{};
    o.p_ref = {centre[0] + R * c, centre[1] + R * s_};
    const double thd = dir * w;
    const double rt = R * thd;
    o.v_ref = {rt * -s_, rt * c};
    const double ra = R * dir * wdot, rc = R * thd * thd;
    o.a_ff = {ra * -s_ - rc * c, ra * c - rc * s_};
    if (yaw_mode == CircleYaw::TANGENT) o.yaw_ref = std::fabs(thd) > 1e-6 ? pyn::atan2(o.v_ref[1], o.v_ref[0]) : yaw0;
    else if (yaw_mode == CircleYaw::CENTRE) o.yaw_ref = pyn::atan2(-s_, -c);
    else o.yaw_ref = yaw0;
    o.theta = th;
    o.speed = std::fabs(R * thd);
    o.progress = phi;
    o.done = t >= duration;
    o.cross_track = 0.0;
    return o;
}

CircleFollower::CircleFollower(const V2& p0_, double yaw0_, double radius, double speed_, double laps,
                               double direction, double ramp_s, CircleYaw mode, std::optional<double> centre_bearing,
                               double speed_ki_, double speed_int_max_, double speed_int_band_)
    : p0(p0_), yaw0(yaw0_), R(radius), speed(speed_), dir(direction >= 0 ? 1.0 : -1.0), speed_ki(speed_ki_),
      speed_int_max(speed_int_max_), speed_int_band(speed_int_band_), yaw_mode(mode) {
    if (radius <= 0 || speed_ <= 0 || laps <= 0) throw std::domain_error("radius, speed and laps must be positive");
    accel = pyn::fdiv(speed, pyn::max(ramp_s, 1e-3));
    total = 2.0 * pyn::PI * laps;
    centre = circle_centre(p0, yaw0, R, dir, centre_bearing);
    theta0 = pyn::atan2(p0[1] - centre[1], p0[0] - centre[0]);
    const double d_total = total * R;
    const double d_ramp = pyn::fdiv(0.5 * pyn::pow(speed, 2.0), accel);
    if (d_total < 2.0 * d_ramp) {
        const double v_pk = pyn::sqrt(d_total * accel);
        duration = pyn::fdiv(2.0 * v_pk, accel);
    } else {
        duration = pyn::fdiv(2.0 * speed, accel) + pyn::fdiv(d_total - 2.0 * d_ramp, speed);
    }
    reset();
}

void CircleFollower::reset() {
    theta_prev = theta0;
    phi_raw = 0.0;
    progress = 0.0;
    v_cmd = 0.0;
    i_speed = 0.0;
    done = false;
}

CircleSample CircleFollower::update(double dt, const V2& p, const V2& v) {
    CircleSample o{};
    dt = pyn::max(1e-3, dt);
    const V2 rel{p[0] - centre[0], p[1] - centre[1]};
    const double r = pyn::norm2(rel.data());
    const double theta = r > 0.1 * R ? pyn::atan2(rel[1], rel[0]) : theta_prev;
    phi_raw += dir * pyn::wrap_pi(theta - theta_prev);
    theta_prev = theta;
    progress = pyn::max(progress, phi_raw);
    const double c = pyn::cos(theta), s_ = pyn::sin(theta);
    const V2 t_hat{dir * -s_, dir * c};
    const V2 n_hat{-c, -s_};
    const double remaining = pyn::max(0.0, total - progress) * R;
    const double v_new = pyn::min3(v_cmd + accel * dt, speed, pyn::sqrt(2.0 * accel * remaining));
    double a_along = pyn::fdiv(v_new - v_cmd, dt);
    v_cmd = v_new;
    if (remaining <= 1e-6 && v_cmd < 0.02) done = true;
    if (done) {
        v_cmd = 0.0;
        i_speed = 0.0;
        a_along = 0.0;
        o.p_ref = p0;
        o.v_ref = {0.0, 0.0};
        o.a_ff = {0.0, 0.0};
    } else {
        const double v_along = pyn::dot2(v.data(), t_hat.data());
        const double dv = v_cmd - v_along;
        if (std::fabs(dv) < speed_int_band)
            i_speed = pyn::clamp(i_speed + speed_ki * dv * dt, -speed_int_max, speed_int_max);
        o.p_ref = {centre[0] + R * c, centre[1] + R * s_};
        const double vs = v_cmd + i_speed;
        o.v_ref = {vs * t_hat[0], vs * t_hat[1]};
        const double cen = pyn::fdiv(pyn::pow(pyn::max(v_along, 0.0), 2.0), R);
        o.a_ff = {a_along * t_hat[0] + cen * n_hat[0], a_along * t_hat[1] + cen * n_hat[1]};
    }
    if (yaw_mode == CircleYaw::TANGENT) o.yaw_ref = pyn::atan2(t_hat[1], t_hat[0]);
    else if (yaw_mode == CircleYaw::CENTRE) o.yaw_ref = pyn::atan2(n_hat[1], n_hat[0]);
    else o.yaw_ref = yaw0;
    o.theta = theta;
    o.cross_track = r - R;
    o.progress = progress;
    o.speed = v_cmd;
    o.done = done;
    return o;
}

StepReference::StepReference(const V2& p0_, double yaw0_, double step_m_, double bearing, double hold_s_, long reps_)
    : p0(p0_), yaw0(yaw0_), step_m(step_m_), hold_s(hold_s_), reps(reps_) {
    if (step_m <= 0 || hold_s <= 0 || reps < 1) throw std::domain_error("step_m and hold_s must be positive, reps at least 1");
    const double b = yaw0 + bearing;
    p_out = {p0[0] + step_m * pyn::cos(b), p0[1] + step_m * pyn::sin(b)};
    n_segments = 2 * reps;
    duration = static_cast<double>(n_segments) * hold_s;
}

std::tuple<V2, long, bool, bool> StepReference::at(double t) const {
    long seg = py_int_floordiv(t, hold_s);
    if (seg < 0) seg = 0;
    if (seg > n_segments - 1) seg = n_segments - 1;
    const bool out = seg % 2 == 0 && t < duration;
    return {out ? p_out : p0, seg, out, t >= duration};
}


// ============================================================ 3d: the gate hold ==
// ------------------------------------------------------------ gate_hold.LineSlew --
LineSlew::LineSlew(const V3& p0_, const V3& p1_, double v_max_, double accel_)
    : p0(p0_), p1(p1_), v_max(v_max_), accel(accel_) {
    const V3 d{p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]};
    L = pyn::norm3(d.data());
    if (L > 1e-9) u = {d[0] / L, d[1] / L, d[2] / L};            // numpy: d / L
    else u = {0.0, 0.0, 0.0};
    done = L <= 1e-6;
}

std::tuple<V3, V3, V3, bool> LineSlew::update(double dt) {
    dt = pyn::max(1e-3, dt);
    const V3 zero{0.0, 0.0, 0.0};
    if (done) return {p1, zero, zero, true};
    const double remaining = pyn::max(0.0, L - s);
    const double v_new = pyn::min3(v + accel * dt, v_max, pyn::sqrt(2.0 * accel * remaining));
    const double a_along = pyn::fdiv(v_new - v, dt);
    v = v_new;
    s = pyn::min(L, s + v * dt);
    if (L - s <= 1e-3 && v < 0.02) {
        done = true;
        s = L;
        v = 0.0;
        return {p1, zero, zero, true};
    }
    return {V3{p0[0] + s * u[0], p0[1] + s * u[1], p0[2] + s * u[2]}, V3{v * u[0], v * u[1], v * u[2]},
            V3{a_along * u[0], a_along * u[1], a_along * u[2]}, false};
}

double LineSlew::duration_of(double length, double v_max, double accel) {
    const double L = std::fabs(length), v = v_max, a = pyn::max(accel, 1e-6);
    const double d_ramp = pyn::fdiv(0.5 * v * v, a);
    if (L < 2.0 * d_ramp) return 2.0 * pyn::sqrt(pyn::fdiv(L, a));
    return pyn::fdiv(2.0 * v, a) + pyn::fdiv(L - 2.0 * d_ramp, v);
}

// ------------------------------------------------------------- gate_hold.YawSlew --
YawSlew::YawSlew(double yaw0_, double turn_, double rate_) : yaw0(yaw0_), turn(turn_) {
    rate = pyn::max(std::fabs(rate_), 1e-6);
    duration = pyn::fdiv(std::fabs(turn), rate);
    done = duration <= 1e-6;
}

std::pair<double, bool> YawSlew::update(double dt) {
    s = pyn::min(std::fabs(turn), s + rate * pyn::max(1e-3, dt));
    if (s >= std::fabs(turn) - 1e-9) done = true;
    return {pyn::wrap_pi(yaw0 + std::copysign(s, turn)), done};
}

// ------------------------------------------------------------ gate_hold.GateHold --
GateHold::GateHold(double approach_mps_, double approach_accel_, double arrive_m_, double settle_m_,
                   double settle_mps_, double settle_deg, double settle_s_, double transit_m_, double transit_mps_,
                   double transit_accel_, double turn_deg, double turn_dps, std::optional<double> turn_start_m_,
                   std::optional<double> rehover_behind_m_, double rehover_right_m_, double blind_margin_s_)
    : approach_mps(approach_mps_), approach_accel(approach_accel_), arrive_m(arrive_m_), settle_m(settle_m_),
      settle_mps(settle_mps_), settle_s(settle_s_), transit_m(transit_m_), transit_mps(transit_mps_),
      transit_accel(transit_accel_), rehover_right_m(rehover_right_m_), blind_margin_s(blind_margin_s_) {
    settle_cos = pyn::cos(settle_deg * pyn::DEG_TO_RAD);
    turn = turn_deg * pyn::DEG_TO_RAD;
    turn_rate = turn_dps * pyn::DEG_TO_RAD;
    turn_start_m = turn_start_m_ ? pyn::min(*turn_start_m_, transit_m) : transit_m;
    rehover_behind_m = rehover_behind_m_ ? *rehover_behind_m_ : transit_m;
}

void GateHold::engage(const V3& p, double yaw, double z_up) {
    z_ref_up = z_up;
    p_ref = {p[0], p[1], -z_up};
    has_p_ref = true;
    yaw_ref = yaw;
    phase = GHPhase::ACQUIRE;
    slew.reset();
    yaw_slew.reset();
    plan.reset();
    s_turn.reset();
    t_still.reset();
    settled = false;
    arrived = false;
}

void GateHold::plan_approach(const V3& p_hold, double yaw_hold) {
    yaw_ref = yaw_hold;
    slew.emplace(p_ref, p_hold, approach_mps, approach_accel);
    phase = GHPhase::APPROACH;
}

std::optional<TransitPlan> GateHold::plan_transit(const AnchorView& an) const {
    if (!an.latched || transit_m <= 0.0) return std::nullopt;
    const V3 fwd{-an.n_L[0], -an.n_L[1], -an.n_L[2]};
    // np.cross([0.0, 0.0, 1.0], fwd), numpy's own products and differences
    const double z0 = 0.0, z1 = 0.0, z2 = 1.0;
    V3 right{z1 * fwd[2] - z2 * fwd[1], z2 * fwd[0] - z0 * fwd[2], z0 * fwd[1] - z1 * fwd[0]};
    const double rn = pyn::max(pyn::norm3(right.data()), 1e-9);
    right = {right[0] / rn, right[1] / rn, right[2] / rn};
    TransitPlan pl{};
    for (int i = 0; i < 3; ++i) {
        pl.p_exit[i] = an.p_L[i] + transit_m * fwd[i];
        const double up = i == 2 ? an.above_m : 0.0;
        pl.p_rehover[i] = an.p_L[i] + rehover_behind_m * fwd[i] + rehover_right_m * right[i] - up;
    }
    pl.yaw_transit = pyn::atan2(fwd[1], fwd[0]);
    pl.yaw_rehover = pyn::wrap_pi(pl.yaw_transit + turn);
    const V3 dx{pl.p_exit[0] - p_ref[0], pl.p_exit[1] - p_ref[1], pl.p_exit[2] - p_ref[2]};
    pl.t_transit = LineSlew::duration_of(pyn::norm3(dx.data()), transit_mps, transit_accel);
    pl.t_turn = pyn::fdiv(std::fabs(turn), pyn::max(turn_rate, 1e-6));
    const V3 dr{pl.p_rehover[0] - pl.p_exit[0], pl.p_rehover[1] - pl.p_exit[1], pl.p_rehover[2] - pl.p_exit[2]};
    pl.t_rehover = LineSlew::duration_of(pyn::norm3(dr.data()), transit_mps, transit_accel);
    const double un = pyn::max(pyn::norm3(dx.data()), 1e-9);
    const V3 u{dx[0] / un, dx[1] / un, dx[2] / un};
    const V3 dl{an.p_L[0] - p_ref[0], an.p_L[1] - p_ref[1], an.p_L[2] - p_ref[2]};
    pl.s_turn = pyn::dot3(dl.data(), u.data()) + turn_start_m;
    pl.blind_s = pl.t_transit + pl.t_turn + pl.t_rehover + blind_margin_s;
    return pl;
}

std::optional<TransitPlan> GateHold::begin_transit(const AnchorView& an) {
    if (phase != GHPhase::HOLD) return std::nullopt;
    const auto pl = plan_transit(an);
    if (!pl) return std::nullopt;
    plan = pl;
    slew.emplace(p_ref, pl->p_exit, transit_mps, transit_accel);
    yaw_slew.reset();
    s_turn = pl->s_turn;
    t_still.reset();
    settled = false;
    arrived = false;
    phase = GHPhase::TRANSIT;
    return pl;
}

double GateHold::settle(double t_now, const V3& p, size_t p_len, const V3& v, double yaw) {
    double err;
    if (p_len >= 3) {
        const V3 d{p_ref[0] - p[0], p_ref[1] - p[1], p_ref[2] - p[2]};
        err = pyn::norm3(d.data());
    } else {
        const double d[2] = {p_ref[0] - p[0], p_ref[1] - p[1]};
        err = pyn::norm2(d);
    }
    const bool still = err < settle_m && pyn::norm3(v.data()) < settle_mps &&
                       pyn::cos(pyn::wrap_pi(yaw_ref - yaw)) > settle_cos;
    if (still) {
        if (!t_still) t_still = t_now;
    } else {
        t_still.reset();
    }
    settled = t_still.has_value() && t_now - *t_still >= settle_s;
    return err;
}

GateHoldOut GateHold::step(double dt, double t_now, const V3& p, size_t p_len, const V3& v, double yaw) {
    GateHoldOut o{};
    o.v_ref = {0.0, 0.0, 0.0};
    o.a_ff = {0.0, 0.0, 0.0};
    if (phase == GHPhase::APPROACH && slew) {
        bool done;
        std::tie(p_ref, o.v_ref, o.a_ff, done) = slew->update(dt);
        if (done) phase = GHPhase::HOLD;
    } else if (phase == GHPhase::TRANSIT) {
        bool done;
        std::tie(p_ref, o.v_ref, o.a_ff, done) = slew->update(dt);
        if (!yaw_slew && (done || slew->s >= *s_turn)) yaw_slew.emplace(yaw_ref, turn, turn_rate);
        if (yaw_slew) yaw_ref = yaw_slew->update(dt).first;
        if (done) phase = GHPhase::TURN;
    } else if (phase == GHPhase::TURN) {
        const auto r = yaw_slew->update(dt);
        yaw_ref = r.first;
        if (r.second) {
            slew.emplace(p_ref, plan->p_rehover, transit_mps, transit_accel);
            phase = GHPhase::REHOVER;
        }
    } else if (phase == GHPhase::REHOVER && !arrived) {
        bool done;
        std::tie(p_ref, o.v_ref, o.a_ff, done) = slew->update(dt);
        arrived = done;
    }
    o.set_reference = phase != GHPhase::ACQUIRE;
    if (o.set_reference) z_ref_up = -p_ref[2];
    o.err = pyn::NaN;
    if (phase == GHPhase::HOLD || (phase == GHPhase::REHOVER && arrived)) {
        o.err = settle(t_now, p, p_len, v, yaw);
    } else {
        t_still.reset();
        settled = false;
    }
    return o;
}

}  // namespace ctl
