// The simulator's quadcopter: see quad_plant.hpp.
#include "sim/quad_plant.hpp"

#include <algorithm>
#include <cmath>
#include <sstream>

namespace aigp {
namespace sim {

namespace {
constexpr double G = 9.80665;
constexpr double RAD2DEG = 180.0 / 3.14159265358979323846;
// Betaflight's gain scalings (pid.h: PTERM_SCALE, ITERM_SCALE, DTERM_SCALE) and its mixer's
constexpr double PTERM_SCALE = 0.032029, ITERM_SCALE = 0.244381, DTERM_SCALE = 0.000529;
constexpr double PID_MIXER_SCALING = 1000.0;

double clampd(double x, double lo, double hi) { return std::min(std::max(x, lo), hi); }

constexpr double PI = 3.14159265358979323846;
// 1 / sqrt(2^(1/3) - 1): Betaflight's PT3 gain scale (filter.c ptnFilterGain order 3), so the cutoff is the whole filter's -3 dB
constexpr double PT3_SCALE = 1.961459;
// a PT1 stage's gain at cutoff `hz` and step dt: k = 1 - exp(-2 pi hz dt), exact for the plant's 1 kHz step (Betaflight's dt / (RC + dt) is within 2 % of it at its 4 kHz loop)
double pt1_gain(double hz, double dt) { return 1.0 - std::exp(-2.0 * PI * hz * dt); }
}  // namespace

double induced_velocity(double v0, double vc, double vh) {
    // Glauert's v sqrt(vh^2 + (vc + v)^2) = v0^2 by Newton from the vertical-climb root (exact at vh 0, vc >= 0)
    double v = -0.5 * vc + std::sqrt(0.25 * vc * vc + v0 * v0);
    for (int it = 0; it < 8; ++it) {
        const double a = vc + v, sq = std::sqrt(vh * vh + a * a);
        const double g = v * sq - v0 * v0, dg = sq + (sq > 1e-12 ? v * a / sq : 0.0);
        if (dg < 1e-9) break;
        v = std::max(v - g / dg, 0.05 * v0);
    }
    if (vc >= 0.0) return v;
    // descent: Johnson's polynomial for the vortex-ring and turbulent-wake states, v_i / v0 against vc / v0 in [-2, 0]
    const double x = std::max(vc / v0, -2.0);
    const double poly = v0 * (1.0 - 1.125 * x - 1.372 * x * x - 1.718 * x * x * x - 0.655 * x * x * x * x);
    const double q = clampd((vh / v0 - 0.25) / 0.35, 0.0, 1.0), w = q * q * (3.0 - 2.0 * q);
    return (1.0 - w) * poly + w * v;
}

QuadPlant::QuadPlant(const Airframe& af, const Betaflight& fc, std::vector<Gate> gates, GateFrame frame, const Realism& rl)
    : af_(af), fc_(fc), rl_(rl), gates_(std::move(gates)), frame_(frame),
      yaw_curve_(fc.yaw_rc_rate, fc.yaw_srate, fc.yaw_expo, ctl::SETPOINT_RATE_LIMIT) {
    inertia_ = Eigen::Vector3d(af_.ixx, af_.iyy, af_.izz).asDiagonal();
    inertia_inv_ = inertia_.inverse();
    // QUADX, body FRD: front-right, rear-right, rear-left, front-left. Props-in, Betaflight's
    // default: FR and RL turn counter-clockwise seen from above, so their reaction yaws right
    const double h = af_.arm_m / std::sqrt(2.0);
    arm_ = {Vec3(h, h, 0.0), Vec3(-h, h, 0.0), Vec3(-h, -h, 0.0), Vec3(h, -h, 0.0)};
    spin_ = {1.0, -1.0, 1.0, -1.0};
    weight_n_ = af_.mass_kg * G;
    t_max_ = af_.twr * weight_n_ / 4.0;
    thr_lut_ = ctl::bf::throttle_lut(fc_.thr_mid, fc_.thr_expo);
    sitl_lut_ = ctl::bf::throttle_lut(50.0, 0.0);
    o_hover_ = motor_output(af_.hover_throttle);
    for (Gate& g : gates_) g.axis = Vec3(g.axis.x(), g.axis.y(), 0.0).normalized();
    reset(Vec3::Zero(), 0.0);
}

void QuadPlant::reset(const Vec3& p_ned, double yaw, bool motors_at_hover) {
    p_ = p_ned;
    v_.setZero();
    w_.setZero();
    a_.setZero();
    q_ = Eigen::Quaterniond(Eigen::AngleAxisd(yaw, Vec3::UnitZ()));
    thrust_.fill(motors_at_hover ? weight_n_ / 4.0 : 0.0);
    iterm_.fill(0.0);
    have_prev_ = false;
    on_ground_ = p_.z() >= 0.0;
    amps_ = 0.0;
    used_ah_ = 0.0;
    v_slow_ = 0.0;
    volts_ = af_.cells * af_.cell_v_rest;
    strike_.clear();
    airmode_active_ = false;
    dyn_idle_i_ = 0.0;
    prev_min_rps_ = 0.0;
    rl_init_ = false;
    f_inflow_ = f_ground_ = w_ratio_ = 1.0;
    const double omega_h = af_.rpm_hover * 2.0 * PI / 60.0;
    for (size_t m = 0; m < 4; ++m) omega_prev_[m] = omega_h * std::sqrt(std::max(thrust_[m], 0.0) / (weight_n_ / 4.0));
}

// Betaflight's PT3 on one channel (0 roll, 1 pitch, 2 yaw, 3 throttle): three PT1 stages each at the cutoff x PT3_SCALE
double QuadPlant::pt3(size_t ch, double x, double hz, double dt) {
    const double k = pt1_gain(hz * PT3_SCALE, dt);
    std::array<double, 3>& a = pt3_[ch];
    a[0] += k * (x - a[0]);
    a[1] += k * (a[0] - a[1]);
    a[2] += k * (a[1] - a[2]);
    return a[2];
}

// Betaflight 4.4.3's throttle path: ONE copy, ctl::bf (control_core; moved there verbatim 2026-10-14 so that
// --course-law ohio's throttle_curve inverts this very function; Python aigp.control.fc_throttle)
double QuadPlant::fc_throttle(double throttle) const {
    return ctl::bf::stick_to_mixer(throttle, fc_.min_check, fc_.throttle_curve, thr_lut_);
}
// TPA (pid.c pidUpdateTpaFactor, on the mixer's throttle): D, or P and D, cut by tpa_rate past the breakpoint
double QuadPlant::tpa_factor(double thr) const {
    if (fc_.tpa_rate <= 0.0) return 1.0;
    const double bp = (fc_.tpa_breakpoint - 1000.0) / 1000.0;
    double rate = fc_.tpa_rate / 100.0;
    if (thr > bp) {
        if (thr < 1.0) rate *= (thr - bp) / (1.0 - bp);
    } else {
        rate = 0.0;
    }
    return 1.0 - rate;
}

double QuadPlant::tl_compensate(double throttle) const { return ctl::bf::tl_compensate(throttle, fc_.thrust_linear); }
double QuadPlant::tl_apply(double x) const { return ctl::bf::tl_apply(x, fc_.thrust_linear); }
double QuadPlant::motor_output(double throttle) const {
    return ctl::bf::motor_output(throttle, fc_.min_check, fc_.idle, fc_.throttle_curve, fc_.thrust_linear,
                                 fc_.dyn_idle_min_rpm, thr_lut_);
}

Vec3 QuadPlant::rpy() const {
    const Eigen::Matrix3d R = q_.toRotationMatrix();
    return Vec3(std::atan2(R(2, 1), R(2, 2)), -std::asin(clampd(R(2, 0), -1.0, 1.0)), std::atan2(R(1, 0), R(0, 0)));
}

Vec3 QuadPlant::specific_force_body() const {
    return q_.toRotationMatrix().transpose() * (a_ - Vec3(0.0, 0.0, G));
}

// Betaflight 4.4: the commanded thrust of each motor, N
std::array<double, 4> QuadPlant::fc(double dt, const Sticks& s) {
    std::array<double, 4> out{};
    if (!s.armed || struck()) {                      // disarmed, or struck: the motors stop
        iterm_.fill(0.0);
        have_prev_ = false;
        airmode_active_ = false;                     // core.c: AIRMODE is deactivated with the disarm
        rl_init_ = false;
        return out;
    }
    const double us = 1000.0 + 1000.0 * s.throttle;
    double thr = fc_throttle(s.throttle);
    // Realism: RC smoothing (PT3 on the sticks and the throttle), then throttle boost; the filters start on their first input
    const bool first = !rl_init_;
    double stick_roll = s.roll, stick_pitch = s.pitch, stick_yaw = s.yaw;
    if (rl_.rc_smoothing) {
        if (first) {
            const double in[4] = {s.roll, s.pitch, s.yaw, thr};
            for (size_t c = 0; c < 4; ++c) pt3_[c] = {in[c], in[c], in[c]};
        }
        stick_roll = pt3(0, s.roll, rl_.rc_setpoint_hz, dt);
        stick_pitch = pt3(1, s.pitch, rl_.rc_setpoint_hz, dt);
        stick_yaw = pt3(2, s.yaw, rl_.rc_setpoint_hz, dt);
        thr = clampd(pt3(3, thr, rl_.rc_throttle_hz, dt), 0.0, 1.0);
    }
    if (rl_.throttle_boost) {
        if (first) boost_lpf_ = thr;
        boost_lpf_ += pt1_gain(rl_.boost_cutoff_hz, dt) * (thr - boost_lpf_);
        thr = clampd(thr + rl_.boost_gain * (thr - boost_lpf_), 0.0, 1.0);
    }
    if (fc_.airmode) {
        // core.c processRxModes: AIRMODE is activated once the throttle reaches airmode_start_throttle_percent
        // (calculateThrottlePercent) and stays so until the disarm; until then a throttle under min_check resets
        // the I terms (pidSetItermReset). The FC knows no pad: on it the I terms wind as the real FC's do
        const int mincheck = static_cast<int>(std::lround(fc_.min_check));
        const int rc = std::min(std::max(static_cast<int>(std::lround(us)), 1000), 2000);
        const int pct = std::min(std::max((rc - mincheck) * 100 / (2000 - mincheck), 0), 100);
        if (pct >= fc_.airmode_start_pct) airmode_active_ = true;
        if (rc < mincheck && !airmode_active_) iterm_.fill(0.0);
    } else if (us < fc_.min_check || on_ground_) {
        // AIRMODE off: the I terms reset while the throttle is low; on the pad the body is held
        // level, so they would only wind
        iterm_.fill(0.0);
    }
    const double tpa = tpa_factor(thr);

    // ANGLE: the target is the stick x level_limit, the rate setpoint the error x strength / 10
    // (pidLevel); stick forward is nose down, a negative FRD pitch. Yaw: the rate curve
    const Vec3 att = rpy() * RAD2DEG + Vec3(fc_.att_bias_deg[0], fc_.att_bias_deg[1], 0.0);
    const double lim = fc_.level_limit_deg, gain = fc_.level_strength / 10.0;
    const double roll_t = clampd(stick_roll * lim, -lim, lim), pitch_t = -clampd(stick_pitch * lim, -lim, lim);
    const std::array<double, 3> sp{(roll_t - att.x()) * gain, (pitch_t - att.y()) * gain, yaw_curve_.rate_dps(stick_yaw)};

    // the rate PID on the gyro (deg/s); D on the measurement
    std::array<double, 3> u{};
    for (int k = 0; k < 3; ++k) {
        double gyro = w_(k) * RAD2DEG;
        if (rl_.fc_filters) {                        // gyro low-pass 1 then 2 (PT1 each)
            std::array<double, 2>& gf = gyro_f_[static_cast<size_t>(k)];
            if (first) gf = {gyro, gyro};
            gf[0] += pt1_gain(rl_.gyro_lpf1_hz, dt) * (gyro - gf[0]);
            gf[1] += pt1_gain(rl_.gyro_lpf2_hz, dt) * (gf[0] - gf[1]);
            gyro = gf[1];
        }
        const double e = sp[static_cast<size_t>(k)] - gyro;
        const double P = fc_.p[static_cast<size_t>(k)] * PTERM_SCALE * e * (fc_.tpa_pd ? tpa : 1.0);
        double& I = iterm_[static_cast<size_t>(k)];
        double di = fc_.i[static_cast<size_t>(k)] * ITERM_SCALE * e * dt;
        if (rl_.iterm_relax && k < 2) {              // pid.c applyItermRelax, SETPOINT: no winding while the setpoint moves
            double& lpf = relax_lpf_[static_cast<size_t>(k)];
            if (first) lpf = sp[static_cast<size_t>(k)];
            lpf += pt1_gain(rl_.iterm_relax_cutoff_hz, dt) * (sp[static_cast<size_t>(k)] - lpf);
            di *= std::max(0.0, 1.0 - std::fabs(sp[static_cast<size_t>(k)] - lpf) / rl_.iterm_relax_threshold_dps);
        }
        I = clampd(I + di, -fc_.iterm_limit, fc_.iterm_limit);
        double D = have_prev_ ? -fc_.d[static_cast<size_t>(k)] * DTERM_SCALE * (gyro - gyro_prev_[static_cast<size_t>(k)]) / dt * tpa
                              : 0.0;
        if (rl_.fc_filters) {                        // D-term low-pass 1 (dynamic with the throttle) then 2
            std::array<double, 2>& df = dterm_f_[static_cast<size_t>(k)];
            if (first) df = {0.0, 0.0};
            const double dg = have_prev_ ? (gyro - gyro_prev_[static_cast<size_t>(k)]) / dt : 0.0;
            const double dyn = clampd(thr + thr * (1.0 - thr) * rl_.dterm_lpf1_expo / 10.0, 0.0, 1.0);
            const double cut1 = rl_.dterm_lpf1_min_hz + (rl_.dterm_lpf1_max_hz - rl_.dterm_lpf1_min_hz) * dyn;
            df[0] += pt1_gain(cut1, dt) * (dg - df[0]);
            df[1] += pt1_gain(rl_.dterm_lpf2_hz, dt) * (df[0] - df[1]);
            D = -fc_.d[static_cast<size_t>(k)] * DTERM_SCALE * df[1] * tpa;
        }
        gyro_prev_[static_cast<size_t>(k)] = gyro;
        const double lim_k = k == 2 ? fc_.pidsum_limit_yaw : fc_.pidsum_limit;
        u[static_cast<size_t>(k)] = clampd(P + I + D, -lim_k, lim_k) / PID_MIXER_SCALING;
    }
    have_prev_ = true;
    if (rl_.any()) rl_init_ = true;

    // QUADX: roll right raises the left motors, pitch up the front ones, yaw right the motors
    // whose reaction yaws right; the mix scaled into range (applyMixerAdjustment; AIRMODE on: below)
    std::array<double, 4> mix{};
    for (size_t m = 0; m < 4; ++m)
        mix[m] = u[0] * (arm_[m].y() > 0 ? -1.0 : 1.0) + u[1] * (arm_[m].x() > 0 ? 1.0 : -1.0) + u[2] * spin_[m];
    // dynamic idle (mixer.c calculateThrottleAndCurrentMotorEndpoints): the bottom of the motors' range raised
    // to hold the slowest rotor at dyn_idle_min_rpm, a PID on its speed (here the plant's thrust through the
    // hover's: rpm ~ sqrt(thrust)), capped at dyn_idle_max_increase once AIRMODE is active, at 5 % before
    double raise = 0.0;
    if (fc_.dyn_idle_min_rpm > 0.0) {
        const double max_inc = airmode_active_ ? fc_.dyn_idle_max_increase * 0.001 : 0.05;
        double min_rps = 1e9;
        for (size_t m = 0; m < 4; ++m)
            min_rps = std::min(min_rps, af_.rpm_hover / 60.0 * std::sqrt(std::max(thrust_[m], 0.0) / (weight_n_ / 4.0)));
        double err = fc_.dyn_idle_min_rpm / 60.0 - min_rps;
        min_rps = prev_min_rps_ + (800.0 * dt / 20.0) * (min_rps - prev_min_rps_);
        const double dterm = (prev_min_rps_ - min_rps) * (fc_.dyn_idle_d * 0.0000003 / dt);
        prev_min_rps_ = min_rps;
        const double pterm = err * fc_.dyn_idle_p * 0.00015;
        err = std::max(-0.1, err);
        dyn_idle_i_ = clampd(dyn_idle_i_ + err * fc_.dyn_idle_i * 0.01 * dt, 0.0, max_inc);
        raise = clampd(pterm + dyn_idle_i_ + dterm, 0.0, max_inc);
        thr = std::max(thr, 0.01);                   // mixTable: the 1 % floor with dynamic idle on
    }
    thr = tl_compensate(thr);                        // mixTable: thrust_linear's compensation (0: none)
    if (fc_.airmode) {
        // applyMixerAdjustment (mixer_type LEGACY) with AIRMODE: the mix scaled into range when it spans more
        // than the motors' range, the throttle moved so that no motor clips, up at the bottom as at the top
        double mmax = 0.0, mmin = 0.0;
        for (double x : mix) {
            if (x > mmax) {
                mmax = x;
            } else if (x < mmin) {
                mmin = x;
            }
        }
        const double norm = mmax - mmin > 1.0 ? 1.0 / (mmax - mmin) : 1.0;
        for (double& x : mix) x *= norm;
        thr = clampd(thr, -mmin * norm, 1.0 - mmax * norm);
    } else {
        const double mmin = *std::min_element(mix.begin(), mix.end()), mmax = *std::max_element(mix.begin(), mix.end());
        if (mmax - mmin > 1.0) {
            for (double& x : mix) x /= mmax - mmin;
        } else if (thr > 0.5) {
            thr = clampd(thr, -mmin, 1.0 - mmax);
        }
    }
    const double vscale = af_.v_ref > 0.0 ? std::pow(volts_ / af_.v_ref, af_.v_exp) : 1.0;
    // applyMixToMotors: thrust_linear on each motor, then the range [motorRangeMin, motorRangeMax]; with dynamic
    // idle its bottom is DSHOT_MIN_THROTTLE (0 here) plus the raise. Neither on: the plant's own (idle + the rest)
    const bool endpoints = fc_.thrust_linear > 0.0 || fc_.dyn_idle_min_rpm > 0.0;
    const double low = fc_.dyn_idle_min_rpm > 0.0 ? 0.0 : fc_.idle;
    const double range_min = low + raise * (1.0 - low);
    for (size_t m = 0; m < 4; ++m) {
        const double o = endpoints ? clampd(range_min + (1.0 - range_min) * tl_apply(thr + mix[m]), range_min, 1.0)
                                   : fc_.idle + (1.0 - fc_.idle) * clampd(thr + mix[m], 0.0, 1.0);
        const double t = weight_n_ / 4.0 * std::pow(std::max(o * vscale, 0.0) / o_hover_, af_.thrust_exp);
        out[m] = std::min(t * af_.motor_gain[m], t_max_ * af_.motor_gain[m]);
    }
    return out;
}

void QuadPlant::step(double dt, const Sticks& s) {
    if (dt <= 0.0) return;
    integrate(dt, fc(dt, s), s.armed);
}

void QuadPlant::set_sitl_chain(double thr_mid, double thr_expo, double thrust_linear) {
    sitl_lut_ = ctl::bf::throttle_lut(thr_mid, thr_expo);
    sitl_tl_ = thrust_linear;
}

// The stack's thrust map was measured on the real drone from the STICK's throttle, so it already holds
// what Betaflight does between that stick and a motor (min_check, the throttle curve, thrust_linear's
// compensation and linearisation, the idle: ctl::bf::motor_output). An output o is taken back to the
// stick throttle that gives it with nothing mixed in, and that stick's thrust is the map's. Away from
// zero mix this assumes each motor's thrust is the same static function of its own output. Not
// inverted: throttle_boost (a transient) and dynamic idle (it needs RPM telemetry the SITL lacks).
// Betaflight's throttle is in whole microseconds, so the output is a step in the stick: the stick
// taken is the middle of the step that gives o
double QuadPlant::thrust_of_output(double o) const {
    if (!(o > 0.0)) return 0.0;                      // the disarmed command: the motor stops
    auto out = [&](double r) { return ctl::bf::motor_output(r, fc_.min_check, fc_.idle, true, sitl_tl_, 0.0, sitl_lut_); };
    auto edge = [&](bool at) {                       // the output rises with the throttle: bisection
        double lo = 0.0, hi = 1.0;
        for (int i = 0; i < 60; ++i) {
            const double mid = 0.5 * (lo + hi);
            ((at ? out(mid) <= o : out(mid) < o) ? lo : hi) = mid;
        }
        return lo;
    };
    const double r = 0.5 * (edge(false) + edge(true));
    const double vscale = af_.v_ref > 0.0 ? std::pow(volts_ / af_.v_ref, af_.v_exp) : 1.0;
    const double t = weight_n_ / 4.0 * std::pow(std::max(motor_output(r) * vscale, 0.0) / o_hover_, af_.thrust_exp);
    return std::min(t, t_max_);
}

void QuadPlant::step_motors(double dt, const std::array<double, 4>& out, bool armed) {
    if (dt <= 0.0) return;
    std::array<double, 4> cmd{};
    if (!struck())
        for (size_t m = 0; m < 4; ++m) cmd[m] = thrust_of_output(out[m]) * af_.motor_gain[m];
    integrate(dt, cmd, armed);
}

void QuadPlant::integrate(double dt, const std::array<double, 4>& cmd, bool armed) {
    // the motors: a first-order lag on the commanded thrust (Realism spool: on the rotor speed, slower down than up)
    if (rl_.spool) {
        for (size_t m = 0; m < 4; ++m) {
            double sp = std::sqrt(std::max(thrust_[m], 0.0));
            const double sc = std::sqrt(std::max(cmd[m], 0.0));
            const double tau_m = sc >= sp ? af_.motor_tau_s : af_.motor_tau_s * rl_.spool_down_ratio;
            sp += (sc - sp) * (1.0 - std::exp(-dt / tau_m));
            thrust_[m] = sp * sp;
        }
    } else {
        const double k = 1.0 - std::exp(-dt / af_.motor_tau_s);
        for (size_t m = 0; m < 4; ++m) thrust_[m] += (cmd[m] - thrust_[m]) * k;
    }
    const Eigen::Matrix3d R = q_.toRotationMatrix();
    const Vec3 vb = R.transpose() * v_;
    const double sh = std::hypot(vb.x(), vb.y());
    // Realism: the air through the discs (inflow, ground effect) scales each rotor's thrust as the force; the rotor speed
    // (rotor drag, the inertia terms) is read from the lagged thrust. Each factor is 1.0 with its switch off
    const double w_each = weight_n_ / 4.0, omega_h = af_.rpm_hover * 2.0 * PI / 60.0;
    double t_raw = 0.0;
    for (size_t m = 0; m < 4; ++m) t_raw += thrust_[m];
    std::array<double, 4> te = thrust_;
    f_inflow_ = f_ground_ = w_ratio_ = 1.0;
    if (rl_.inflow || rl_.ground_effect) {
        const double t_each = t_raw / 4.0;
        const double area = PI * rl_.prop_radius_m * rl_.prop_radius_m;
        if (t_each > 0.02 * w_each) {
            const double v0 = std::sqrt(t_each / (2.0 * rl_.air_density * area));
            if (rl_.inflow) {
                const double vc = -vb.z();
                const double vi = induced_velocity(v0, vc, sh);
                const double omega = omega_h * std::sqrt(t_each / w_each);
                const double ct_h = w_each / (rl_.air_density * area * (omega_h * rl_.prop_radius_m) * (omega_h * rl_.prop_radius_m));
                const double sens = rl_.inflow_gain * rl_.blade_solidity * rl_.lift_slope / (4.0 * ct_h);
                const double f_full = -sens * (vi + vc - v0) / (omega * rl_.prop_radius_m);
                const double f_lin = -sens * vc / (2.0 * omega * rl_.prop_radius_m);   // the same law linearised in the climb rate at the hover
                double f = clampd(1.0 + f_full - f_lin, rl_.inflow_min, rl_.inflow_max);
                if (vc < 0.0) {
                    const double x = vc / v0, r = sh / (0.5 * v0);
                    f *= 1.0 - rl_.vortex_ring_depth * std::exp(-((x + 1.0) / 0.5) * ((x + 1.0) / 0.5)) * std::exp(-r * r);
                }
                f_inflow_ = f;
            }
            if (rl_.ground_effect) {
                double sum = 0.0;
                for (size_t m = 0; m < 4; ++m) {
                    const double h = std::max(-(p_.z() + (R * arm_[m]).z()), 0.5 * rl_.prop_radius_m);
                    const double zeta = rl_.prop_radius_m / (4.0 * h);
                    const double ratio = 1.0 / (1.0 - rl_.ground_gain * zeta * zeta / (1.0 + (sh / v0) * (sh / v0)));
                    te[m] *= ratio;
                    sum += ratio;
                }
                f_ground_ = sum / 4.0;
            }
        }
        for (size_t m = 0; m < 4; ++m) te[m] *= f_inflow_;
    }
    double total = 0.0, total_eff = 0.0;
    Vec3 tau = -af_.rot_damping * w_;
    for (size_t m = 0; m < 4; ++m) {
        total += thrust_[m];
        total_eff += te[m];
        tau += (arm_[m] - Vec3(af_.com_x, af_.com_y, 0.0)).cross(Vec3(0.0, 0.0, -te[m]));
        tau.z() += spin_[m] * af_.yaw_torque_m * thrust_[m];
    }
    double kl = af_.drag_kl;
    if (rl_.rotor_drag) {                            // rotor drag follows the rotors' mean speed, at the rotor plane
        double mean = 0.0;
        for (size_t m = 0; m < 4; ++m) mean += std::sqrt(std::max(thrust_[m], 0.0) / w_each);
        w_ratio_ = mean / 4.0;
        kl *= std::pow(w_ratio_, rl_.rotor_drag_exp);
        tau.x() += rl_.rotor_height_m * (-af_.mass_kg * kl * vb.y());
        tau.y() += -rl_.rotor_height_m * (-af_.mass_kg * kl * vb.x());
    }
    if (rl_.rotor_inertia) {                         // the reaction of a rotor speed change; the rotors' gyroscopic torque
        double hz = 0.0;
        for (size_t m = 0; m < 4; ++m) {
            const double om = omega_h * std::sqrt(std::max(thrust_[m], 0.0) / w_each);
            tau.z() += spin_[m] * rl_.rotor_inertia_kgm2 * (om - omega_prev_[m]) / dt;
            omega_prev_[m] = om;
            hz += -spin_[m] * rl_.rotor_inertia_kgm2 * om;
        }
        tau.x() += -w_.y() * hz;
        tau.y() += w_.x() * hz;
    }
    // the body: thrust and drag in FRD, gravity in NED
    const double kh = kl + af_.drag_kq * sh;
    const Vec3 fb(-kh * vb.x(), -kh * vb.y(), -af_.drag_dz * vb.z() - total_eff / af_.mass_kg);
    a_ = R * fb + Vec3(0.0, 0.0, G) + push_;
    const Vec3 wdot = inertia_inv_ * (tau - w_.cross(inertia_ * w_));
    w_ += wdot * dt;
    const Vec3 dth = w_ * dt;
    if (dth.norm() > 0.0) q_ = (q_ * Eigen::Quaterniond(Eigen::AngleAxisd(dth.norm(), dth.normalized()))).normalized();
    v_ += a_ * dt;
    p_ += v_ * dt;

    // the pad: pressed into it, the drone sits level and still on it
    if (p_.z() >= 0.0) {
        p_.z() = 0.0;
        if (v_.z() >= 0.0) {
            const double yaw = rpy().z();
            v_.setZero();
            w_.setZero();
            a_.setZero();
            q_ = Eigen::Quaterniond(Eigen::AngleAxisd(yaw, Vec3::UnitZ()));
            on_ground_ = true;
        }
    } else {
        on_ground_ = false;
    }
    if (!on_ground_ && !struck()) contact_gates();

    // the battery: current from the thrust through the hover current, the drop on r_int
    amps_ = armed ? af_.i_idle + (af_.i_hover - af_.i_idle) * std::pow(total / weight_n_, 1.5) : 0.0;
    used_ah_ += amps_ * dt / 3600.0;
    const double soc = clampd(1.0 - used_ah_ / af_.capacity_ah, 0.0, 1.0);
    if (af_.r_slow > 0.0) v_slow_ += (amps_ * af_.r_slow - v_slow_) * (1.0 - std::exp(-dt / af_.tau_slow_s));
    volts_ = af_.cells * (af_.cell_v_empty + (af_.cell_v_rest - af_.cell_v_empty) * soc) - amps_ * af_.r_int - v_slow_;
}

// A gate's frame (sim/contact.hpp): the prop circle touching a member is a strike
void QuadPlant::contact_gates() {
    const std::string hit = gate_member_touched(gates_, frame_, p_, af_.radius_m);
    if (hit.empty()) return;
    std::ostringstream os;
    os.precision(2);
    os << std::fixed << hit << " at " << v_.norm() << " m/s";
    strike_ = os.str();
}

}  // namespace sim
}  // namespace aigp
