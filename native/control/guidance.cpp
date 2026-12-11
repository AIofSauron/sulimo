// guidance.cpp -- see guidance.hpp; onboard/start_sequence.py's law-side methods, statement for
// statement (command, command_course, cascade_sticks, _pub_course, _enter_hold, _hold_yaw,
// _leave_hold, attitude, and the law parts of enter_takeoff, enter_course, request_land).
#include "guidance.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "pyfmt.hpp"
#include "pynum.hpp"

namespace ctl {

using aigplog::Value;
using pyfmt::fixed;
using pyfmt::g;

namespace {

inline Value I(long v) { return Value(static_cast<int64_t>(v)); }
inline double deg(double x) { return x * pyn::RAD_TO_DEG; }      // math.degrees / np.degrees
inline double rad(double x) { return x * pyn::DEG_TO_RAD; }      // math.radians

}  // namespace

Guidance::Guidance(GuidanceCfg c, FlightLawCfg lc) : cfg(std::move(c)), law_cfg(lc), law(lc) {}

void Guidance::begin_flight() {
    law = FlightLaw(law_cfg);
    tracker.reset();
    circle_follow.reset();
    circle_track.reset();
    sysid.reset();
    ff_zero();
    course_state.reset();
    hold.reset();
    circle_state.reset();
}

void Guidance::set_hover(const HoverGains& gains, const RateSticks& plant, Hold hold_mode) {
    hover = std::make_unique<HoverController>();
    hover->g = gains;
    hover->plant = plant;
    hover->hold = hold_mode;
    hover->reset(gains.hover_throttle);          // HoverController.__init__ ends in reset(g.hover_throttle)
}

V3 Guidance::attitude(const V3& eul, const std::optional<FcAtt>& fc) const {
    // The yaw is ALWAYS the ESKF's: the FC's is its own gyro-integrated heading since boot.
    // Betaflight: roll right +, pitch nose-DOWN + -> FRD
    if (cfg.att_source_fc && fc) return {rad(fc->roll_deg), -rad(fc->pitch_deg), eul[2]};
    return eul;
}

void Guidance::ff_zero() {
    ff_v = {0.0, 0.0};
    ff_a = {0.0, 0.0};
}

void Guidance::enter_takeoff(double thr, const V3& p, const V3& eul, const std::optional<FcAtt>& fc) {
    law.reset(thr);
    if (hover) {
        hover->reset(thr);
        hover->set_reference({p[0], p[1]}, attitude(eul, fc)[2]);
    }
}

void Guidance::hover_here(double thr, const V3& p, const V3& eul, const std::optional<FcAtt>& fc) {
    hover->reset(thr);
    hover->set_reference({p[0], p[1]}, attitude(eul, fc)[2]);
    ff_zero();
}

// The hover cascade's output as sticks for the FC's mode. ACRO: the rate sticks the cascade made.
// ANGLE: its attitude REFERENCE as tilt-angle sticks (Betaflight flies `level_limit` degrees at
// full deflection; stick forward = nose down = -pitch) and yaw stays a rate.
V3 Guidance::cascade_sticks(const V3& sticks, const V2& att_ref, const V3& w_cmd) const {
    if (!cfg.angle) return sticks;
    const double lim = rad(cfg.level_limit_deg);
    const double sr = std::max(-1.0, std::min(1.0, pyn::fdiv(att_ref[0], lim))) * cfg.stick_signs[0];
    const double sp = std::max(-1.0, std::min(1.0, pyn::fdiv(-att_ref[1], lim))) * cfg.stick_signs[1];
    const double sy = law.stick_for_rate(deg(w_cmd[2])) * cfg.stick_signs[2];
    return {sr, sp, sy};
}

// One `course` record: the tracker's tick, or (hold = 1) the tick it was lost on, repeated while
// the hold lasts so the log says where the course stood and that it stood.
Record Guidance::course_record(const TrackerOut& o, int hold_flag, const V3& rpy) const {
    Record r;
    r.topic = "course";
    const long crossing = o.has_rec ? o.rec.crossing : -1, lap = o.has_rec ? o.rec.lap : -1;
    const bool finished = o.has_rec && o.rec.finished;
    const double overshoot = o.has_rec ? o.rec.overshoot_m : 0.0;
    const std::string confidence = o.has_rec ? o.rec.confidence : "none";
    r.values = {Value(o.s), Value(o.closest), Value(o.v_cmd), Value(o.cross_track), Value(o.remaining),
                Value(o.x_d[0]), Value(o.x_d[1]), Value(o.x_d[2]), Value(o.a_cmd[0]), Value(o.a_cmd[1]), Value(o.a_cmd[2]),
                Value(o.thrust), Value(deg(o.rates[0])), Value(deg(o.rates[1])), Value(deg(o.rates[2])),
                Value(deg(o.att_des[0])), Value(deg(o.att_des[1])), Value(deg(o.yaw_ref)), Value(deg(rpy[0])),
                Value(deg(rpy[1])), Value(deg(rpy[2])), I(o.done ? 1 : 0), I(crossing), I(lap), I(finished ? 1 : 0),
                Value(overshoot), Value(confidence), Value(o.a_int[0]), Value(o.a_int[1]), Value(o.a_int[2]), I(hold_flag)};
    return r;
}

// The geometric tracker: body rates and specific thrust from the spline, through the same plant
// layer as the hover law (sticks by the FC's rate curve, throttle by the one-number thrust map).
TickOut Guidance::command_course(const TickIn& in) {
    TickOut out;
    const V3 rpy = attitude(in.eul, in.fc_att);
    if (cfg.fake_course_raise_s > 0 && in.now - in.t_phase > cfg.fake_course_raise_s)
        throw std::runtime_error("--fake-course-raise-s " + g(cfg.fake_course_raise_s) + ": the scripted failure");
    TrackerOut o = tracker->step(in.dt, in.p, in.v, rpy[0], rpy[1], rpy[2], in.w_body, true);
    course_state = o;
    if (o.yaw_gate && (!yaw_gate || *o.yaw_gate != *yaw_gate)) {
        const auto& labels = tracker->progress.label_of;
        out.events.emplace_back("yaw_gate", "the nose on gate " + labels[static_cast<size_t>(*o.yaw_gate)] + " (crossing " +
                                                std::to_string(*o.yaw_gate) + ") at s " + fixed(o.s, 1) + " m" +
                                                (yaw_gate ? "; gate " + labels[static_cast<size_t>(*yaw_gate)] + " lost or passed"
                                                          : std::string()));
        yaw_gate = o.yaw_gate;
    }
    if (o.yaw_target && (!yaw_target || *o.yaw_target != *yaw_target)) {
        out.events.emplace_back("yaw_gate", "the nose on gate " + *o.yaw_target + " at s " + fixed(o.s, 1) + " m (the plan)");
        yaw_target = o.yaw_target;
    }
    double thr = cfg.fc_throttle ? cfg.fc_throttle->throttle_for(o.thrust, in.u_hover, cfg.idle_throttle, cfg.max_throttle)
                                 : thrust_to_throttle(o.thrust, in.u_hover, cfg.idle_throttle, cfg.max_throttle, cfg.course_thrust_exp);
    if (in.thr != 0.0) thr = std::max(in.thr - cfg.thr_slew * in.dt, std::min(in.thr + cfg.thr_slew * in.dt, thr));
    out.thr = thr;
    // ANGLE: the tracker's attitude demand to the FC's own attitude loop, yaw as a rate
    out.sticks = cascade_sticks(hover->plant.sticks(o.rates), o.att_des, o.rates);
    out.records.push_back(course_record(o, 0, rpy));
    return out;
}

// the se3 law's throttle map forwards: the thrust a stick gives over the hover's
static double se3_thrust_ratio(const GuidanceCfg& cfg, double thrust_exp, double u, double u_hover) {
    return cfg.fc_throttle ? cfg.fc_throttle->thrust_ratio(u, u_hover) : std::pow(u / u_hover, thrust_exp);
}

// --course-law se3: the geometric controller on the timed table (traj/se3_tracker.hpp). Its tick goes
// out through the same plant layer and the same `course` record as the pq1 law's, so the sequencer, the
// logs and the reports read it unchanged; it counts no crossings (crossing -1).
TickOut Guidance::command_se3(const TickIn& in) {
    TickOut out;
    const V3 rpy = attitude(in.eul, in.fc_att);
    const Eigen::Matrix3d R = (!cfg.att_source_fc && in.q_est)
        ? Eigen::Quaterniond((*in.q_est)[0], (*in.q_est)[1], (*in.q_est)[2], (*in.q_est)[3]).normalized().toRotationMatrix()
        : (Eigen::AngleAxisd(rpy[2], Eigen::Vector3d::UnitZ()) * Eigen::AngleAxisd(rpy[1], Eigen::Vector3d::UnitY()) *
           Eigen::AngleAxisd(rpy[0], Eigen::Vector3d::UnitX()))
              .toRotationMatrix();
    const Eigen::Vector3d p(in.p[0], in.p[1], in.p[2]), v(in.v[0], in.v[1], in.v[2]);
    const traj::Se3Out o = se3->step(in.dt, p, v, R, in.u_hover);
    const traj::FlatState x = se3_ref->at(o.t_ref);
    auto s_at = [&](double t) {               // the table's arc length at t
        const auto& T = se3_ref->t;
        const size_t i = std::min<size_t>(std::upper_bound(T.begin(), T.end(), t) - T.begin(), T.size() - 1);
        return i == 0 ? se3_ref->s[0] : se3_ref->s[i - 1] + (t - T[i - 1]) / (T[i] - T[i - 1]) * (se3_ref->s[i] - se3_ref->s[i - 1]);
    };
    TrackerOut t{};
    for (int k = 0; k < 3; ++k) {
        t.rates[k] = o.w_des[k];
        t.x_d[k] = x.p[k];
        t.v_d[k] = x.v[k];
        t.a_d[k] = x.a[k];
        t.a_cmd[k] = o.a_fb[k];
        t.e_x[k] = o.e_x[k];
        t.a_int[k] = o.a_int[k];
    }
    t.thrust = o.c_cmd;
    t.att_des = {o.roll_des, o.pitch_des};
    t.yaw_ref = o.yaw_ref;
    t.s = s_at(o.t_ref);
    t.closest = s_at(o.t_proj);
    t.v_cmd = x.v.norm();
    t.cross_track = (p - se3_ref->at(o.t_proj).p).norm();
    t.remaining = se3_ref->s.back() - t.s;
    t.done = o.done;
    t.att_err_rad = o.att_err_rad;
    t.inverted = (R(2, 2) <= 0.0);
    course_state = t;
    // the thrust to the stick: through the FC's own throttle path where the dump gave one (--course-se3-throttle fc),
    // else the tracker's square map
    const double lo = cfg.fc_throttle ? cfg.idle_throttle : se3->g.idle, hi = cfg.fc_throttle ? cfg.max_throttle : se3->g.max_throttle;
    const double wanted = cfg.fc_throttle ? cfg.fc_throttle->throttle_for(o.c_cmd, in.u_hover, lo, hi) : o.throttle;
    double thr = wanted;
    const double se3_slew = cfg.course_se3_thr_slew > 0.0 ? cfg.course_se3_thr_slew : cfg.thr_slew;
    if (in.thr != 0.0) thr = std::max(in.thr - se3_slew * in.dt, std::min(in.thr + se3_slew * in.dt, thr));
    out.thr = thr;
    // the prediction runs on what was sent: where the range or the slew cut the throttle, the thrust of the one that went out
    if ((wanted <= lo || wanted >= hi || thr != wanted) && !se3->sent.empty() && in.u_hover > 0.0)
        se3->sent.back().c = G * se3_thrust_ratio(cfg, se3->g.thrust_exp, std::max(0.0, thr), in.u_hover);
    out.sticks = cascade_sticks(hover->plant.sticks(t.rates), t.att_des, t.rates);
    out.records.push_back(course_record(t, 0, rpy));
    return out;
}

std::pair<double, double> Guidance::enter_course_se3(std::unique_ptr<traj::RefTable> ref, const traj::Se3Gains& g, const V3& p,
                                                     double yaw, double u_hover) {
    se3_ref = std::move(ref);
    const double T = se3_ref->bridge_from(Eigen::Vector3d(p[0], p[1], p[2]), yaw);
    se3 = std::make_unique<traj::Se3Tracker>();
    se3->ref = se3_ref.get();
    se3->g = g;
    if (cfg.face_target_ne && !se3->g.face_target_ne)
        se3->g.face_target_ne = Eigen::Vector2d((*cfg.face_target_ne)[0], (*cfg.face_target_ne)[1]);
    se3->reset();
    // the throttle the hover law ended on (u_hover + alt_int) as the thrust this law's own map gives for it: the stick does not
    // step at the handover. enter_course's map is the pq1 law's, linear; this one's is not
    double a_z = 0.0;
    if (hover && g.ki.z() > 0.0 && std::isfinite(hover->alt_int) && u_hover > 0.0) {
        const double u = std::max(0.0, u_hover + hover->alt_int);
        se3->e_i.z() = std::clamp(G * (se3_thrust_ratio(cfg, g.thrust_exp, u, u_hover) - 1.0) / g.ki.z(), -g.sigma, g.sigma);
        a_z = -g.ki.z() * se3->e_i.z();
    }
    course_state.reset();
    hold.reset();
    return {T, a_z};
}

TickOut Guidance::command(const TickIn& in) {
    TickOut out;
    out.thr = in.thr;
    if (in.phase == "COURSE" && se3) return command_se3(in);
    if (in.phase == "COURSE" && tracker) {
        if (!hold) return command_course(in);
        // the hold: the hover law on the reference set at the loss, the yaw reference swept
        hover->yaw_ref = hold_yaw(in.now);
        ff_zero();
        out.records.push_back(course_record(hold->out, 1, attitude(in.eul, in.fc_att)));
    }
    if (!hover) {
        FlightLawOut c = law.step(in.dt, in.roll_deg, in.pitch_deg, in.z_ref_up, in.vz_ref, in.z_up, in.vz_up,
                                  in.phase != "LAND");
        out.thr = c.throttle;
        Record r;
        r.topic = "alt";
        const double alt0 = (in.alt0 && *in.alt0 != 0.0) ? *in.alt0 : 0.0;
        r.values = {Value(in.z_ref_up), Value(in.z_up), Value(in.vz_ref), Value(in.vz_up), Value(law.alt_i),
                    I(law.i_active ? 1 : 0), I(law.lifted ? 1 : 0), Value(c.u_min), Value(c.u_max), Value(out.thr),
                    Value(in.baro_alt_m ? *in.baro_alt_m - alt0 : pyn::NaN)};
        out.records.push_back(std::move(r));
        out.sticks = {c.sr, c.sp, 0.0};
        return out;
    }
    const V3 rpy = attitude(in.eul, in.fc_att);
    if (cfg.face_target_ne && !hold && in.phase != "CIRCLE") {
        const double dn = (*cfg.face_target_ne)[0] - in.p[0], de = (*cfg.face_target_ne)[1] - in.p[1];
        if (std::hypot(dn, de) >= 1.0) hover->yaw_ref = std::atan2(de, dn);
    }
    const std::array<double, 4>* q_ptr = (!cfg.att_source_fc && in.q_est) ? &(*in.q_est) : nullptr;
    HoverOut o = hover->step(in.dt, in.p, in.v, rpy[0], rpy[1], rpy[2], in.w_body, in.z_up, in.vz_up, in.z_ref_up, in.vz_ref,
                             ff_v, ff_a, std::nullopt, in.u_hover, q_ptr);
    out.thr = o.throttle;
    const bool circling = in.phase == "CIRCLE" && circle_state;
    Record r;
    r.topic = "hover";
    r.values = {Value(deg(o.w_cmd[0])), Value(deg(o.w_cmd[1])), Value(deg(o.w_cmd[2])), Value(deg(o.w_raw[0])),
                Value(deg(o.w_raw[1])), Value(deg(o.w_raw[2])), Value(deg(in.w_body[0])), Value(deg(in.w_body[1])),
                Value(deg(in.w_body[2])), Value(deg(o.att_ref[0])), Value(deg(o.att_ref[1])), Value(deg(hover->yaw_ref)),
                Value(deg(rpy[0])), Value(deg(rpy[1])), Value(deg(rpy[2])), Value(o.a_ne[0]), Value(o.a_ne[1]),
                Value(o.pos_err[0]), Value(o.pos_err[1]), Value(o.alt_int), Value(deg(o.tilt)), Value(hover->p_ref[0]),
                Value(hover->p_ref[1]), Value(ff_v[0]), Value(ff_v[1]), Value(circling ? circle_state->cross_track : 0.0),
                Value(circling ? circle_state->progress : 0.0)};
    out.records.push_back(std::move(r));
    out.sticks = cascade_sticks(o.sticks, o.att_ref, o.w_cmd);
    return out;
}

std::pair<bool, double> Guidance::enter_course(std::unique_ptr<GeometricTracker> trk, const V3& p, const V3& eul,
                                               const std::optional<FcAtt>& fc, double u_hover) {
    tracker = std::move(trk);
    tracker->reset(p, attitude(eul, fc)[2], 0.0);
    bool seeded = false;
    double a_z = 0.0;
    if (cfg.course_ki_xy > 0 || cfg.course_ki_z > 0) {
        // the hover law has just spent TAKEOFF and HOVER finding the airframe's trim: its pos_int
        // (m/s^2, world NE) and alt_int (throttle) are the biases the course would otherwise
        // re-learn. alt_int through the thrust map; NED: a throttle surplus is an UP demand
        a_z = -hover->alt_int * G / std::max(u_hover, 1e-3);
        const bool ne_ok = std::isfinite(hover->pos_int[0]) && std::isfinite(hover->pos_int[1]);
        tracker->seed_integral(ne_ok ? std::optional<V2>(hover->pos_int) : std::nullopt,
                               std::isfinite(a_z) ? std::optional<double>(a_z) : std::nullopt);
        seeded = true;
    }
    course_state.reset();
    yaw_gate.reset();
    yaw_target.reset();
    hold.reset();
    return {seeded, a_z};
}

// The track is lost in COURSE: the hover law takes over where the estimate is, at the height it
// is, with the trim the course had learned; the tracker is left where it was.
Event Guidance::enter_hold(double now, const V3& p, double z_up, const V3& eul, const std::optional<FcAtt>& fc,
                           double lost, double sig_h, double thr, double u_hover) {
    const TrackerOut& st = *course_state;
    const double yaw = attitude(eul, fc)[2];
    hover->reset(thr);
    hover->set_reference({p[0], p[1]}, yaw);
    ff_zero();
    // the course law's integral is the airframe's trim (enter_course seeded it the other way)
    hover->pos_int = {tracker->a_int[0], tracker->a_int[1]};
    hover->alt_int = -tracker->a_int[2] * std::max(u_hover, 1e-3) / G;
    // sweep first toward where the course wanted the nose
    const double sign = pyn::wrap_pi(st.yaw_ref - yaw) >= 0.0 ? 1.0 : -1.0;
    HoldState h;
    h.t0 = now;
    h.s = st.s;
    h.yaw0 = yaw;
    h.dir = sign;
    h.out = st;
    hold = std::move(h);
    return {"course_hold",
            "map fixes lost for " + fixed(lost, 1) + " s (sigma_h " + fixed(sig_h, 1) + " m) at s " + fixed(st.s, 1) +
                " m: holding N " + fixed(p[0], 2) + " E " + fixed(p[1], 2) + " z_up " + fixed(z_up, 2) + " m, sweeping +-" +
                g(cfg.course_lost_yaw_span_deg) + " deg about yaw " + fixed(deg(yaw), 0) + " deg at " +
                g(cfg.course_lost_yaw_dps) + " deg/s (" + (sign > 0 ? "right" : "left") + " first); resume on " +
                std::to_string(cfg.course_lost_resume_k) + " ranged fixes within 1 s, land after " +
                g(cfg.course_lost_max_s) + " s"};
}

// The yaw reference of the hold: a triangle wave of +-span about the heading at the loss, rate
// deg/s, starting toward `dir`; wrapped for the hover law.
double Guidance::hold_yaw(double now) const {
    const HoldState& h = *hold;
    const double span = rad(cfg.course_lost_yaw_span_deg), rate = rad(cfg.course_lost_yaw_dps);
    if (span <= 0.0) return h.yaw0;
    const double x = pyn::mod(rate * (now - h.t0) + span, 4.0 * span);          // 0 .. 4 span, starts at `span`
    const double tri = x <= 2.0 * span ? x - span : 3.0 * span - x;              // -span .. +span, rising through 0 first
    return pyn::wrap_pi(h.yaw0 + h.dir * tri);
}

// Ranged fixes are back: re-engage the tracker, bumpless, at the arc length it left.
Event Guidance::leave_hold(double now, const V3& p, const V3& eul, const std::optional<FcAtt>& fc, long n_fixes) {
    const HoldState h = *hold;
    const double yaw = attitude(eul, fc)[2];
    tracker->reset(p, yaw, h.s);
    ff_zero();
    hold.reset();
    return {"course_resume", std::to_string(n_fixes) + " ranged fixes within 1 s after " + fixed(now - h.t0, 1) +
                                 " s of hold: the course resumes at s " + fixed(h.s, 1) + " m from N " + fixed(p[0], 2) +
                                 " E " + fixed(p[1], 2) + ", yaw " + fixed(deg(yaw), 0) + " deg"};
}

// An accepted ranged fix (_poll_map): the course's yaw handoff watches them, the hold counts
// them, and the crossing counter takes the sighting.
void Guidance::note_fix(const std::string& label, std::optional<double> range_m, double now) {
    if (!tracker) return;
    tracker->note_fix(label);
    if (hold) hold->fix_t.push_back(now);
    if (tracker->has_progress && range_m) tracker->note_sighting(label, range_m);
}

std::pair<bool, double> Guidance::circle_step(double dt, const V3& p, const V3& v, double in_phase) {
    CircleSample r;
    double duration;
    if (circle_follow) {
        r = circle_follow->update(dt, {p[0], p[1]}, {v[0], v[1]});
        duration = circle_follow->duration;
    } else {
        r = circle_track->at(in_phase);
        const double d[2] = {p[0] - circle_track->centre[0], p[1] - circle_track->centre[1]};
        r.cross_track = pyn::norm2(d) - circle_track->R;
        duration = circle_track->duration;
    }
    circle_state = r;
    hover->set_reference(r.p_ref, r.yaw_ref);
    ff_v = r.v_ref;
    ff_a = r.a_ff;
    return {r.done, duration};
}

Guidance::SysidOut Guidance::sysid_step(double in_phase) {
    auto [p_ref, segment, out, done] = sysid->at(in_phase);
    hover->set_reference(p_ref, sysid->yaw0);
    ff_zero();
    return SysidOut{segment, sysid->n_segments, done, out, p_ref, sysid->duration};
}

}  // namespace ctl
