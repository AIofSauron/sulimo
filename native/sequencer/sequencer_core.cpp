// sequencer_core.cpp -- see sequencer_core.hpp. onboard/start_sequence.py's StartSequence, the
// sequencer's part of it, statement for statement; each function names the method it restates.
#include "sequencer_core.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "../control/pynum.hpp"
#include "pyfmt.hpp"

namespace seq {

namespace pyn = ctl::pyn;
using pyfmt::fixed;
using pyfmt::g;

const char* const ENGAGED[] = {"RAMP", "TAKEOFF", "HOVER", "CIRCLE", "SYSID", "GATE_HOLD", "COURSE", "LAND", "SETTLE", nullptr};
const char* const AIRBORNE[] = {"TAKEOFF", "HOVER", "CIRCLE", "SYSID", "GATE_HOLD", "COURSE", "LAND", nullptr};
const char* const STREAMING[] = {"WAIT_ARM", "WATCH", "ARMED_IDLE", "RAMP", "TAKEOFF", "HOVER", "CIRCLE", "SYSID",
                                 "GATE_HOLD", "COURSE", "LAND", "SETTLE", "WAIT_DISARM", "HANDBACK", nullptr};

namespace {

const char* const FLIGHT[] = {"TAKEOFF", "HOVER", "CIRCLE", "SYSID", "GATE_HOLD", "COURSE", nullptr};
const char* const PRE_COURSE[] = {"TAKEOFF", "HOVER", "CIRCLE", "SYSID", nullptr};

// `x or now` on an optional time: None and 0.0 are both false
double or_now(const std::optional<double>& t, double now) { return (t && *t != 0.0) ? *t : now; }
bool truthy(const std::optional<double>& t) { return t && *t != 0.0; }

// np.round(p, 1).tolist() as text: rint(x * 10) / 10 per element, then the list's repr
std::string round_list(const V3& p, int digits, size_t n = 3) {
    double scale = digits == 1 ? 10.0 : 100.0;
    std::vector<double> out;
    for (size_t k = 0; k < n; ++k) out.push_back(std::nearbyint(p[k] * scale) / scale);
    return pyfmt::repr_list(out);
}

bool all_finite(const V3& a) { return std::isfinite(a[0]) && std::isfinite(a[1]) && std::isfinite(a[2]); }

std::string join(const std::vector<std::string>& v, const char* sep) {
    std::string out;
    for (size_t k = 0; k < v.size(); ++k) out += (k ? sep : "") + v[k];
    return out;
}

}  // namespace

bool in_set(const std::string& phase, const char* const* set) {
    for (; *set != nullptr; ++set)
        if (phase == *set) return true;
    return false;
}

const std::string& Config::txt(const char* key) const {
    auto it = text.find(key);
    if (it == text.end()) throw std::runtime_error(std::string("sequencer config: no text for ") + key);
    return it->second;
}

SequencerCore::SequencerCore(Config c, Host* host) : cfg(std::move(c)), h_(host) {
    t_phase = h_->mono();
    reset_flight();
}

// StartSequence._reset_flight, the sequencer's fields
void SequencerCore::reset_flight() {
    killed = engaged = handback = false;
    land_reason.reset();
    end_reason.reset();
    thr = 0.0;
    warned.clear();
    error_t.clear();
    set_control_errors = 0;
    telemetry_stale = false;
    telemetry_stalls = telemetry_stale_ticks = 0;
    alt0.reset();
    ramp_hold = 0.0;
    v_over_since.reset();
    tilt_over_since.reset();
    att_err_over_since.reset();
    inverted_since.reset();
    land_inv_recovering = false;
    u_hover = cfg.hover_throttle;
    v_bat_f.reset();
    v_bat_t.reset();
    loaded_t.reset();
    z_ref_up = 0.0;
    step_i = -1;
    step_t.reset();
    hover_vz = 0.0;
    t_flying.reset();
    t_armed.reset();
    t_disarmed.reset();
    touch_t.reset();
    lowthr_t.reset();
    still_t.reset();
    engage_t.reset();
    override_seen_off = false;
    loop_n = 0;
    circle_done = sysid_done = gate_done = false;
    sysid_seg = -1;
    t_gate_hold.reset();
    t_gate_rehover.reset();
}

// ------------------------------------------------------------------ the phase machine ---
void SequencerCore::set_phase(const std::string& ph, const std::string& reason) {
    if (ph == phase) return;
    phase = ph;
    t_phase = h_->mono();
    h_->phase_changed(ph);                      // _guard_sync; after the event, the state file
    h_->event("phase", ph + (reason.empty() ? "" : "  (" + reason + ")"));
}

void SequencerCore::warn_once(const std::string& key, const std::string& msg) {
    if (warned.insert(key).second) h_->event("warn", msg);
}

// a rate-limited ERROR: the first one at once, then at most one per period_s per key, with how many
// were swallowed. An error that must not stop the flight is reported this way, over and over
void SequencerCore::error_rate(const std::string& key, const std::string& msg, double now, double period_s) {
    auto it = error_t.find(key);
    if (it != error_t.end() && now - it->second.first < period_s) {
        ++it->second.second;
        return;
    }
    long swallowed = it == error_t.end() ? 0 : it->second.second;
    error_t[key] = {now, 0};
    h_->event("ERROR", msg + (swallowed > 0 ? "  (+" + std::to_string(swallowed) + " more since the last report)" : ""));
}

void SequencerCore::kill(const std::string& reason) {
    if (killed) return;
    killed = true;
    thr = 0.0;
    h_->event("KILL", reason);
    if (in_set(phase, STREAMING)) {
        h_->set_control(0.0, 0.0, 0.0, 0.0);    // an exception there is swallowed, as the Python's
        set_phase("WAIT_DISARM", reason);
    }
}

void SequencerCore::request_land(const std::string& reason) {
    if (in_set(phase, FLIGHT) && !land_reason) {
        if (cfg.course_allow_inverted && phase == "COURSE") {
            std::optional<std::pair<double, double>> att = h_->attitude();
            std::optional<CourseState> st = h_->course_state();
            land_inv_recovering = (att && std::max(std::fabs(att->first), std::fabs(att->second)) > cfg.max_tilt_deg) ||
                                  (st && st->inverted);
        }
        if (phase == "COURSE" && h_->has_hover()) {
            // descend where the estimate is now, not back at the hover point the cascade
            // still holds as its reference
            Pose ps = h_->pose();
            h_->hover_here(ps.p, ps.eul);
        }
        land_reason = reason;
        set_phase("LAND", reason);
    }
}

void SequencerCore::cut(const std::string& reason) { set_phase("SETTLE", reason); }

void SequencerCore::banner(const std::string& kind, const std::vector<std::string>& lines) {
    const std::string bar(96, '#');
    h_->event(kind, bar);
    for (const std::string& ln : lines) {
        // upper-case but for what is in `backticks`: a command to type, kept as it must be typed
        std::string out = "#####  ";
        bool keep = false;
        for (char c : ln) {
            if (c == '`') {
                keep = !keep;
                continue;
            }
            out.push_back(keep ? c : static_cast<char>(std::toupper(static_cast<unsigned char>(c))));
        }
        h_->event(kind, out);
    }
    h_->event(kind, bar);
}

// ---------------------------------------------------------------------- the references ---
double SequencerCore::hover_throttle_now(double now) {
    if (cfg.hover_v_ref <= 0.0) return cfg.hover_throttle;
    bool airborne = (in_set(phase, FLIGHT) || phase == "LAND") && !cfg.dry_run;
    if (airborne && !loaded_t && thr >= cfg.liftoff_throttle) loaded_t = now;
    std::optional<Battery> bat = h_->battery();
    if (bat && bat->voltage_v != 0.0 && !(v_bat_t && bat->t == *v_bat_t) && loaded_t && bat->t > *loaded_t + 1.0) {
        double v = bat->voltage_v;
        double dt = truthy(v_bat_t) ? bat->t - *v_bat_t : 0.0;
        v_bat_f = !v_bat_f ? v : *v_bat_f + (v - *v_bat_f) * std::min(1.0, dt / cfg.hover_v_tau_s);
        v_bat_t = bat->t;
    }
    // hover_controller.hover_throttle_at(v_bat_f, hover_throttle, hover_v_ref, hover_v_exp)
    if (!v_bat_f || !(*v_bat_f > 0.0)) return cfg.hover_throttle;
    double u = cfg.hover_throttle;
    return pyn::clamp(u * pyn::pow(pyn::fdiv(cfg.hover_v_ref, *v_bat_f), cfg.hover_v_exp), 0.8 * u, 1.25 * u);
}

double SequencerCore::vz_ref() const {
    if (phase == "TAKEOFF" && z_ref_up < cfg.hover_alt) return cfg.climb_mps;
    if (phase == "HOVER") return hover_vz;
    return phase == "LAND" ? -cfg.descent_mps : 0.0;
}

double SequencerCore::hover_ref(double now, double dt) {
    const std::vector<double>& steps = cfg.hover_alt_steps;
    if (steps.empty()) {
        hover_vz = 0.0;
        return cfg.hover_alt;
    }
    auto step_at = [&steps](long i) {
        long n = static_cast<long>(steps.size());
        return steps[static_cast<size_t>(((i % n) + n) % n)];
    };
    double tgt = step_i < 0 ? cfg.hover_alt : step_at(step_i);
    double z = z_ref_up;
    if (z < tgt - 1e-9) {
        z = std::min(tgt, z + cfg.climb_mps * dt);
        hover_vz = cfg.climb_mps;
    } else if (z > tgt + 1e-9) {
        z = std::max(tgt, z - cfg.descent_mps * dt);
        hover_vz = -cfg.descent_mps;
    } else {
        hover_vz = 0.0;
    }
    if (std::fabs(z - tgt) < 1e-9) {
        if (!step_t) {
            step_t = now;
        } else if (now - *step_t >= cfg.hover_step_s) {
            ++step_i;
            step_t.reset();
            double nxt = step_at(step_i);
            h_->event("hover_step", fixed(tgt, 2) + " -> " + fixed(nxt, 2) + " m, " + (nxt > tgt ? "climb" : "descent") +
                                        " " + std::to_string(step_i + 1) + " of the profile " + cfg.txt("hover_alt_steps") +
                                        " at " + g(nxt > tgt ? cfg.climb_mps : cfg.descent_mps) + " m/s");
        }
    }
    return z;
}

double SequencerCore::v_cap() const {
    double cap = cfg.v_cap;
    if (cfg.law == "course") cap = std::max(cap, cfg.v_cap_factor * cfg.course_cruise);
    return cap;
}

// (tilt, -, s held) when the FC's tilt has been over max_tilt_deg for max_tilt_persist_s (one sample with 0, every
// flight's); no reading leaves the timer as it is. StartSequence.tilt_exceeded.
std::optional<SequencerCore::Over> SequencerCore::tilt_exceeded(const std::optional<double>& tilt, double now, bool stale) {
    if (stale) {                                 // 2026-11-18: never judged on a stale attitude; the persistence starts over
        tilt_over_since.reset();
        return std::nullopt;
    }
    if (!tilt) return std::nullopt;
    if (!(*tilt > cfg.max_tilt_deg)) {           // a NaN never kills, as before
        tilt_over_since.reset();
        return std::nullopt;
    }
    if (!tilt_over_since) tilt_over_since = now;
    double held = now - *tilt_over_since;
    if (held < cfg.max_tilt_persist_s) return std::nullopt;
    return Over{*tilt, cfg.max_tilt_deg, held};
}

std::optional<SequencerCore::Over> SequencerCore::v_cap_exceeded(double speed, double now) {
    double cap = v_cap();
    if (speed <= cap) {
        v_over_since.reset();
        return std::nullopt;
    }
    if (!v_over_since) v_over_since = now;
    double held = now - *v_over_since;
    if (held < cfg.v_cap_s) return std::nullopt;
    return Over{speed, cap, held};
}

// StartSequence._fence_dry
void SequencerCore::fence_dry(const V3& p, double z_up, double now) {
    if (!in_set(phase, FLIGHT)) {
        fence_dry_out.reset();
        has_fence_dry = true;
        return;
    }
    std::optional<std::string> out;
    if (z_up > cfg.fence_up) {
        out = "above the ceiling: z_up " + fixed(z_up, 2) + " m > fence_up " + g(cfg.fence_up);
    } else if (cfg.law == "hover" && (std::fabs(p[0]) > cfg.fence_xy || std::fabs(p[1]) > cfg.fence_xy)) {
        out = "outside the fence: p " + round_list(p, 1) + " (fence_xy " + g(cfg.fence_xy) + " m)";
    } else if (cfg.law == "course" && cfg.fence_box) {
        const auto& b = *cfg.fence_box;
        if (!(b[0] <= p[0] && p[0] <= b[1] && b[2] <= p[1] && p[1] <= b[3]))
            out = "outside the fence box (N " + fixed(b[0], 1) + ".." + fixed(b[1], 1) + ", E " + fixed(b[2], 1) + ".." +
                  fixed(b[3], 1) + "): p " + round_list(p, 1);
    }
    bool was = has_fence_dry && fence_dry_out && !fence_dry_out->empty();
    bool is = out && !out->empty();
    if ((is && !was) || (was && !is)) {
        // where the estimate says the drone is relative to the latched gate (the opening
        // centre, world NED): what a tape measure on the floor can be held against
        std::string gate;
        FusionState fu = h_->fusion(now);
        if (fu.has_anchor && fu.anchor_latched) {
            V3 d{fu.anchor_p_L[0] - p[0], fu.anchor_p_L[1] - p[1], fu.anchor_p_L[2] - p[2]};
            gate = "; the gate " + fixed(pyn::norm3(d.data()), 2) + " m away: " + pyfmt::fixed_plus(d[0], 2) +
                   " m ahead (N), " + pyfmt::fixed_plus(d[1], 2) + " m right (E), " + pyfmt::fixed_plus(-d[2], 2) + " m up";
        }
        if (is) h_->event("fence", "DRY RUN, would have landed: " + *out + gate);
        else h_->event("fence", "back inside: p " + round_list(p, 2) + ", z_up " + fixed(z_up, 2) + " m" + gate);
    }
    fence_dry_out = out;
    has_fence_dry = true;
}

// ------------------------------------------------------------------- the control tick ---
SequencerCore::Tick SequencerCore::tick(double now, double dt) {
    const Config& a = cfg;
    const double in_phase = now - t_phase;
    const bool dry = a.dry_run;

    // ---- inputs ---------------------------------------------------------------------------
    std::optional<bool> armed = h_->armed();
    std::optional<bool> ov = h_->override_on();
    std::optional<std::pair<double, double>> att = h_->attitude();
    double roll_deg = att ? att->first : 0.0;
    double pitch_deg = att ? att->second : 0.0;
    std::optional<double> tilt;
    if (att) tilt = std::max(std::fabs(roll_deg), std::fabs(pitch_deg));
    std::optional<double> att_age = h_->att_age(now);
    // telemetry stale: the FC's attitude or the IMU older than stall_s while flying (not a dry run)
    std::optional<double> imu_age = h_->imu_age(now);
    const bool att_stale = att_age && *att_age > a.stall_s;
    const bool imu_stale = imu_age && *imu_age > a.stall_s;
    const bool tele_stale = in_set(phase, AIRBORNE) && !dry && (att_stale || imu_stale);
    Pose ps = h_->pose();
    const V3 &p = ps.p, &v = ps.v, &eul = ps.eul;
    const double sig_p = ps.sig_p;
    std::pair<double, double> zz = h_->z_up();
    double z_up = zz.first, vz_up = zz.second;
    h_->poll_gate(now);
    std::optional<Battery> bat = h_->battery();
    bool bat_low = bat && bat->voltage_v != 0.0 && cells != 0 && bat->voltage_v / static_cast<double>(cells) < a.min_cell_v;
    // the pad ZUPT: armed with the motors running, in ARMED_IDLE or RAMP, and the FC's throttle
    // under the liftoff value, so nothing can be flying it
    std::optional<double> fc_thr = h_->fc_throttle();
    h_->set_on_pad((phase == "ARMED_IDLE" || phase == "RAMP") && armed && *armed && !dry && fc_thr &&
                   *fc_thr < a.liftoff_throttle + 0.02);

    // ---- keyboard (foreground bench runs only) ---------------------------------------------
    std::optional<std::string> k = h_->key();
    if (k && (*k == "k" || *k == "K" || *k == " ")) kill("operator kill key");
    else if (k && (*k == "l" || *k == "L")) request_land("operator land key");

    // ---- session and pilot -----------------------------------------------------------------
    {
        // 2026-11-18 (owner): a serial or MSP error never ends a flight. The link reconnects and
        // keeps polling (fc_link); here it is a loud, rate-limited ERROR for as long as it lasts
        std::optional<std::string> err = h_->poller_error();
        if (err && phase != "WAIT_CLOSE")
            error_rate("poller_error", "serial link error (reconnecting, flying on): " + *err, now, ERROR_PERIOD_S);
    }
    if (armed && *armed && !t_armed) t_armed = now;
    if (h_->stop_requested() && (phase == "WAIT_ARM" || phase == "WATCH" || phase == "ARMED_IDLE" || phase == "RAMP" ||
                                 phase == "WAIT_DISARM" || phase == "HANDBACK")) {
        end_reason = "stop requested";
        thr = 0.0;
        t_disarmed = now;
        set_phase("WAIT_CLOSE", "stop requested");
    } else if (h_->stop_requested()) {
        request_land("stop requested");
    }
    if ((in_set(phase, ENGAGED) || phase == "ARMED_IDLE" || phase == "WAIT_DISARM" || phase == "HANDBACK") && armed &&
        !*armed && !a.bench) {
        if (!end_reason || end_reason->empty()) end_reason = "pilot disarmed in " + phase;
        thr = 0.0;
        t_disarmed = now;
        set_phase("WAIT_CLOSE", "pilot disarmed");
    }
    if ((in_set(phase, ENGAGED) || phase == "WAIT_DISARM") && engaged && !a.no_override_check && ov && !*ov) {
        handback = true;
        h_->event("handback", "override switch off in " + phase + ": the pilot has the sticks");
        set_phase("HANDBACK", "override off: the pilot has the sticks; the stream keeps a gentle "
                              "descent ready in case override comes back on");
    }

    // ---- watchdogs while engaged ---------------------------------------------------------------
    if (in_set(phase, AIRBORNE)) {
        if (a.fc_mode == "angle" && !dry && ov && *ov) {
            std::optional<std::vector<std::string>> mnow = h_->modes_active();
            if (mnow && std::find(mnow->begin(), mnow->end(), "ANGLE") == mnow->end())
                request_land("ANGLE mode lost (modes " + pyfmt::repr_list(*mnow) + ")");
        }
        // each judged while its own source is fresh: the tilt on the FC's attitude, the pose below on the IMU
        if (a.course_allow_inverted && phase == "COURSE") {
            tilt_over_since.reset();
            land_inv_recovering = false;
            std::optional<CourseState> st_fg = h_->course_state();
            if (st_fg && st_fg->att_err_deg > a.course_max_att_err_deg) {
                if (!att_err_over_since) att_err_over_since = now;
                if (now - *att_err_over_since >= a.course_att_err_persist_s)
                    kill("SO(3) attitude error " + fixed(st_fg->att_err_deg, 0) + " deg > " +
                         fixed(a.course_max_att_err_deg, 0) + " deg for " + fixed(now - *att_err_over_since, 2) + " s");
            } else {
                att_err_over_since.reset();
            }
            if (st_fg && st_fg->inverted) {
                if (!inverted_since) inverted_since = now;
                if (now - *inverted_since >= a.course_max_inv_s)
                    kill("sustained inversion for " + fixed(now - *inverted_since, 2) + " s > " +
                         fixed(a.course_max_inv_s, 2) + " s");
            } else {
                inverted_since.reset();
            }
        } else {
            att_err_over_since.reset();
            inverted_since.reset();
            // If LAND was entered while inverted from COURSE, allow a brief SO(3) upright recovery window
            // before strict max_tilt_deg fires; clear immediately once upright or past land_inv_recover_s.
            if (phase != "LAND") {
                land_inv_recovering = false;
            } else if (land_inv_recovering && ((tilt && !att_stale && *tilt <= a.max_tilt_deg) || in_phase >= a.land_inv_recover_s)) {
                land_inv_recovering = false;
            }
            if (!land_inv_recovering) {
                if (std::optional<Over> o = tilt_exceeded(tilt, now, att_stale))
                    kill("tilt " + fixed(o->speed, 0) + " deg > " + a.txt("max_tilt_deg") +
                         (a.max_tilt_persist_s > 0.0 ? " for " + fixed(o->held, 2) + " s" : std::string()));
            }
        }
        if (t_flying && now - *t_flying > a.max_flight_s) request_land("max flight time " + fixed(a.max_flight_s, 0) + " s");
        if ((a.law == "hover" || a.law == "course") && !(all_finite(p) && all_finite(v))) {
            kill("estimate is NaN");
        } else if (dry) {
            fence_dry(p, z_up, now);
        } else if (!imu_stale) {                    // the fence, ceiling, cap and corridor judge a pose that is not frozen
            if (z_up > a.fence_up)
                request_land("above the ceiling: z_up " + fixed(z_up, 2) + " m > --fence-up " + a.txt("fence_up"));
            if (a.ceiling_margin_m > 0 && z_up > z_ref_up + a.ceiling_margin_m && phase != "LAND")
                request_land(fixed(z_up - z_ref_up, 2) + " m above the reference (> --ceiling-margin-m " +
                             a.txt("ceiling_margin_m") + ")");
            if (a.law == "hover") {
                std::optional<Over> over = v_cap_exceeded(pyn::norm3(v.data()), now);
                if (over)
                    kill("estimated speed " + fixed(over->speed, 1) + " m/s > cap " + fixed(over->cap, 1) + " for " +
                         fixed(over->held, 2) + " s");
                if (std::fabs(p[0]) > a.fence_xy || std::fabs(p[1]) > a.fence_xy)
                    request_land("outside the fence: p " + round_list(p, 1));
                if (a.sigma_p_max > 0 && sig_p > a.sigma_p_max) request_land("position 1-sigma " + fixed(sig_p, 1) + " m");
            } else if (a.law == "course") {
                std::optional<CourseState> st;
                if (phase == "COURSE") st = h_->course_state();
                std::optional<Over> over = v_cap_exceeded(pyn::norm3(v.data()), now);
                if (over)
                    request_land("estimated speed " + fixed(over->speed, 1) + " m/s > cap " + fixed(over->cap, 1) +
                                 " for " + fixed(over->held, 2) + " s");
                if (!a.fence_box) throw std::runtime_error("sequencer: --law course without a fence box");
                const auto& b = *a.fence_box;
                if (!(b[0] <= p[0] && p[0] <= b[1] && b[2] <= p[1] && p[1] <= b[3]))
                    request_land("outside the fence box (N " + fixed(b[0], 1) + ".." + fixed(b[1], 1) + ", E " +
                                 fixed(b[2], 1) + ".." + fixed(b[3], 1) + "): p " + round_list(p, 1));
                if (a.sigma_p_max > 0 && sig_p > a.sigma_p_max) request_land("position 1-sigma " + fixed(sig_p, 1) + " m");
                // not while holding on a lost track: the tracker is not stepped
                if (st && !h_->hold_state() && st->cross_track > a.course_corridor_m)
                    request_land(fixed(st->cross_track, 1) + " m off the path (> --course-corridor-m " +
                                 a.txt("course_corridor_m") + ")");
            }
        }
    }

    // the hover throttle at the battery's voltage, for every law that flies this tick
    u_hover = hover_throttle_now(now);

    // ---- stale telemetry (owner 2026-11-18) ------------------------------------------------------
    if (tele_stale && !telemetry_stale) {
        telemetry_stale = true;
        telemetry_stale_t0 = now;
        ++telemetry_stalls;
    } else if (!tele_stale && telemetry_stale) {
        telemetry_stale = false;
        h_->event("info", "telemetry back after " + fixed(now - telemetry_stale_t0, 2) + " s (stall " +
                              std::to_string(telemetry_stalls) + "): the " + phase + " law resumes");
    }

    // ---- phase logic ---------------------------------------------------------------------------
    bool controlled = false;
    if (tele_stale) {
        // no law flies on a frozen estimate: level sticks at the hover throttle (the FC's own ANGLE mode
        // levels it), never a land, a kill or ARM low. The phase clock goes on; the references wait.
        ++telemetry_stale_ticks;
        thr = u_hover;
        error_rate("telemetry_stale",
                   "FC telemetry stale in " + phase + " (attitude " + (att_age ? fixed(*att_age, 2) : std::string("-")) + " s, imu " +
                       (imu_age ? fixed(*imu_age, 2) : std::string("-")) + " s > --stall-s " + g(a.stall_s) +
                       "): holding level at the hover throttle " + fixed(u_hover, 3) + "; stall " + std::to_string(telemetry_stalls) +
                       ", " + std::to_string(telemetry_stale_ticks) + " ticks",
                   now, ERROR_PERIOD_S);
    } else if (phase == "WAIT_ARM") {
        thr = 0.0;
        std::optional<std::pair<double, double>> mot = h_->motion(0.5);
        if (a.watch > 0) {
            t_armed = now;
            alt0 = h_->alt_now();
            h_->baro_reset();
            h_->open_run("watch");
            h_->event("engage", "watch: the whole stack for " + g(a.watch) +
                                    " s without the pilot (FC disarmed, ARM never sent, throttle idle, no flight law)");
            set_phase("WATCH", "no pilot, no arm: " + g(a.watch) + " s");
            h_->start_gate(now);
        } else if (a.bench) {
            t_armed = now;
            alt0 = h_->alt_now();
            h_->baro_reset();
            h_->open_run("bench");
            engaged = true;
            h_->event("engage", "bench: engaged without the pilot (FC disarmed, throttle at idle, ARM never sent)");
            set_phase("RAMP", "bench: engaged without the pilot");
            if (a.gate_source != "none") h_->start_gate(now);
        } else if (armed && *armed) {
            alt0 = h_->alt_now();
            h_->baro_reset();
            override_seen_off = ov && !*ov;
            h_->open_run("auto");
            set_phase("ARMED_IDLE", std::string("armed by the pilot; the override switch engages") +
                                        (override_seen_off ? "" : " (flip it off, then on)") +
                                        (dry ? "" : "; the ESKF's ZUPT runs on the pad until TAKEOFF"));
        } else {
            if (mot && (mot->first > a.moved_dps || mot->second > a.moved_mps2))
                warn_once("moved_before_arm", "moved before the arm (|w| " + fixed(mot->first, 1) + " deg/s, |a|-g " +
                                                  fixed(mot->second, 2) + " m/s2); staying in WAIT_ARM");
            if ((tilt && *tilt > a.level_tol_deg) || bat_low) {
                h_->event("info", "tilted or battery low before the arm: back to PREFLIGHT");
                return Tick::PREFLIGHT;
            }
            if (auto r = h_->gsc_status(); r && !r->first) {
                h_->event("info", "GSC has ended before the arm: back to PREFLIGHT");
                return Tick::PREFLIGHT;
            }
        }
    } else if (phase == "ARMED_IDLE") {
        thr = a.idle_throttle;
        if (ov && !*ov) {
            override_seen_off = true;
            engage_t.reset();
        } else if (ov && *ov && override_seen_off) {
            engage_t = or_now(engage_t, now);
            double held = now - *engage_t;
            std::pair<bool, std::string> echo = h_->rc_echo();
            bool pad = std::fabs(z_up) < a.pad_tol_m;
            bool level = tilt && *tilt <= a.level_tol_deg;
            std::vector<std::string> modes_now = h_->modes_active().value_or(std::vector<std::string>{});
            bool angle_ok = a.fc_mode != "angle" || std::find(modes_now.begin(), modes_now.end(), "ANGLE") != modes_now.end();
            if (held >= a.engage_hold_s && echo.first && pad && level && angle_ok && !bat_low) {
                engaged = true;
                alt0 = h_->alt_now();
                h_->baro_reset();
                h_->event("engage", "override on for " + fixed(held, 2) + " s; " + echo.second + "; z_up " + fixed(z_up, 2) + " m");
                set_phase("RAMP", "engaged by the pilot's override switch");
                if (a.gate_source != "none") h_->start_gate(now);       // the gate into the ESKF from the pad
            } else if (held >= a.engage_hold_s + 1.0) {
                std::vector<std::string> why;
                if (!echo.first) why.push_back(echo.second);
                if (!pad) why.push_back("z_up " + fixed(z_up, 2) + " m, not on the pad");
                if (!level) why.push_back("tilt " + (tilt ? pyfmt::repr(*tilt) : std::string("None")));
                if (bat_low) why.push_back("battery low");
                if (!angle_ok) why.push_back("ANGLE not active (modes " + pyfmt::repr_list(modes_now) + ")");
                h_->event("FAIL", "not engaging: " + join(why, "; ") + ". Flip override off and on to retry");
                override_seen_off = false;
                engage_t.reset();
            }
        }
    } else if (phase == "RAMP") {
        // --camera-pitch pad: the ramp waits at idle, the drone still on the pad, until the pitch
        // is measured; on the map (gate 1) or the single gate (the box)
        FusionState fu = h_->fusion(now);
        bool pitch_wait = (fu.has_map || fu.has_anchor) && fu.pitch_pending;
        if (pitch_wait) ramp_hold = in_phase;
        double f = std::min(1.0, (in_phase - ramp_hold) / std::max(a.ramp_s, 1e-3));
        thr = a.idle_throttle + f * (a.liftoff_throttle - a.idle_throttle);
        if (dry) thr = std::min(thr, a.idle_throttle);
        bool no_pose = fu.has_map && a.gate_map_init_gate && !a.no_start_pose_check && !fu.map_init_set;
        const std::string& pg = fu.pitch_gate;
        const std::string& ig = a.txt("gate_map_init_gate");
        if (!fu.start_refused.empty()) {
            cut("START POSE CHECK FAILED, NOT TAKING OFF: " + fu.start_refused);
        } else if (pitch_wait && now - fu.pitch_t0 > a.gate_acquire_s) {
            std::string head = "no camera pitch from " + pg + " within " + fixed(a.gate_acquire_s, 0) + " s (" +
                               std::to_string(fu.n_pitch_frames) + " of " + std::to_string(a.pad_pitch_frames) + " frames) -- ";
            if (a.no_start_pose_check) {
                h_->pitch_from_file();
                banner("WARN", {head + "check OVERRIDDEN (`--no-start-pose-check`): the file's tilt"});
            } else {
                banner("FAIL", {head + "NOT TAKING OFF", pg + " was not seen cleanly from the pad: placement, light, camera",
                                "pilot: DISARM.  clear the view of the gate or move the drone, then arm again"});
                cut("NO CAMERA PITCH from " + pg + ": not taking off");
            }
        } else if (pitch_wait) {
            warn_once("pitch_wait", "holding the idle: measuring the camera pitch on " + pg + " (" +
                                        std::to_string(a.pad_pitch_frames) + " frames)");
        } else if (f >= 1.0 && no_pose && now - fu.map_t0 > a.gate_acquire_s) {
            banner("FAIL", {"no start pose from gate " + ig + " within " + fixed(a.gate_acquire_s, 0) + " s -- NOT TAKING OFF",
                            "gate " + ig + " was never seen cleanly from the pad: placement, light, camera",
                            "pilot: DISARM.  clear the view of the gate or move the drone, then arm again"});
            cut("NO START POSE from gate " + ig + ": not taking off");
        } else if (f >= 1.0 && no_pose) {
            warn_once("pose_wait", "ramp complete; waiting for the start pose from gate " + ig);
        } else if (f >= 1.0 && fu.has_anchor && !fu.anchor_latched) {
            // a gate source runs: no takeoff on an uncorrected ESKF
            warn_once("gate_wait", "ramp complete; waiting for the gate to latch before the takeoff");
            if (fu.anchor_hold_mode == "land")
                cut("gate not latched within " + fixed(a.gate_acquire_s, 0) + " s of engage (" +
                    std::to_string(fu.anchor_n_offered) + " sightings offered): not taking off");
        } else if (f >= 1.0 && fu.has_map && fu.map_n_accepted < a.gate_latch_k) {
            // the map analogue: no takeoff until the ESKF has taken --gate-latch-k fixes on the pad
            warn_once("gate_wait", "ramp complete; waiting for " + std::to_string(a.gate_latch_k) + " map fixes before the takeoff");
            if (now - fu.map_t0 > a.gate_acquire_s)
                cut("only " + std::to_string(fu.map_n_accepted) + " map fixes within " + fixed(a.gate_acquire_s, 0) +
                    " s of engage (" + std::to_string(fu.map_n_offered) + " sightings offered): not taking off");
        } else if (f >= 1.0) {
            zz = h_->z_up();
            z_up = zz.first;
            vz_up = zz.second;
            h_->enter_takeoff(now, z_up);
        }
    } else if (phase == "TAKEOFF") {
        controlled = true;
        if (!h_->est_armed() && (z_up > a.liftoff_m || vz_up > a.liftoff_mps)) {
            h_->est_set_armed();     // levelling closed: from here the specific force is thrust
            h_->map_start_lost();    // the map, when the pad never gave a start pose
            h_->event("liftoff", "z_up " + fixed(z_up, 2) + " m, vz " + fixed(vz_up, 2) + " m/s, throttle " + fixed(thr, 2));
        }
        z_ref_up = std::min(a.hover_alt, z_ref_up + a.climb_mps * dt);
        double err_z = z_ref_up - z_up;
        double climb_t = a.hover_alt / std::max(a.climb_mps, 1e-3);
        bool at_top = z_ref_up >= a.hover_alt;
        if (dry && in_phase > climb_t + 1.0) {
            set_phase("HOVER");
        } else if (!dry && at_top && std::fabs(err_z) < 0.15 && std::fabs(vz_up) < 0.2) {
            set_phase("HOVER");
        } else if (at_top && in_phase > climb_t + a.takeoff_timeout_s) {
            if (!dry && z_up < a.touchdown_m) {
                cut("no liftoff: z_up " + fixed(z_up, 2) + " m at throttle " + fixed(thr, 2) + " after " + fixed(in_phase, 0) +
                    " s (hover guess " + fixed(a.hover_throttle, 2) + " too low?)");
            } else {
                warn_once("takeoff_slow", "hover height not reached (err " + fixed(err_z, 2) + " m); holding anyway");
                set_phase("HOVER");
            }
        }
        if (!dry && err_z < -1.0) request_land("takeoff overshoot: " + fixed(-err_z, 2) + " m above the reference");
        else if (!dry && err_z > 1.0 && z_up > 0.3 && in_phase > 2.0) request_land("takeoff tracking error " + fixed(err_z, 2) + " m");
    } else if (phase == "HOVER") {
        controlled = true;
        z_ref_up = hover_ref(now, dt);
        h_->ff_zero();
        bool still = std::fabs(vz_up) < 0.2 && pyn::norm2(v.data()) < 0.3;
        if (still) still_t = or_now(still_t, now);
        else still_t.reset();
        bool settled = in_phase >= a.hover_s && (dry || (truthy(still_t) && now - *still_t > 0.5));
        bool timed_out = in_phase >= a.hover_s + a.hover_timeout_s;
        bool hover = h_->has_hover();
        if ((settled || timed_out) && a.law == "course" && !h_->has_tracker()) {
            h_->enter_course();
        } else if ((settled || timed_out) && hover && a.gate_hold_m > 0 && !gate_done) {
            h_->enter_gate_hold(now);
        } else if ((settled || timed_out) && hover && a.circle_radius > 0 && !circle_done) {
            h_->enter_circle();
        } else if ((settled || timed_out) && hover && a.sysid_arm && !sysid_done) {
            h_->enter_sysid();
        } else if (settled) {
            set_phase("LAND", "hover complete");
        } else if (timed_out) {
            set_phase("LAND", "hover never settled; landing anyway");
        }
    } else if (phase == "COURSE") {
        controlled = true;
        std::optional<CourseState> st = h_->course_state();
        FusionState fu = h_->fusion(now);
        // --course-lost hold: a lost track stops and sweeps the camera instead of dead-reckoning on
        if (a.course_lost == "hold" && fu.has_map && st && !dry) {
            double lost = fu.map_lost_s;
            std::optional<HoldState> hold = h_->hold_state();
            if (!hold) {
                if (!st->done && lost > a.course_lost_after_s) h_->enter_hold(now, p, z_up, eul, lost);
            } else {
                double held = now - hold->t0;
                long fresh = 0;
                for (double t_ : hold->fix_t)
                    if (now - t_ <= 1.0) ++fresh;
                if (fresh >= a.course_lost_resume_k) {
                    h_->leave_hold(now, p, eul, fresh);
                } else if (held > a.course_lost_max_s) {
                    request_land("lost " + fixed(held, 0) + " s: no map fix for " + fixed(lost, 0) + " s while holding at s " +
                                 fixed(hold->s, 1) + " m (--course-lost-max-s " + g(a.course_lost_max_s) + ")");
                }
            }
        }
        // --course-lost-land-s: opt-in (0 = off, the default since 2026-11-18): a lost track in COURSE
        // lands after this long without an accepted fix
        bool holding = h_->hold_state().has_value();
        // 2026-11-18 (owner): lost fixes never end a flight on their own. The course law flies on the
        // estimate and this reports, loudly and rate-limited, for as long as no fix is accepted
        if (a.course_lost_land_s <= 0 && !holding && fu.has_map && st && !dry && fu.map_lost_s > a.course_lost_after_s)
            error_rate("course_lost", "no accepted map fix for " + fixed(fu.map_lost_s, 0) + " s in COURSE at s " + fixed(st->s, 1) +
                                          " m: flying the course on the estimate",
                       now, ERROR_PERIOD_S);
        if (a.course_lost_land_s > 0 && !holding && fu.has_map && st && !dry) {
            double lost = fu.map_lost_s;
            if (lost > a.course_lost_land_s)
                request_land("map fixes lost: no accepted sighting for " + fixed(lost, 0) + " s in COURSE at s " +
                             fixed(st->s, 1) + " m (--course-lost-land-s " + g(a.course_lost_land_s) + ")");
        }
        if (st && holding) {
            // the hover law holds z_ref_up where it was lost
        } else if (st) {
            z_ref_up = st->ref_z_up;
            if (st->done) {
                // hold where it stopped, then descend from there
                h_->hover_here(p, eul);
                z_ref_up = z_up;
                set_phase("LAND", "stop reached at s " + fixed(st->s, 1) + " m, " + st->crossing +
                                      " gate(s) counted (" + st->confidence + ")");
            } else if (in_phase > a.course_timeout_s) {
                request_land("course not complete after " + fixed(in_phase, 0) + " s");
            }
        }
    } else if (phase == "GATE_HOLD") {
        controlled = true;
        std::optional<GateHoldState> st = h_->gate_state();
        if (st && st->phase == "HOLD" && !t_gate_hold) {
            t_gate_hold = now;
            h_->event("gate_hold", "at the hold point; holding " + fixed(a.gate_hold_s, 0) + " s" +
                                       (a.gate_transit_m > 0 ? " then the transit" : ""));
        }
        if (st && st->phase == "REHOVER" && st->arrived && !t_gate_rehover) {
            t_gate_rehover = now;
            h_->event("gate_rehover", "at the re-hover point; holding " + fixed(a.gate_rehover_s, 0) + " s (hold error " +
                                          fixed(st->hold_err, 2) + " m, anchor age " + fixed(st->age, 1) + " s)");
        }
        bool held = t_gate_hold && now - *t_gate_hold >= a.gate_hold_s;
        if (t_gate_rehover && now - *t_gate_rehover >= a.gate_rehover_s) {
            gate_done = true;
            h_->ff_zero();
            set_phase("LAND", "gate transit complete");
        } else if (held && a.gate_transit_m <= 0) {
            gate_done = true;
            h_->ff_zero();
            set_phase("LAND", "gate hold complete");
        } else if (held && st && st->phase == "HOLD" && st->settled) {
            std::optional<TransitPlan> plan = h_->gate_begin_transit(now);
            if (!plan) {
                gate_done = true;
                request_land("gate transit: no plan (anchor not latched)");
            } else {
                h_->event("gate_transit",
                          "settled (error " + fixed(st->hold_err, 2) + " m); through the opening to N " +
                              fixed(plan->p_exit[0], 2) + " E " + fixed(plan->p_exit[1], 2) + " at " +
                              fixed(a.gate_transit_mps, 2) + " m/s (" + fixed(plan->t_transit, 1) + " s), turn " +
                              pyfmt::fixed_plus(a.gate_turn_deg, 0) + " deg (" + fixed(plan->t_turn, 1) + " s), re-hover at N " +
                              fixed(plan->p_rehover[0], 2) + " E " + fixed(plan->p_rehover[1], 2) + " yaw " +
                              fixed(plan->yaw_rehover * pyn::RAD_TO_DEG, 0) + " deg (" + fixed(plan->t_rehover, 1) +
                              " s); blind budget " + fixed(plan->blind_s, 1) + " s");
            }
        } else if (held && st && st->phase == "HOLD" && now - *t_gate_hold >= a.gate_hold_s + a.gate_settle_timeout_s) {
            gate_done = true;
            request_land("gate transit: the hold never settled (error " + fixed(st->hold_err, 2) + " m after " +
                         fixed(a.gate_settle_timeout_s, 0) + " s more)");
        } else if (in_phase > a.gate_timeout_s) {
            gate_done = true;
            request_land("gate hold not complete after " + fixed(in_phase, 0) + " s");
        }
    } else if (phase == "CIRCLE") {
        controlled = true;
        z_ref_up = a.hover_alt;
        CircleStep r = h_->circle_step(dt, p, v, in_phase);
        if (r.done) {
            circle_done = true;
            h_->ff_zero();
            set_phase("HOVER", "circle complete");
        } else if (in_phase > a.circle_timeout_x * r.duration) {
            circle_done = true;
            request_land("circle not complete after " + fixed(in_phase, 0) + " s (" + g(a.circle_timeout_x) +
                         " x nominal): the drone is not progressing");
        }
    } else if (phase == "SYSID") {
        controlled = true;
        z_ref_up = a.hover_alt;
        SysidStep r = h_->sysid_step(in_phase);
        if (r.segment != sysid_seg && !r.done) {
            sysid_seg = r.segment;
            h_->event("sysid_step", "segment " + std::to_string(r.segment + 1) + " of " + std::to_string(r.n_segments) +
                                        ": reference " + (r.out ? "OUT" : "BACK") + " to N " + fixed(r.p_ref[0], 2) + " E " +
                                        fixed(r.p_ref[1], 2));
        }
        if (r.done) {
            sysid_done = true;
            set_phase("HOVER", "sysid complete");
        } else if (in_phase > 1.5 * r.duration) {
            sysid_done = true;
            request_land("sysid not complete after " + fixed(in_phase, 0) + " s");
        }
    } else if (phase == "LAND") {
        controlled = true;
        z_ref_up = std::max(-0.5, z_ref_up - a.descent_mps * dt);
        double land_t = a.hover_alt / std::max(a.descent_mps, 1e-3);
        bool touch = z_up < a.touchdown_m && z_ref_up < 0.3;
        if (touch) touch_t = or_now(touch_t, now);
        else touch_t.reset();
        bool low = !dry && thr <= a.idle_throttle + 0.01;
        if (low) lowthr_t = or_now(lowthr_t, now);
        else lowthr_t.reset();
        if (dry && in_phase > land_t + 1.0) {
            cut("dry run landing timer");
        } else if (truthy(touch_t) && now - *touch_t > 0.3) {
            cut("touchdown");
        } else if (truthy(lowthr_t) && now - *lowthr_t > 0.5) {
            cut("throttle demand at idle");
        } else if (z_ref_up <= -0.5 && z_up < a.touchdown_m + 0.20) {
            cut("descended past the pad height (z_up " + fixed(z_up, 2) + " m)");
        } else if (z_ref_up <= -0.5 && in_phase > land_t + a.land_timeout_s) {
            cut("landing took " + fixed(in_phase, 0) + " s and z_up still reads " + fixed(z_up, 2) + " m");
        } else if (z_ref_up <= -0.5) {
            warn_once("land_high", "reference at the pad but z_up reads " + fixed(z_up, 2) +
                                       " m: descending at the throttle floor until it is down");
        }
    } else if (phase == "SETTLE") {
        thr = std::max(a.idle_throttle, thr - a.settle_rate * dt);
        if (thr <= a.idle_throttle + 1e-6) set_phase("WAIT_DISARM", "throttle down to idle at " + a.txt("settle_rate") + "/s");
    } else if (phase == "WATCH") {
        thr = 0.0;
        if (in_phase >= a.watch) {
            if (!end_reason || end_reason->empty()) end_reason = "watch complete (" + g(a.watch) + " s)";
            t_disarmed = now;
            set_phase("WAIT_CLOSE", "watch: the run is over");
        }
    } else if (phase == "WAIT_DISARM") {
        thr = a.idle_throttle;
        if (a.bench) {
            if (!end_reason || end_reason->empty()) end_reason = "bench run complete";
            thr = 0.0;
            t_disarmed = now;
            set_phase("WAIT_CLOSE", "bench: the run is over");
        } else if (in_phase > 10.0 && static_cast<long long>(in_phase) % 10 == 0) {
            warn_once("wait_disarm_" + std::to_string(static_cast<long long>(in_phase)),
                      "still armed at throttle minimum: pilot, disarm");
        }
    } else if (phase == "HANDBACK") {
        // Bumpless: the reference follows the pilot's height, and the frame is a gentle descent
        // from there, so override back on starts a landing instead of freezing a stale throttle.
        z_ref_up = z_up;
        if (!t_flying) {
            // never took off: the stream must carry idle, not a descent frame
            thr = a.idle_throttle;
            if (ov && *ov) cut("override back on before the takeoff: staying down");
        } else {
            thr = h_->level_throttle(z_up, -a.descent_mps, z_up, vz_up, dt);
            if (ov && *ov) {
                // land from where the drone IS
                if (h_->has_hover()) h_->hover_here(p, eul);
                h_->event("engage", "override back on after a handback: landing from here (N " + fixed(p[0], 2) + " E " +
                                        fixed(p[1], 2) + " z_up " + fixed(z_up, 2) + " m)");
                if (!land_reason || land_reason->empty()) land_reason = "override back on after a handback";
                set_phase("LAND", "override back on after a handback");
                // after LAND, not before: started in HANDBACK the guard saw the closed phase and exited
                h_->start_stall_guard();
            }
        }
    } else if (phase == "WAIT_CLOSE") {
        // With the link dead, `armed` is the last status it delivered and never changes: a dead
        // link closes the run --stop-delay-s after the loss.
        if (armed && *armed && !h_->poller_error()) t_disarmed.reset();
        else if (!t_disarmed) t_disarmed = now;
        if (!t_armed) {
            set_phase("DONE", end_reason.value_or(""));
        } else if (t_disarmed && now - *t_disarmed >= a.stop_delay_s) {
            h_->close_run();
            set_phase("DONE", end_reason.value_or(""));
        }
    }

    // ---- output ------------------------------------------------------------------------------------
    double sr = 0.0, sp = 0.0, sy = 0.0;
    if (controlled && !killed) {
        std::array<double, 3> s = h_->command(now, dt, roll_deg, pitch_deg, z_up, vz_up);
        sr = s[0];
        sp = s[1];
        sy = s[2];
    }
    if (dry) thr = std::min(thr, a.idle_throttle);         // props off: never above idle
    double thr_send = (killed || !in_set(phase, STREAMING)) ? 0.0 : thr;
    bool tx = h_->tx_present();
    if (tx) {
        std::optional<std::string> err = h_->set_control(sr, sp, sy, thr_send);
        if (err) {                                  // 2026-11-18 (owner): count and warn, never kill; the transmitter holds the last frame
            ++set_control_errors;
            error_rate("set_control", "set_control failed (" + std::to_string(set_control_errors) + " so far, flying on): " + *err,
                       now, ERROR_PERIOD_S);
        }
    }
    h_->set_throttle_cmd((armed && *armed) ? thr_send : 0.0);
    {
        static const std::vector<std::string> F = {"phase",    "stick_r", "stick_p", "stick_y", "throttle", "streaming",
                                                   "override", "z_ref_up", "z_up",   "vz_up",   "px",       "py",
                                                   "pz",       "sig_p",   "tilt_deg", "armed",  "u_hover",  "v_bat"};
        using aigplog::Value;
        // `streaming` is read after set_control: a kill there has not stopped the stream
        std::vector<Value> vals = {Value(phase), Value(sr), Value(sp), Value(sy), Value(thr_send),
                                   Value(static_cast<int64_t>(h_->tx_present() ? 1 : 0)),
                                   Value(static_cast<int64_t>(!ov ? -1 : (*ov ? 1 : 0))), Value(z_ref_up), Value(z_up),
                                   Value(vz_up), Value(p[0]), Value(p[1]), Value(p[2]), Value(sig_p),
                                   Value(tilt ? *tilt : -1.0), Value(static_cast<int64_t>(!armed ? -1 : (*armed ? 1 : 0))),
                                   Value(u_hover), Value(v_bat_f ? *v_bat_f : std::numeric_limits<double>::quiet_NaN())};
        h_->publish("cmd", F, std::move(vals), now);
    }
    if (loop_n % 50 == 0) h_->camera_poll_bus();
    ++loop_n;
    return Tick::CONTINUE;
}

// ------------------------------------------------------------------- the control loop ---
bool SequencerCore::control() {
    const double dt_nom = 1.0 / cfg.loop_hz;
    double t_next, t_prev;
    t_next = t_prev = h_->mono();
    if (!h_->tx_present()) {
        h_->event("FAIL", "no RC stream");
        return false;
    }
    set_phase("WAIT_ARM", "ready: the pilot arms on the transmitter");
    h_->start_stall_guard();
    struct Keys {                                // `with KeyPoller() as keys:`
        Host* h;
        explicit Keys(Host* host) : h(host) { h->control_begin(); }
        ~Keys() { h->control_end(); }
    } keys(h_);
    while (phase != "DONE") {
        double now = h_->mono();
        h_->beat(now);
        double dt = std::max(1e-3, std::min(now - t_prev, 0.1));
        t_prev = now;
        if (tick(now, dt) == Tick::PREFLIGHT) return true;
        t_next += dt_nom;
        double slack = t_next - h_->mono();
        if (slack > 0) h_->sleep(slack);
        else t_next = h_->mono();
    }
    return false;
}

// StartSequence.manual: the pilot armed before the verdict passed: log the flight, never engage
void SequencerCore::manual() {
    t_armed = h_->mono();
    set_phase("MANUAL", "armed before the verdict passed: logged, never engaged");
    h_->open_run("manual");
    for (;;) {
        h_->sleep(0.05);
        bool stop = h_->stop_requested();
        std::optional<std::string> err = h_->poller_error();
        if (stop || err) {
            end_reason = stop ? std::string("stopped") : "link lost: " + *err;
            break;
        }
        std::optional<bool> armed = h_->armed();
        if (armed && !*armed) {
            t_disarmed = or_now(t_disarmed, h_->mono());
            if (h_->mono() - *t_disarmed >= cfg.stop_delay_s) {
                end_reason = "pilot disarmed";
                break;
            }
        } else {
            t_disarmed.reset();
        }
    }
    h_->close_run();
}

bool SequencerCore::flight() {
    h_->begin_flight();                          // _reset_flight, the estimator, the laws, the plan
    last_ready.reset();
    verdict_ok.clear();
    for (;;) {
        set_phase("PREFLIGHT");
        for (;;) {
            if (h_->stop_requested() || h_->poller_error()) return false;
            std::optional<bool> a0 = h_->armed();
            bool armed_now = a0 && *a0;
            if (armed_now && cfg.law != "level") {
                manual();                        // the position law needs the at-rest seed
                return true;
            }
            bool ready = preflight_pass(armed_now);
            if (ready) break;
            std::optional<bool> a1;
            if (armed_now) a1 = h_->armed();
            if (armed_now && a1 && *a1) {
                ++armed_waits;
                warn_once("armed_not_ready", "armed before the verdict passed: waiting for it "
                                             "(override does nothing until then: throttle minimum)");
            } else {
                armed_waits = 0;
            }
            h_->camera_poll_bus();
            h_->sleep(cfg.preflight_every_s);
        }
        bool again = control();
        if (!again) return !h_->poller_error() && !h_->stop_requested();
    }
}

}  // namespace seq
