// fusion_host.cpp -- see fusion_host.hpp; onboard/start_sequence.py's start_map, _poll_map,
// pad_pitch_frame and start_pose_check, and flight_client/map_fusion.py's pad_pitch and
// retilt_sighting, statement for statement.
#include "fusion_host.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>

#include "pyfmt.hpp"

namespace eskf {
namespace mf {

using aigplog::Value;
using pyfmt::fixed;
using pyfmt::fixed_plus;
using pyfmt::g;

namespace {

const double PI = 3.141592653589793;
const double RAD_TO_DEG = 180.0 / PI, DEG_TO_RAD = PI / 180.0;       // math.degrees / math.radians

inline Value I(long v) { return Value(static_cast<int64_t>(v)); }

double sig_h(const Core& e) {                 // math.hypot(*np.sqrt(np.diag(P)[:2]))
    const auto P = e.Pm();
    return py_hypot(std::sqrt(P(0, 0)), std::sqrt(P(1, 1)));
}

// np.median of a short 1-d array: the middle, or the mean of the two middles
double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    if (n % 2) return v[n / 2];
    return (v[n / 2 - 1] + v[n / 2]) / 2.0;
}

// np.percentile(v, q) with linear interpolation, numpy 1.21's _lerp
double percentile(std::vector<double> v, double q) {
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    const double idx = (q / 100.0) * static_cast<double>(n - 1);
    const size_t lo = static_cast<size_t>(std::floor(idx));
    const size_t hi = std::min(lo + 1, n - 1);
    const double t = idx - static_cast<double>(lo);
    const double a = v[lo], b = v[hi], d = b - a;
    return t >= 0.5 ? b - d * (1 - t) : a + d * t;
}

std::string join(const std::vector<std::string>& v, const char* sep) {
    std::string out;
    for (size_t k = 0; k < v.size(); ++k) out += (k ? sep : "") + v[k];
    return out;
}

}  // namespace

// The tilt correction (rad, up-positive) that puts sighting `s` of an opening `h_gate` m up at
// the elevation it must have from a lens `h_cam` m up, the body at roll, pitch (METHOD 5.4).
// Bisection over +-PAD_PITCH_SPAN_DEG (15); nullopt if no root.
std::optional<double> pad_pitch(const Sighting& s, double h_gate, double h_cam, const V3& cam_offset, double roll,
                                double pitch) {
    const double span = PAD_PITCH_SPAN_DEG * DEG_TO_RAD;
    const V3 u0(s.pos_body(0) - cam_offset(0), s.pos_body(1) - cam_offset(1), s.pos_body(2) - cam_offset(2));
    const M3 L = rot_level(roll, pitch);
    auto f = [&](double d) {
        const double c = lcos(d), sn = lsin(d);
        const V3 w = mv3(L, V3(c * u0(0) + sn * u0(2), u0(1), -sn * u0(0) + c * u0(2)));
        const double horiz = py_hypot(w(0), w(1));
        return std::atan2(-w(2), horiz) - std::atan2(h_gate - h_cam, horiz);
    };
    double lo = -span, hi = span;
    double f_lo = f(lo);
    if (f_lo * f(hi) > 0) return std::nullopt;
    for (int k = 0; k < 50; ++k) {
        const double mid = 0.5 * (lo + hi);
        const double f_mid = f(mid);
        if (f_lo * f_mid <= 0) {
            hi = mid;
        } else {
            lo = mid;
            f_lo = f_mid;
        }
    }
    return 0.5 * (lo + hi);
}

// The sighting as it would have been published with the camera tilted `d` rad further up: the
// rotation about body y is about the CAMERA; a normal, the measured covariance and a partial's basis just rotate
// (part_R is in the partial's own k-space: at k = 3 the GSC chain sends U = I, so turning U is what turns R).
void retilt_sighting(Sighting& s, double d, const V3& off) {
    const double c = lcos(d), sn = lsin(d);
    M3 Ry;
    Ry << c, 0.0, sn, 0.0, 1.0, 0.0, -sn, 0.0, c;
    const V3 r = mv3(Ry, V3(s.pos_body(0) - off(0), s.pos_body(1) - off(1), s.pos_body(2) - off(2)));
    s.pos_body = V3(off(0) + r(0), off(1) + r(1), off(2) + r(2));
    if (s.has_cov) {
        M3 C;
        for (int i = 0; i < 9; ++i) C(i / 3, i % 3) = s.cov[i];
        const M3 Rt = Ry.transpose();
        C = mm3(mm3(Ry, C), Rt);
        for (int i = 0; i < 9; ++i) s.cov[i] = C(i / 3, i % 3);
    }
    if (s.has_normal) s.normal_body = mv3(Ry, s.normal_body);
    if (s.has_partial) s.part_U = mm(Ry, s.part_U);
}

std::vector<std::string> banner_lines(const std::vector<std::string>& lines) {
    std::vector<std::string> out;
    const std::string bar(96, '#');
    out.push_back(bar);
    for (const std::string& ln : lines) {
        std::string s = "#####  ";
        bool keep = false;
        for (char c : ln) {
            if (c == '`') {
                keep = !keep;
                continue;
            }
            s.push_back(keep ? c : static_cast<char>(std::toupper(static_cast<unsigned char>(c))));
        }
        out.push_back(s);
    }
    out.push_back(bar);
    return out;
}

FusionHost::FusionHost(HostCfg c, MapFusion* fusion, Core* filter) : cfg(std::move(c)), mf_(fusion), e_(filter) {
    clock = [] {
        return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    };
}

void FusionHost::banner(const std::string& kind, const std::vector<std::string>& lines, PollOut& out) const {
    for (const std::string& ln : banner_lines(lines)) out.events.emplace_back(kind, ln);
}

// --gate-map: at engage, on the pad. The start box is the origin, so no landmark is latched:
// the first fixes on gate 1 are the check.
void FusionHost::start(double now) {
    started = true;
    map_t0 = now;
    map_init_set = false;
    map_init.reset();
    start_refused.clear();
    // --camera-pitch pad: the tilt correction once measured on the pad, nullopt while RAMP holds
    // the idle for it; 0 = the file's tilt
    if (cfg.camera_pitch_pad && !cfg.init_gate.empty()) pitch.reset();
    else pitch = 0.0;
    pitch_ds.clear();
    pitch_t0 = now;
    pitch_gate = "gate " + cfg.init_gate;
    pad_pitch_rec.reset();
    land_asked = false;
}

std::optional<Event> FusionHost::start_lost() {
    if (!started || map_init_set || cfg.init_gate.empty()) return std::nullopt;
    mf_->start_lost(*e_);
    map_init_set = true;
    return Event{"map_init", "no clean sighting of gate " + cfg.init_gate + " on the pad: started LOST, the relocaliser places it"};
}

// One frame of the drone sitting at idle on the pad: the start gate's elevation against where it
// must be from the taped lens height gives the tilt correction; after --pad-pitch-frames of them
// the median is installed, or the takeoff is refused on a flopped mount or a spread that says
// the drone moved.
void FusionHost::pad_pitch_frame(const Sighting* s, double h_gate, const std::optional<std::array<double, 2>>& level_rp,
                                 PollOut& out) {
    if (s == nullptr) return;
    double roll, pch;
    if (level_rp) {
        roll = (*level_rp)[0];
        pch = (*level_rp)[1];
    } else {
        const V3 eul = quat_to_euler(e_->getq());
        roll = eul(0);
        pch = eul(1);
    }
    std::optional<double> d = pad_pitch(*s, h_gate, cfg.pad_camera_height, mf_->cam_offset, roll, pch);
    if (!d) return;
    pitch_ds.emplace_back(*d * RAD_TO_DEG, s->range_m());
    if (static_cast<long>(pitch_ds.size()) < cfg.pad_pitch_frames) return;
    std::vector<double> ds, rs;
    for (const auto& x : pitch_ds) {
        ds.push_back(x.first);
        rs.push_back(x.second);
    }
    const double med = median(ds), iqr = percentile(ds, 75.0) - percentile(ds, 25.0);
    const double file_deg = cfg.camera_tilt_rad * RAD_TO_DEG;
    const double tilt = file_deg + med;
    const double rng = median(rs);
    std::vector<std::string> why;
    if (std::fabs(tilt - cfg.pad_pitch_mount_deg) > cfg.pad_pitch_max_deg)
        why.push_back("TILT " + fixed_plus(tilt, 1) + " DEG (LIMIT +-" + g(cfg.pad_pitch_max_deg) +
                      (cfg.pad_pitch_mount_deg != 0.0 ? " ABOUT THE MOUNT'S " + std::string(cfg.pad_pitch_mount_deg > 0.0 ? "+" : "") + g(cfg.pad_pitch_mount_deg) : std::string()) +
                      "): THE MOUNT HAS FLOPPED");
    // the reading is at the edge of the bisection's span: the camera is further than that from the told tilt, and `tilt` is not its tilt
    const bool at_edge = std::fabs(med) >= PAD_PITCH_SPAN_DEG - PAD_PITCH_EDGE_DEG;
    if (cfg.has_planned_tilt && std::fabs(tilt - cfg.pad_tilt_planned_deg) > cfg.pad_tilt_tol_deg) {
        // the nearest table's step, as seqlib/tilt_tables.py's nearest() picks it
        double use = std::round(tilt / cfg.pad_tilt_step_deg) * cfg.pad_tilt_step_deg;
        use = std::min(std::max(use, cfg.pad_tilt_lo_deg), cfg.pad_tilt_hi_deg);
        char name[256] = "";
        if (!cfg.pad_tilt_pattern.empty()) std::snprintf(name, sizeof name, cfg.pad_tilt_pattern.c_str(), static_cast<int>(std::lround(use)));
        std::string advice;
        if (at_edge)
            advice = " -- NO TABLE CAN BE NAMED: SEE BELOW";
        else if (std::fabs(use - tilt) > cfg.pad_tilt_tol_deg)      // past the last table (clamped): none is planned for this camera
            advice = " -- NO TABLE IS PLANNED WITHIN +-" + g(cfg.pad_tilt_tol_deg) + " DEG OF " + fixed_plus(tilt, 1) + " (THE TABLES ARE " +
                     g(cfg.pad_tilt_lo_deg) + " TO " + g(cfg.pad_tilt_hi_deg) + " DEG): FIX THE MOUNT";
        else
            advice = " -- FLY THE " + g(use) + " DEG TABLE" + (name[0] ? std::string(" `") + name + "`" : std::string()) +
                     " (`camera_tilt_planned_deg: " + g(use) + "` IN THE RUN FILE)";
        why.push_back("TILT " + fixed_plus(tilt, 1) + " DEG MEASURED ON THE PAD, THE RUN IS PLANNED FOR " + fixed_plus(cfg.pad_tilt_planned_deg, 1) +
                      " (LIMIT +-" + g(cfg.pad_tilt_tol_deg) + "): THE HEADING TABLE DOES NOT FIT THIS CAMERA" + advice);
    }
    if (at_edge && !why.empty())
        why.push_back("BUT " + fixed_plus(tilt, 1) + " IS NOT THE CAMERA'S TILT: THE PAD MEASURES ONLY WITHIN +-" + g(PAD_PITCH_SPAN_DEG) +
                      " DEG OF THE " + fixed_plus(file_deg, 1) + " THE DETECTORS ARE TOLD (`DET_CAMERA_TILT_DEG`) AND THIS READING (" +
                      fixed_plus(med, 2) + ") IS AT THAT EDGE: THE CAMERA IS FURTHER OFF. SET THE RUN FILE'S TILT TO THE MOUNT AS BUILT "
                      "(`camera_tilt_planned_deg` AND `DET_CAMERA_TILT_DEG`) AND MEASURE AGAIN");
    if (iqr > cfg.pad_pitch_iqr_deg)
        why.push_back("SPREAD " + fixed(iqr, 2) + " DEG (LIMIT " + g(cfg.pad_pitch_iqr_deg) + "): THE DRONE MOVED ON THE PAD");
    pad_pitch_rec = PadPitch{med, tilt, file_deg, iqr, rng, static_cast<long>(ds.size()), cfg.init_gate, why.empty()};
    const std::string what = fixed_plus(med, 2) + " deg on the file's " + fixed_plus(file_deg, 2) + " -> " + fixed_plus(tilt, 2) +
                             " deg, IQR " + fixed(iqr, 2) + " deg over " + std::to_string(ds.size()) + " frames of " +
                             pitch_gate + " at " + fixed(rng, 1) + " m";
    if (why.empty()) {
        pitch = med * DEG_TO_RAD;
        out.events.emplace_back("camera_pitch", "OK: " + what);
    } else if (cfg.no_start_pose_check) {
        pitch = 0.0;
        banner("WARN", {"camera pitch out of limits -- check OVERRIDDEN (`--no-start-pose-check`): flying at the file's tilt",
                        what, join(why, "; ")}, out);
    } else {
        pitch = 0.0;
        start_refused = join(why, "; ");
        banner("FAIL", {"camera pitch check FAILED -- NOT TAKING OFF", what, join(why, "; "),
                        "pilot: DISARM.  look at the camera mount and keep the drone still on the pad",
                        "a mount changed on purpose: set `camera_tilt_planned_deg` and `DET_CAMERA_TILT_DEG` in the run file"}, out);
    }
}

// The start pose from gate 1 against --start-max-*: the one thing that catches a drooped camera
// before it flies. Out of limits: RAMP refuses the takeoff, unless --no-start-pose-check.
void FusionHost::start_pose_check(const InitResult& ii, PollOut& out) {
    const double n = ii.p0(0), e = ii.p0(1), d = ii.p0(2);
    const double hdg = py_mod(ii.yaw0_deg + 180.0, 360.0) - 180.0;
    std::vector<std::string> why;
    struct Axis {
        const char* k;
        double v, lim;
    };
    const Axis axes[3] = {{"N", n, n < 0 ? cfg.start_max_back_m : cfg.start_max_ne_m},
                          {"E", e, cfg.start_max_ne_m},
                          {"D", d, cfg.start_max_d_m}};
    for (const Axis& a : axes) {
        if (!(std::fabs(a.v) > a.lim)) continue;
        const std::string sign = std::string(a.k) == "N" ? (a.v < 0 ? "-" : "+") : "+-";
        why.push_back(std::string(a.k) + " " + fixed_plus(a.v, 2) + " M (LIMIT " + sign + fixed(a.lim, 2) + ")");
    }
    if (std::fabs(hdg) > cfg.start_max_heading_deg)
        why.push_back("HEADING " + fixed_plus(hdg, 0) + " DEG (LIMIT +-" + fixed(cfg.start_max_heading_deg, 0) + ")");
    const std::string pose = "gate " + ii.gate + " at " + fixed(ii.range_m, 1) + " m puts the drone at N " + fixed_plus(n, 2) +
                             " E " + fixed_plus(e, 2) + " D " + fixed_plus(d, 2) + " m, heading " + fixed_plus(hdg, 0) + " deg";
    if (why.empty()) {
        out.events.emplace_back("start_pose", "OK: " + pose + " (limits N -" + g(cfg.start_max_back_m) + "..+" +
                                                  g(cfg.start_max_ne_m) + " m, E +-" + g(cfg.start_max_ne_m) + " m, D " +
                                                  g(cfg.start_max_d_m) + " m, heading " + g(cfg.start_max_heading_deg) + " deg)");
    } else if (cfg.no_start_pose_check) {
        banner("WARN", {"start pose out of limits -- check OVERRIDDEN (`--no-start-pose-check`): flying anyway", pose,
                        "out of limits: " + join(why, "; ")}, out);
    } else {
        start_refused = join(why, "; ");
        banner("FAIL", {"start pose check FAILED -- NOT TAKING OFF", pose, "out of limits: " + join(why, "; "),
                        "D wrong: the camera mount has moved.  N/E/heading wrong: not on the start box, not nose north",
                        "pilot: DISARM.  put the drone on the start box; a box that moved is the course map's to say"}, out);
    }
}

PollOut FusionHost::poll(std::vector<Frame>& frames, double now, const std::string& phase, long loop_n, long det_frames,
                         double det_ms_last) {
    PollOut out;
    for (Frame& fr : frames) {
        const double t0 = clock();
        std::vector<Sighting>& ss = fr.ss;
        // point_mid: every face fix at the gate's mid-plane before the pad pitch, the start pose and the offer
        // (start_sequence._poll_map; the fusion's own conversion is then a no-op)
        mf_->map_points(ss);
        if (!pitch) {
            if (!e_->armed) {
                auto it = std::find(mf_->labels.begin(), mf_->labels.end(), cfg.init_gate);
                if (it == mf_->labels.end()) throw ValueError("'" + cfg.init_gate + "' is not in list");
                const Gate& gt = mf_->gates[static_cast<size_t>(it - mf_->labels.begin())];
                pad_pitch_frame(pad_candidate(ss, cfg.pad_max_range_m, cfg.pad_max_reproj_px), -gt.p(2), fr.level_rp, out);
            }
            continue;                          // nothing fused before the pitch is known
        }
        if (*pitch != 0.0)
            for (Sighting& s : ss) retilt_sighting(s, *pitch, mf_->cam_offset);
        if (!map_init_set && !e_->armed && !cfg.init_gate.empty()) {
            // the start pose from the gate the drone is placed facing (stationary, once,
            // pre-flight); the box prior only until a clean sighting arrives
            double roll, pch;
            if (fr.level_rp) {
                roll = (*fr.level_rp)[0];
                pch = (*fr.level_rp)[1];
            } else {
                const V3 eul = quat_to_euler(e_->getq());
                roll = eul(0);
                pch = eul(1);
            }
            map_init = mf_->init_from_gate(ss, *e_, cfg.init_gate, roll, pch, cfg.pad_max_range_m, cfg.pad_max_reproj_px);
            if (map_init) {
                map_init_set = true;
                const InitResult& ii = *map_init;
                out.events.emplace_back("map_init", "start pose from gate " + ii.gate + " at " + fixed(ii.range_m, 1) + " m: N " +
                                                        fixed(ii.p0(0), 2) + " E " + fixed(ii.p0(1), 2) + " D " +
                                                        fixed(ii.p0(2), 2) + ", heading " + fixed(ii.yaw0_deg, 0) + " deg");
                start_pose_check(ii, out);
                continue;
            }
        }
        // the FC's roll/pitch level the normal, not the ESKF's
        double rp[2];
        const double* lrp = nullptr;
        if (fr.level_rp) {
            rp[0] = (*fr.level_rp)[0];
            rp[1] = (*fr.level_rp)[1];
            lrp = rp;
        }
        e_->recs.clear();
        const long n_exit0 = mf_->n_lost_exit;
        FrameResult res = mf_->offer(ss, *e_, lrp);
        e_->recs.clear();
        const double sg = sig_h(*e_);
        if (mf_->n_lost_exit != n_exit0) {     // --gate-map-lost-exit-frames: left LOST on a unique fix (start_sequence.py)
            const LostExit& x = mf_->lost_exits.back();
            out.events.emplace_back("lost_exit", "left LOST on a unique fix of gate " + x.gate + ": sigma_h " +
                                                     fixed(x.sig_h_before, 2) + " -> " + fixed(sg, 2) + " m");
        }
        const double offer_ms = (clock() - t0) * 1e3;
        for (size_t k = 0; k < ss.size() && k < res.records.size(); ++k) {
            const Sighting& s = ss[k];
            const Record& r = res.records[k];
            if (r.accepted && !r.bearing) out.fixes.push_back(Fix{r.gate, s.range_m()});
            LogRecord lr;
            lr.topic = "mapgate";
            lr.values = {Value(s.t_cap), Value(r.status), Value(r.gate), I(r.accepted ? 1 : 0), I(r.bearing ? 1 : 0),
                         Value(s.method), Value(s.range_m()), Value(std::atan2(s.pos_body(1), s.pos_body(0)) * RAD_TO_DEG),
                         Value(std::atan2(s.pos_body(2), s.pos_body(0)) * RAD_TO_DEG), Value(s.reproj_px), Value(r.nis),
                         Value(r.nis_f), Value(r.deweight), Value(r.sig_h), I(r.n_hyp), I(r.reloc ? 1 : 0), Value(fr.det_ms),
                         Value(offer_ms), Value(s.has_normal ? s.normal_body(0) : 0.0),
                         Value(s.has_normal ? s.normal_body(1) : 0.0), Value(s.has_normal ? s.normal_body(2) : 0.0)};
            out.records.push_back(std::move(lr));
            if (r.has_mo) {                  // --gate-map-states (start_sequence's `mapstate`)
                LogRecord lm;
                lm.topic = "mapstate";
                lm.values = {Value(s.t_cap), Value(r.gate), I(r.accepted ? 1 : 0), Value(r.mo_n), Value(r.mo_e), Value(r.mo_d)};
                out.records.push_back(std::move(lm));
            }
        }
        // --gate-map-oosm-s: the rows an out-of-sequence fusion offered again, logged again, status "redo:<status>"; each
        // supersedes the earlier record of the same row (the course tracker heard the first one; start_sequence.py's)
        for (const auto& g : res.redo) {
            for (size_t k = 0; k < g.first.size() && k < g.second.size(); ++k) {
                const Sighting& s = g.first[k];
                const Record& r = g.second[k];
                LogRecord lr;
                lr.topic = "mapgate";
                lr.values = {Value(s.t_cap), Value("redo:" + r.status), Value(r.gate), I(r.accepted ? 1 : 0), I(r.bearing ? 1 : 0),
                             Value(s.method), Value(s.range_m()), Value(std::atan2(s.pos_body(1), s.pos_body(0)) * RAD_TO_DEG),
                             Value(std::atan2(s.pos_body(2), s.pos_body(0)) * RAD_TO_DEG), Value(s.reproj_px), Value(r.nis),
                             Value(r.nis_f), Value(r.deweight), Value(r.sig_h), I(r.n_hyp), I(r.reloc ? 1 : 0), Value(fr.det_ms),
                             Value(offer_ms), Value(s.has_normal ? s.normal_body(0) : 0.0),
                             Value(s.has_normal ? s.normal_body(1) : 0.0), Value(s.has_normal ? s.normal_body(2) : 0.0)};
                out.records.push_back(std::move(lr));
            }
        }
        if (res.reloc) {
            std::string gates;
            for (size_t k = 0; k < res.reloc->gates.size(); ++k) gates += (k ? "+" : "") + res.reloc->gates[k];
            out.events.emplace_back("reloc", std::string(cfg.reloc_snap ? "snapped to" : "hypothesis ready at") + " N " +
                                                 fixed(res.reloc->p(0), 2) + " E " + fixed(res.reloc->p(1), 2) + " from gates " + gates);
        }
        if (mf_->n_accepted == cfg.gate_latch_k)
            out.events.emplace_back("map_fixes", std::to_string(cfg.gate_latch_k) + " fixes on the pad, sigma_h " + fixed(sg, 2) + " m");
    }
    const double lost = mf_->lost_s(now);
    // not from COURSE: the course flies on through a gap on the IMU inside the corridor and the fence box
    if (lost > cfg.gate_lost_s && !land_asked && (phase == "TAKEOFF" || phase == "HOVER" || phase == "CIRCLE" || phase == "SYSID")) {
        land_asked = true;
        out.land = "map fixes lost: no accepted sighting for " + fixed(lost, 1) + " s";
    }
    if (loop_n % 10 == 0) {
        LogRecord lr;
        lr.topic = "assoc";
        lr.values = {I(mf_->n_offered), I(mf_->n_accepted), I(mf_->n_bearing), I(mf_->n_reloc),
                     Value(lost < 1e6 ? lost : 1e6), Value(sig_h(*e_)), I(static_cast<long>(mf_->reloc.hyps.size())),
                     I(det_frames), Value(det_ms_last)};
        out.records.push_back(std::move(lr));
    }
    return out;
}

}  // namespace mf
}  // namespace eskf
