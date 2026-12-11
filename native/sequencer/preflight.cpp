// preflight.cpp -- the ready verdict (StartSequence.preflight_pass, _finish_verdict,
// _report_verdict, check): which checks run, in what order, what each one says, and what reaches
// the log. The facts come from the host; the text is the Python's, character for character.
#include <algorithm>
#include <cmath>
#include <cstdlib>

#include "../control/pynum.hpp"
#include "pyfmt.hpp"
#include "sequencer_core.hpp"

namespace seq {

namespace pyn = ctl::pyn;
using pyfmt::fixed;
using pyfmt::g;

namespace {

const double G = 9.80665;                 // seqlib.consts.G

struct Result {
    bool ok;
    std::string detail;
    bool ok_numpy = false;
};

bool has(const std::vector<std::string>& v, const char* x) { return std::find(v.begin(), v.end(), x) != v.end(); }

// np.degrees(x).round(2).tolist() as text
std::string deg_round2_list(const double* x, size_t n) {
    std::vector<double> out;
    for (size_t k = 0; k < n; ++k) out.push_back(std::nearbyint(x[k] * pyn::RAD_TO_DEG * 100.0) / 100.0);
    return pyfmt::repr_list(out);
}

// round(x, 2): the correctly rounded two-decimal text, read back as a double
double round2(double x) { return std::strtod(fixed(x, 2).c_str(), nullptr); }

}  // namespace

// StartSequence.check: a check that crashes is a failed check
template <typename F>
bool SequencerCore::check(const std::string& name, bool hard, F fn) {
    Result r{false, ""};
    try {
        r = fn();
    } catch (const HostError& e) {
        r = Result{false, e.type_name + ": " + e.what()};
    }
    verdict.push_back(Verdict{name, hard, r.ok, r.detail, r.ok_numpy});
    return r.ok;
}

bool SequencerCore::preflight_pass(bool armed) {
    const Config& a = cfg;
    verdict.clear();
    std::optional<StatusRec> st = h_->status();
    have_baro = st && st->baro;

    check("MSP link", true, [&]() {
        LinkStats ls = h_->link_stats();
        return Result{!ls.has_error && ls.ticks > 50 && ls.status_age && *ls.status_age < 1.0,
                      std::to_string(ls.ticks) + " replies, " + std::to_string(ls.timeouts) + " timeouts, error " + ls.error_text};
    });
    check("FC status", true, [&]() { return Result{st.has_value(), st ? "ok" : "no MSP_STATUS reply"}; });
    if (!armed)
        check("disarmed", true, [&]() { return Result{st && !st->armed, (st && st->armed) ? "FC reports ARMED" : "ok"}; });
    std::vector<std::string> modes = h_->modes_active().value_or(std::vector<std::string>{});
    if (a.fc_mode == "angle") {
        check("ANGLE mode", true, [&]() {
            bool active = has(modes, "ANGLE");
            if (active) return Result{true, "active now (modes " + pyfmt::repr_list(modes) + ")"};
            bool with_ov = h_->angle_with_override();
            // the detail asks the aux table a second time, as the Python's expression does
            return Result{with_ov, h_->angle_with_override()
                                       ? std::string("comes on with the override switch (aux table)")
                                       : "not active and not on the override switch (modes " + pyfmt::repr_list(modes) + ")"};
        });
    } else {
        check("ACRO (no ANGLE/HORIZON)", true, [&]() {
            return Result{!(has(modes, "ANGLE") || has(modes, "HORIZON")), "modes " + pyfmt::repr_list(modes)};
        });
    }
    // Betaflight's disarmed stick commands switch the PID profile, and profiles 0/1 are other
    // frames' tunes with vbat_sag_compensation on (onboard/fc_config dump).
    check("PID profile", true, [&]() {
        if (!st) return Result{false, "no MSP_STATUS"};
        long have = st->pid_profile, want = a.pid_profile;
        if (have == want)
            return Result{true, std::to_string(want + 1) + " in the Configurator (CLI profile " + std::to_string(want) + ")"};
        std::string how = want == 2
                              ? "on the transmitter (mode 2), disarmed and the override switch off: left stick bottom-left "
                                "(throttle low, yaw full left) and right stick full right (roll right) for ~1 s; the FC "
                                "beeps 3 times"
                              : "in the Configurator, or the CLI `profile " + std::to_string(want) + "` then `save`";
        return Result{false, "FC on " + std::to_string(have + 1) + " in the Configurator (CLI profile " + std::to_string(have) +
                                 "), want " + std::to_string(want + 1) + " (CLI " + std::to_string(want) + "); switch " + how};
    });
    if (auto r = h_->rate_curves()) check("rate curves", true, [&]() { return Result{r->first, r->second}; });
    if (auto r = h_->receiver_map()) check("receiver map", true, [&]() { return Result{r->first, r->second}; });
    if (!a.no_override_check) {
        check("mode names", true, [&]() {
            long nb = h_->n_boxes();
            return Result{nb > 0, std::to_string(nb) + " modes from MSP_BOXIDS"};
        });
        check("override switch off", true, [&]() {
            bool on = false;
            for (const std::string& m : modes) {
                std::string up;
                for (char c : m) up.push_back(static_cast<char>(std::toupper(static_cast<unsigned char>(c))));
                if (up.find("OVERRIDE") != std::string::npos) on = true;
            }
            return Result{!on, on ? "ON: flip it off; flipping it on after the arm is the go" : "off"};
        });
        if (a.mask_check != "skip") {
            check("override mask and switches", true, [&]() {
                auto oc = h_->override_cfg();
                if (!oc) return Result{false, "not read"};
                return Result{oc->first, oc->second};
            });
        } else {
            check("override mask and switches", false, [&]() { return Result{false, "not checked (--mask-check skip)"}; });
        }
    }
    if (!armed) {
        // --bench: a transmitter that is off reads RXLOSS, and nothing will arm anyway
        check("arming blockers", !a.bench, [&]() {
            if (!st) return Result{false, "-"};
            bool blocked = false;
            for (const std::string& r : st->arming_disable_reasons)
                if (r != "ARM_SWITCH" && r != "MSP") blocked = true;
            return Result{!blocked, pyfmt::repr_list(st->arming_disable_reasons)};
        });
    }

    std::optional<std::pair<double, double>> rec = h_->attitude();
    check("attitude level", true, [&]() {
        if (!rec) return Result{false, "no attitude"};
        return Result{std::max(std::fabs(rec->first), std::fabs(rec->second)) <= a.level_tol_deg,
                      "roll " + fixed(rec->first, 1) + " pitch " + fixed(rec->second, 1) + " deg"};
    });

    std::optional<Battery> bat = h_->battery();
    check("battery", true, [&]() {
        if (!bat || bat->voltage_v == 0.0) return Result{false, "no battery voltage"};
        double v = bat->voltage_v;
        // --cells pins the count: inferred from the pad voltage, a fresh pack over 25.5 V read as
        // 7S and the in-flight floor became 23.8 V loaded
        bool pinned = a.cells_pinned > 0;
        cells = pinned ? a.cells_pinned : std::max(1L, static_cast<long>(std::ceil(v / 4.25)));
        double per = v / static_cast<double>(cells);
        return Result{per >= a.min_cell_v,
                      fixed(v, 2) + " V, " + std::to_string(cells) + "S" + (pinned ? " (pinned)" : " (inferred)") + ", " +
                          fixed(per, 2) + " V/cell (min " + a.txt("min_cell_v") + " on the pad; no floor in flight)"};
    });
    check("hover throttle", !a.fake, [&]() {
        if (!a.hover_throttle_is_guess) return Result{true, a.txt("hover_throttle") + " (measured)"};
        return Result{false, "GUESS " + fixed(a.hover_throttle, 3) +
                                 ", not measured on this drone: set drones.<name>.hover_throttle (and hover_v_ref) "
                                 "in autonomy.yaml, or give --hover-throttle"};
    });
    check("barometer", false, [&]() {
        return Result{have_baro, have_baro ? "FC reports a baro" : "no baro: altitude from the ESKF only"};
    });
    check("logging", true, [&]() {
        std::optional<double> age = h_->last_pub_age();
        double free = h_->disk_free_gb();
        bool ok = age && *age < 1.0 && free >= a.min_free_gb;
        return Result{ok, "last record " + (age ? pyfmt::repr(round2(*age)) : std::string("None")) + " s ago, " + fixed(free, 1) +
                              " GB free in " + h_->log_base_dir()};
    });
    check("camera", a.camera != "off", [&]() {
        if (a.camera == "off") return Result{false, "off (--camera off)"};
        if (!h_->camera_running())
            return Result{false, "no camera frames: the camera node is still starting (the engines load first), or it failed (see camera_failed)"};
        long f0 = h_->camera_frames();
        h_->check_sleep(1.0);
        long fps = h_->camera_frames() - f0;
        double want = h_->camera_fps();
        return Result{static_cast<double>(fps) >= 0.8 * want,
                      std::to_string(fps) + " frames in 1 s (want " + fixed(want, 0) + ")"};
    });

    // A fresh filter every pass: seed_from_rest resets attitude and gyro bias but not p, v or P,
    // so re-seeding one filter across a long wait let it drift.
    if (armed) {
        check("IMU at rest", false,
              [&]() { return Result{true, "skipped: armed (the level law does not use the estimator)"}; });
        return finish_verdict();
    }
    // the estimator's calls are inside the checks: one that throws HostError is that check's failure, and the next pass asks again
    RestStats stats;
    bool rest_ok = check("IMU at rest", true, [&]() {
        h_->new_estimator();
        stats = h_->rest_window(2.0);
        if (stats.n < 20) return Result{false, std::to_string(stats.n) + " IMU samples in 2 s"};
        double hz = h_->imu_hz();
        double w_deg = pyn::norm3(stats.w_mean.data()) * pyn::RAD_TO_DEG;
        bool a1 = std::fabs(stats.a_norm - G) < 0.5, a2 = stats.a_std < 0.5, a3 = std::fabs(w_deg) < 3.0;
        Result r{a1 && a2 && a3 && hz >= a.min_imu_hz,
                 fixed(hz, 0) + " Hz, |a| " + fixed(stats.a_norm, 2) + " m/s2 (std " + fixed(stats.a_std, 2) + "), |w| " +
                     fixed(w_deg, 2) + " deg/s (min " + a.txt("min_imu_hz") + " Hz)"};
        r.ok_numpy = a1 && a2 && !a3;            // the `and` chain stopped on numpy's comparison
        return r;
    });
    if (rest_ok) {
        check("estimator seeded", true, [&]() {
            SeedResult sd = h_->seed();
            // Name the gravity the seed installed: seed_from_rest adopts |a_rest| when it is within
            // ESKF15_G_SEED_TOL of 9.81, and says nothing when it does.
            std::string g_txt = sd.g_seed ? fixed(*sd.g_seed, 4) + " m/s2 from the seed"
                                          : std::string("9.81 m/s2, the seed was outside ESKF15_G_SEED_TOL");
            return Result{sd.resid < 0.5, "gravity residual " + fixed(sd.resid, 3) + " m/s2, gravity " + g_txt + ", spawn yaw " +
                                              a.txt("spawn_yaw_deg") + " deg, gyro bias " +
                                              deg_round2_list(stats.w_mean.data(), 3) + " deg/s"};
        });
    }
    return finish_verdict();
}

bool SequencerCore::finish_verdict() {
    const Config& a = cfg;
    if (a.native != "off") {
        check("native modules", true, [&]() {
            auto r = h_->native_status();
            return Result{r.first, r.second};
        });
    }
    if (a.native_cuda == "require") {
        // CPU-only is an error on this drone: the status the native check printed must name a device
        check("cuda dense stage", true, [&]() {
            auto r = h_->cuda_status();
            return Result{r.first, r.second};
        });
    }
    if (auto r = h_->gsc_status()) check("GSC ready", true, [&]() { return Result{r->first, r->second}; });
    if (a.pad_camera_height_check)
        check("pad camera height", true, [&]() { return Result{a.pad_camera_height_ok, a.txt("pad_camera_height")}; });
    if (a.fence_box) {
        const auto& b = *a.fence_box;
        check("geofence", true, [&]() {
            return Result{b[0] < 0.0 && 0.0 < b[1] && b[2] < 0.0 && 0.0 < b[3] && b[4] > a.hover_alt,
                          "the course's box: N " + fixed(b[0], 1) + ".." + fixed(b[1], 1) + " m, E " + fixed(b[2], 1) + ".." +
                              fixed(b[3], 1) + " m, " + fixed(b[4], 2) + " m up (the path to the stop +- " + g(a.fence_margin_m) +
                              " m, " + g(a.fence_back_m) + " m behind the start, its top + " + g(a.fence_up_margin_m) +
                              " m), from the pad"};
        });
    } else {
        check("geofence", true, [&]() {
            return Result{a.fence_xy > 0 && a.fence_up > a.hover_alt,
                          "+-" + fixed(a.fence_xy, 0) + " m horizontal, " + fixed(a.fence_up, 1) + " m up, from the pad"};
        });
    }
    bool ok = true;
    for (const Verdict& v : verdict)
        if (v.hard && !v.ok) ok = false;
    report_verdict(ok);
    return ok;
}

// Log the checks whose result changed since the last pass (all of them the first time and
// whenever the verdict flips), so a waiting service does not flood the log.
void SequencerCore::report_verdict(bool ok) {
    std::map<std::string, bool> now_ok;
    for (const Verdict& v : verdict) now_ok[v.name] = v.ok;
    bool flipped = !last_ready || *last_ready != ok;
    for (const Verdict& v : verdict) {
        auto it = verdict_ok.find(v.name);
        if (flipped || it == verdict_ok.end() || it->second != v.ok)
            h_->event("check", std::string(v.ok ? "PASS" : (v.hard ? "FAIL" : "WARN")) + " " + v.name + ": " + v.detail);
    }
    verdict_ok = now_ok;
    if (flipped) {
        std::vector<std::string> fails;
        for (const Verdict& v : verdict)
            if (v.hard && !v.ok) fails.push_back(v.name);
        h_->event("verdict", ok ? std::string("READY") : "not ready: " + pyfmt::repr_list(fails));
    }
    last_ready = ok;
}

}  // namespace seq
