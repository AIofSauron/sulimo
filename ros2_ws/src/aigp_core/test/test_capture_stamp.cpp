// Every gate detection reaches the fusion stamped with its camera CAPTURE time and is applied at that time (the ESKF's
// rewind), whichever producer made it and in whatever order the frames arrive:
//
//   FixAppliedAtCaptureTime     a frame offered 60 ms after its capture: its `mapgate` record carries the capture time
//                               bit for bit, and the filter ends exactly where a filter that fused it in order would
//   ProducersOfferedOldestFirst the primary detector's and GSC's frames handed over later-first: sort_by_capture offers
//                               them oldest first, each record with its own frame's capture time, no out-of-sequence redo
//   NodeStampArithmetic         the detector node's and GSC's t_cap arithmetic agree to the nanosecond, and the
//                               estimator's frame stamp round-trips to the row's own t_cap
//
// The fusion stack is built as ros2_ws/src/aigp_nodes/src/estimator_node.cpp builds it (new_filter(), start_map()) with
// the est section of a real ml_gsc bundle (frodo 0200) hardcoded, and fed the way its on_imu / on_sightings / fuse_pending
// feed it.
//
//   colcon test --packages-select aigp_core --ctest-args -R test_capture_stamp
#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <variant>
#include <vector>

#include "eskf/eskf15_core.hpp"
#include "eskf/estimator.hpp"
#include "eskf/fusion_host.hpp"
#include "eskf/map_fusion.hpp"

namespace mf = eskf::mf;
using eskf::V3;

namespace {

constexpr double T0 = 2000.0;        // the IMU's first sample (s, a monotonic stamp like the board's)
constexpr double IMU_DT = 0.002;     // 500 Hz
constexpr double CAM_DT = -0.022;    // the bundle's cam_dt_s: the image stamp's offset to the exposure's mid-time

double imu_t(long i) { return T0 + static_cast<double>(i) * IMU_DT; }

// ---- the stack ------------------------------------------------------------------------------------------------
struct Stack {
    std::unique_ptr<eskf::Core> e;
    std::unique_ptr<eskf::est::EstimatorCore> est;
    std::unique_ptr<mf::MapFusion> fusion;
    std::unique_ptr<mf::FusionHost> host;
    long next_i = 0;                 // the next IMU sample to feed

    // EstimatorNode::on_imu: a level drone sitting still on the pad, in the FC's raw counts (ACC_1G up its z, no rotation)
    void feed_through(long i_last) {
        for (; next_i <= i_last; ++next_i) {
            bool predicted = false;
            est->on_imu(imu_t(next_i), {0.0, 0.0, 512.0}, {0.0, 0.0, 0.0}, predicted);
        }
    }
    mf::PollOut poll(std::vector<mf::Frame> frames, double now) {
        mf::sort_by_capture(frames);           // EstimatorNode::fuse_pending
        return host->poll(frames, now, "", 1, 0, 0.0);
    }
};

// new_filter(): the bundle's est.eskf, est.consts, est.axes; then PREFLIGHT's rest window and seed (the ~/rest_window and
// ~/seed services), 0.5 s of samples; then start_map() at the engage, with the camera's pitch the file's (pitch_from_file)
// and the start pose in (map_init_set: the drone placed at the origin facing north, gate 1 ahead, where the filter is)
std::unique_ptr<Stack> make_stack() {
    auto s = std::make_unique<Stack>();
    s->e = std::make_unique<eskf::Core>();
    eskf::Core& e = *s->e;
    e.cfg.dt_max = 0.1;
    e.cfg.ab_sanity = 1.0;
    e.cfg.rest_w = 0.02;
    e.cfg.rest_a = 0.15;
    e.cfg.rest_hold_s = 0.5;
    e.cfg.rewind_buf_s = 1.2;
    e.cfg.sigma_zupt = 0.01;
    e.cfg.sigma_lvl = 0.05;
    e.cfg.sigma_gb = 0.002;
    e.cfg.sigma_ab0 = 0.1;
    e.cfg.chi2_95 = {{1, 3.841}, {2, 5.991}, {3, 7.815}};
    e.cfg.chi2_999 = {{1, 10.828}, {2, 13.816}, {3, 16.266}};
    e.ocfg.capts_batch = true;
    e.ocfg.g_from_seed = true;
    e.ocfg.g_seed_tol = 0.3;
    e.ocfg.level_fc_min_dt = 0.1;
    e.ocfg.level_fc_sigma_deg = 10.0;
    e.ocfg.level_fc_in_flight = true;
    e.ocfg.lm_att_couple = 0.0;
    e.ocfg.r5_honest = true;
    e.ocfg.r5_chi2 = 3.841;
    e.ocfg.g_ned0 = V3(0.0, 0.0, 9.81);
    e.envf = [](const std::string&, double dflt) { return dflt; };
    e.euler_integration = false;
    e.second_order = true;
    e.spawn_yaw = 0.0;
    e.set3(e.gyro_scale, V3(1.0, 1.0, 1.0));
    const double P0s[15] = {1.0, 1.0, 1.0, 0.02, 0.02, 0.02, 0.008726646259971648, 0.008726646259971648,
                            0.17453292519943295, 0.1, 0.1, 0.1, 0.001, 0.001, 0.001};
    eskf::M15 P0 = eskf::M15::Zero();
    for (int i = 0; i < 15; ++i) P0(i, i) = P0s[i] * P0s[i];
    e.reset_core(V3::Zero(), V3::Zero(), eskf::euler_to_quat(0.0, 0.0, e.spawn_yaw), P0);
    e.sigma_a = 0.0624;
    e.sigma_w = 0.00624;
    e.sigma_aw = 0.002;
    e.sigma_ww = 0.0001;
    e.sigma_prw = 0.0;
    e.sigma_prw_z_scale = 1.0;
    e.sigma_aw_z_scale = 1.0;
    e.sigma_ab0_z_scale = 3.0;
    e.set3(e.accel_scale, V3(0.99742, 0.9992, 1.00024));
    e.dsa_valid = false;
    e.set3(e.g_ned, e.ocfg.g_ned0);
    e.scope = eskf::Core::Scope();
    e.t_reset_us = eskf::TUs::none();
    e.n_stale = 0;
    e.has_g_seed = false;
    eskf::M3 axes;
    axes << 1.0, 0.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, -1.0;
    eskf::est::Consts c;
    c.g = 9.80665;
    c.acc_1g = 512.0;
    c.gyro_per_dps = 16.4;
    c.pad_update_min_dt = 0.02;
    c.imu_lag_s = 0.0;                         // ESKF15_IMU_LAG_S, ESKF15_ACC_LAG_S: 0 in the bundle
    c.acc_lag_s = 0.0;
    s->est = std::make_unique<eskf::est::EstimatorCore>(e, axes, c);

    s->est->rest_begin();                      // PREFLIGHT: the rest window, then the seed
    s->feed_through(249);
    const eskf::est::RestStats rs = s->est->rest_end();
    s->est->seed(rs.a_mean, &rs.w_samples, 0.0);
    s->est->on_pad = true;                     // the sequencer's on_pad (the pad ZUPT when not at rest)

    std::vector<mf::Gate> gates;
    const struct {
        int id;
        const char* label;
        double p[3], a[3];
    } G[] = {
        {0, "1", {7.2097, 0.9612, -1.3772}, {0.9999954397855912, -0.0030200013281591266, 0.0}},
        {1, "2", {16.7068, 2.7338, -1.3924}, {0.9999985787021874, 0.0016859992896911778, 0.0}},
        {2, "3", {23.4829, 10.0852, -1.3918}, {-0.011216001106879163, 0.9999370986812972, 0.0}},
        {3, "4", {16.371, 18.9017, -1.3762}, {-0.9999639932542429, 0.008485999942753446, 0.0}},
        {4, "5", {7.497, 18.1596, -1.3963}, {-0.9418477472533072, -0.3360399098230302, 0.0}},
        {5, "6", {2.6179, 10.2856, -1.418}, {0.00027099999004874504, 0.999999963279502, 0.0}},
        {6, "7", {-4.3634, 19.1517, -1.4226}, {-0.9999283449628394, 0.011971004129847501, 0.0}},
        {7, "8", {-11.6012, 16.3445, -1.3832}, {-0.8944025896580242, -0.44726279480079667, 0.0}},
        {8, "9t", {-16.6685, 10.0225, -4.0594}, {-0.9993235714896448, 0.036774984230871756, 0.0}},
        {9, "9b", {-16.6919, 10.0268, -1.3606}, {0.99932360823924, -0.03677398558364436, 0.0}},
        {10, "10", {-5.8209, 2.1763, -1.4218}, {0.9992567114896477, -0.0385489888699448, 0.0}},
    };
    for (const auto& g : G) {
        mf::Gate x;
        x.gate_id = g.id;
        x.label = g.label;
        x.p = V3(g.p[0], g.p[1], g.p[2]);
        x.axis = V3(g.a[0], g.a[1], g.a[2]);
        gates.push_back(x);
    }
    mf::NoiseCfg nz;
    nz.k_r = 0.03;
    nz.r_floor = 0.041;
    nz.k_t = 0.02;
    nz.t_floor = 0.011;
    nz.map_sigma = 0.5;
    nz.bearing_sigma_r = 50.0;
    nz.bearing_t_scale = 3.0;
    nz.normal_sigma_deg = 5.0;
    nz.fit_sigma = true;
    nz.px_safety = 3.5;
    nz.pose_cov = false;
    nz.has_map_hv = true;
    nz.map_h = 0.06;
    nz.map_v = 0.027;
    nz.bearing_t_floor = 0.2;
    nz.row_cov = true;
    mf::RelocCfg rl;                           // the bundle's: the struct's defaults, snap off
    rl.n_snap = 0;
    rl.prior_k = 0.0;
    rl.yaw_from_filter = false;
    mf::Settings st;
    st.att_couple = 1.0;
    st.tau_c = 0.0;
    st.view_corr = false;
    st.assoc_conf = 0.99;
    st.assoc_margin = 5.0;
    st.assoc_normal_deg = 8.0;
    st.bearing_margin = 10.0;
    st.normal_tilt_max_deg = 20.0;
    st.lost_sigma_m = 6.0;
    st.joint = true;
    st.bearing_only = true;
    st.snap = false;
    st.sigma_p0 = 0.5;
    st.sigma_v0 = 1.0;
    st.max_cands = 3;
    st.max_joint = 4;
    st.normal_max_range_m = 6.0;
    st.sigma_y0 = 0.17453292519943295;
    st.bearing_range_ratio = 0.0;
    st.near_field_m = 2.0;
    st.point_mid = true;
    st.capture_epochs = true;                  // each capture epoch its own rewind, oldest first
    st.oosm_s = 0.15;                          // the out-of-sequence window
    st.partial = true;
    st.alias_consider = true;
    st.stack_kind_assoc = true;
    st.partial_map_sigma = 0.055;
    st.has_map_sigma_hv = true;
    st.map_sigma_h = 0.06;
    st.map_sigma_v = 0.027;
    st.partial_corr_tau_s = 0.454;
    st.partial_corr_eta = 0.25;
    s->fusion = std::make_unique<mf::MapFusion>(gates, nz, rl, st, V3(0.12, 0.02, 0.013));
    mf::HostCfg hc;
    hc.init_gate = "1";
    hc.camera_pitch_pad = true;
    hc.no_start_pose_check = false;
    hc.reloc_snap = false;
    hc.pad_pitch_frames = 15;
    hc.gate_latch_k = 10;
    hc.pad_pitch_max_deg = 10.0;
    hc.pad_pitch_iqr_deg = 0.5;
    hc.pad_pitch_mount_deg = 0.0;
    hc.pad_camera_height = 0.085;
    hc.camera_tilt_rad = 0.0;
    hc.start_max_back_m = 2.0;
    hc.start_max_ne_m = 1.5;
    hc.start_max_d_m = 0.3;
    hc.start_max_heading_deg = 10.0;
    hc.gate_lost_s = 3.0;
    s->host = std::make_unique<mf::FusionHost>(hc, s->fusion.get(), s->e.get());
    s->host->clock = [] { return 0.0; };       // offer_ms only; a fixed clock keeps the runs identical
    s->feed_through(1000);                     // 1.5 s of predicts: the rewind buffer full (1.2 s)
    s->host->start(imu_t(1000));
    s->host->pitch_from_file();
    s->host->map_init_set = true;
    return s;
}

// One ranged sighting of gate 1 (7.2 m ahead) as a detector publishes it, 3 cm off where the filter puts the gate so the
// fix moves the state. A mid-plane method (map_fusion.solves_mid_plane), as the estimator node marks it.
mf::Sighting sighting(double t_cap, const std::string& method) {
    mf::Sighting x;
    x.t_cap = t_cap;
    x.frame = 0;
    x.pos_body = V3(7.2097 + 0.03, 0.9612 - 0.02, -1.3772 + 0.01);
    x.has_normal = false;
    x.range_trusted = true;
    x.reproj_px = std::nan("");
    x.area_px = 900.0;
    x.method = method;
    x.opening_center = true;
    x.mid = mf::solves_mid_plane(x.method, false);
    return x;
}

mf::Frame frame(double frame_t_cap, double row_t_cap, const std::string& method) {
    mf::Frame f;
    f.t_cap = frame_t_cap;
    f.det_ms = 20.0;
    f.ss.push_back(sighting(row_t_cap, method));
    return f;
}

std::vector<const mf::LogRecord*> mapgate(const mf::PollOut& out) {
    std::vector<const mf::LogRecord*> v;
    for (const mf::LogRecord& r : out.records)
        if (r.topic == "mapgate") v.push_back(&r);
    return v;
}
double rec_t(const mf::LogRecord& r) { return std::get<double>(r.values.at(0)); }
std::string rec_status(const mf::LogRecord& r) { return std::get<std::string>(r.values.at(1)); }
bool rec_accepted(const mf::LogRecord& r) { return std::get<int64_t>(r.values.at(3)) == 1; }

bool same_bits(const double* a, const double* b, size_t n) { return std::memcmp(a, b, n * sizeof(double)) == 0; }
bool same_state(const eskf::Core& a, const eskf::Core& b) {
    return same_bits(a.p.r(), b.p.r(), 3) && same_bits(a.v.r(), b.v.r(), 3) && same_bits(a.q.r(), b.q.r(), 4) &&
           same_bits(a.ab.r(), b.ab.r(), 3) && same_bits(a.wb.r(), b.wb.r(), 3) && same_bits(a.P.r(), b.P.r(), 225) &&
           a.t_us.eq_int(b.t_us.to_int());
}
bool same_snap(const eskf::Snap& a, const eskf::Snap& b) {
    return a.t_us == b.t_us && same_bits(a.p.data(), b.p.data(), 3) && same_bits(a.v.data(), b.v.data(), 3) &&
           same_bits(a.q.data(), b.q.data(), 4) && same_bits(a.ab.data(), b.ab.data(), 3) &&
           same_bits(a.wb.data(), b.wb.data(), 3) && same_bits(a.P.data(), b.P.data(), 225) && a.pads.size() == b.pads.size();
}
long snap_index(const eskf::Core& e, int64_t t_us) {
    for (size_t i = 0; i < e.buf.size(); ++i)
        if (e.buf[i].t_us == t_us) return static_cast<long>(i);
    return -1;
}

// ---- the nodes' stamp arithmetic (builtin_interfaces is not an aigp_core dependency): the one-liners of
// ros2_ws/src/aigp_nodes/include/aigp_nodes/common.hpp, stamp_of / time_of / ns_of, statement for statement
struct Stamp {
    int32_t sec = 0;
    uint32_t nanosec = 0;
};
Stamp stamp_of(double t) {
    Stamp s;
    const double f = std::floor(t);
    s.sec = static_cast<int32_t>(f);
    s.nanosec = static_cast<uint32_t>(std::llround((t - f) * 1e9));
    if (s.nanosec >= 1000000000u) {
        s.sec += 1;
        s.nanosec -= 1000000000u;
    }
    return s;
}
double time_of(const Stamp& s) { return static_cast<double>(s.sec) + static_cast<double>(s.nanosec) * 1e-9; }
int64_t ns_of(const Stamp& s) { return static_cast<int64_t>(s.sec) * 1000000000LL + static_cast<int64_t>(s.nanosec); }

// gate_detector_node.cpp on_image: the row's t_cap, and the SightingArray's header = header(t_cap)
double det_t_cap(const Stamp& img) { return time_of(stamp_of(time_of(img) + CAM_DT)); }
// gsc_node.cpp on_image: stamp_ns and the row's t_cap; the SightingArray's header is stamp_ns split in sec / nanosec
int64_t gsc_stamp_ns(const Stamp& img) { return ns_of(img) + std::llround(CAM_DT * 1e9); }
double gsc_t_cap(int64_t stamp_ns) { return static_cast<double>(stamp_ns) * 1e-9; }
Stamp gsc_header(int64_t stamp_ns) {
    Stamp s;
    s.sec = static_cast<int32_t>(stamp_ns / 1000000000LL);
    s.nanosec = static_cast<uint32_t>(stamp_ns % 1000000000LL);
    return s;
}

}  // namespace

// A frame captured at T reaches the fusion 60 ms later (now = T + 0.06 s, the filter has predicted 29 more IMU samples).
//
// Stack A: IMU through now, then the frame (what the estimator does).
// Stack B: IMU only through the capture's epoch, then the same frame, then the rest of the IMU: the fix fused IN ORDER.
// The rewind (eskf15_core.cpp rewind_begin) restores the buffered snapshot NEAREST the capture, fuses there, then replays
// the buffered IMU samples (and the pad updates made at them) through predict. B fuses at that same snapshot epoch with
// nothing to replay and then predicts the same samples itself, so if -- and only if -- A applied the fix at the capture's
// epoch, A and B end bit for bit equal: every state, P, and every snapshot of the rewind buffer. Bitwise equality is exact
// and robust here because the replay calls predict with the very a, w, dt and stamp the live path used, and the rest /
// ZUPT decisions depend only on the IMU, never on the state. Stack C (the same frame stamped at the newest sample: what a
// fusion without the rewind would do) must differ, or the equality would prove nothing.
//
// T is put 300 us before an IMU sample so the snap is visible: the fix lands on that sample's snapshot (the nearer one),
// 0.3 ms after the true capture -- the rewind's resolution is the IMU period, at most half of it (1 ms at 500 Hz).
TEST(CaptureStamp, FixAppliedAtCaptureTime) {
    const long i_k = 1220, i_now = 1249;       // the snapshot the capture snaps to; the newest sample before now
    const double T = imu_t(i_k) - 300e-6;
    const double now = T + 0.06;
    ASSERT_LE(imu_t(i_now), now);
    ASSERT_GT(imu_t(i_now + 1), now);

    auto A = make_stack();
    A->feed_through(i_now);
    const int64_t t_us_k = static_cast<int64_t>(imu_t(i_k) * 1e6);          // estimator.cpp: int(t * 1e6)
    const long k = snap_index(*A->e, t_us_k);
    ASSERT_GT(k, 0);
    const int64_t cap_us = static_cast<int64_t>(std::nearbyint(T * 1e6));  // map_fusion.cpp offer's epoch
    // the snap: the snapshot nearest the capture is k, 0.3 ms after it (the one before is 1.7 ms before it)
    EXPECT_LT(A->e->buf[k - 1].t_us, cap_us);
    EXPECT_GT(t_us_k, cap_us);
    EXPECT_LT(t_us_k - cap_us, cap_us - A->e->buf[k - 1].t_us);
    EXPECT_NEAR(static_cast<double>(t_us_k - cap_us), 300.0, 1.0);
    const eskf::Snap before_k1 = A->e->buf[k - 1], before_k = A->e->buf[k];

    const mf::PollOut outA = A->poll({frame(T, T, "v2+amodal+pnp+head")}, now);
    const auto recA = mapgate(outA);
    ASSERT_EQ(recA.size(), 1u);
    // the record carries the capture time, bit for bit (not now, not a re-stamp)
    const double tA = rec_t(*recA[0]);
    EXPECT_EQ(std::memcmp(&tA, &T, sizeof T), 0) << "mapgate t_cap " << tA << " vs T " << T;
    EXPECT_TRUE(rec_accepted(*recA[0])) << rec_status(*recA[0]);
    EXPECT_EQ(rec_status(*recA[0]).rfind("redo:", 0), std::string::npos);
    // the rewind's epoch: the snapshot the capture snapped to took the fix (its anchor write-back), the one before did not
    EXPECT_TRUE(same_snap(A->e->buf[k - 1], before_k1));
    EXPECT_FALSE(same_snap(A->e->buf[k], before_k));

    auto B = make_stack();
    B->feed_through(i_k);
    const mf::PollOut outB = B->poll({frame(T, T, "v2+amodal+pnp+head")}, imu_t(i_k));
    ASSERT_EQ(mapgate(outB).size(), 1u);
    EXPECT_TRUE(rec_accepted(*mapgate(outB)[0]));
    B->feed_through(i_now);

    EXPECT_TRUE(same_state(*A->e, *B->e)) << "the fix was not applied at its capture's epoch";
    ASSERT_EQ(A->e->buf.size(), B->e->buf.size());
    for (size_t i = 0; i < A->e->buf.size(); ++i) EXPECT_TRUE(same_snap(A->e->buf[i], B->e->buf[i])) << "snapshot " << i;

    auto C = make_stack();
    C->feed_through(i_now);
    const double t_newest = imu_t(i_now);
    const mf::PollOut outC = C->poll({frame(t_newest, t_newest, "v2+amodal+pnp+head")}, now);
    ASSERT_EQ(mapgate(outC).size(), 1u);
    EXPECT_TRUE(rec_accepted(*mapgate(outC)[0]));
    EXPECT_FALSE(same_state(*A->e, *C->e)) << "fused at now and at the capture gave the same filter: the check is blind";
    const V3 pa = A->e->get3(A->e->p), pc = C->e->get3(C->e->p);
    std::printf("[capture_stamp] snap %lld us (capture %lld us -> snapshot %lld us); |p(at capture) - p(at now)| %.3e m\n",
                static_cast<long long>(t_us_k - cap_us), static_cast<long long>(cap_us), static_cast<long long>(t_us_k),
                (pa - pc).norm());
}

// Two producers, one poll: the primary detector's frame of the camera frame after GSC's arrives FIRST (GSC is slower).
// The estimator node sorts every poll's frames (sort_by_capture); offered oldest first each is fused at its own capture
// epoch without an out-of-sequence redo. The stamps are made exactly as the two nodes make them (NodeStampArithmetic).
TEST(CaptureStamp, ProducersOfferedOldestFirst) {
    const Stamp img_gsc{2002, 380123457}, img_main{2002, 413456789};   // two camera frames 33 ms apart
    const int64_t gsc_ns = gsc_stamp_ns(img_gsc);
    const double gsc_row = gsc_t_cap(gsc_ns), gsc_frame = time_of(gsc_header(gsc_ns));
    const double main_row = det_t_cap(img_main), main_frame = time_of(stamp_of(main_row));
    ASSERT_LT(gsc_row, main_row);
    const double now = 2002.4485;
    const long i_now = static_cast<long>(std::floor((now - T0) / IMU_DT));
    auto arrived = [&] {                       // in arrival order: the later capture first
        return std::vector<mf::Frame>{frame(main_frame, main_row, "v2+amodal+pnp+head"),
                                      frame(gsc_frame, gsc_row, "amodal+gsc+k3")};
    };

    auto A = make_stack();
    A->feed_through(i_now);
    std::vector<mf::Frame> sorted = arrived();
    mf::sort_by_capture(sorted);
    ASSERT_EQ(sorted.size(), 2u);
    EXPECT_EQ(sorted[0].t_cap, gsc_frame);
    EXPECT_EQ(sorted[1].t_cap, main_frame);
    const mf::PollOut out = A->poll(arrived(), now);
    const auto rec = mapgate(out);
    ASSERT_EQ(rec.size(), 2u);
    // oldest first, each record with its OWN row's t_cap, bit for bit (and its frame's to the nanosecond)
    const double t0 = rec_t(*rec[0]), t1 = rec_t(*rec[1]);
    EXPECT_LT(t0, t1);
    EXPECT_EQ(std::memcmp(&t0, &gsc_row, sizeof t0), 0);
    EXPECT_EQ(std::memcmp(&t1, &main_row, sizeof t1), 0);
    EXPECT_NEAR(t0, gsc_frame, 1e-9);
    EXPECT_NEAR(t1, main_frame, 1e-9);
    EXPECT_EQ(std::get<std::string>(rec[0]->values.at(5)), "amodal+gsc+k3");
    EXPECT_EQ(std::get<std::string>(rec[1]->values.at(5)), "v2+amodal+pnp+head");
    for (const auto* r : rec) {
        EXPECT_TRUE(rec_accepted(*r)) << rec_status(*r);
        EXPECT_NE(rec_status(*r), "late");
        EXPECT_EQ(rec_status(*r).rfind("redo:", 0), std::string::npos) << rec_status(*r);
    }
    EXPECT_EQ(A->fusion->n_oosm, 0);
    EXPECT_EQ(A->fusion->n_redo, 0);
    EXPECT_EQ(A->fusion->n_late, 0);

    // the same two frames offered as they arrived (no sort): the earlier capture comes after a fix already fused at the
    // later one, so the fusion must redo the later one (out of sequence) -- the work the sort spares. Both end fused at
    // their own epochs either way.
    auto U = make_stack();
    U->feed_through(i_now);
    std::vector<mf::Frame> raw = arrived();
    const mf::PollOut outU = U->host->poll(raw, now, "", 1, 0, 0.0);
    const auto recU = mapgate(outU);
    ASSERT_EQ(recU.size(), 3u);
    EXPECT_EQ(rec_t(*recU[0]), main_row);
    EXPECT_EQ(rec_t(*recU[1]), gsc_row);
    EXPECT_EQ(rec_status(*recU[2]).rfind("redo:", 0), 0u) << rec_status(*recU[2]);
    EXPECT_EQ(rec_t(*recU[2]), main_row);
    EXPECT_EQ(U->fusion->n_oosm, 1);
    EXPECT_EQ(U->fusion->n_redo, 1);
}

// The stamp arithmetic of the two producers, over realistic monotonic stamps (2000..3000 s, nanosecond fractions):
//  * the detector node's t_cap = time_of(stamp_of(time_of(stamp) + cam_dt)) and GSC's stamp_ns = ns(stamp) +
//    llround(cam_dt * 1e9) are the SAME integer nanosecond, and their doubles agree within 1 ns;
//  * the detector's frame stamp (the SightingArray header = header(t_cap)) read back by the estimator (time_of) is the
//    very double in each Sighting.t_cap, bit for bit, so frame and row epochs match;
//  * GSC's frame stamp (its header is stamp_ns split, read back with time_of) is bit for bit the detector's for the same
//    image, while GSC's row t_cap (stamp_ns * 1e-9) is a different rounding of the same nanosecond: up to 1 ulp off its
//    frame (and off the detector's row). Within 1 ns always; the microsecond capture epoch the fusion groups rows by
//    (nearbyint(t_cap * 1e6)) differs only when the nanosecond is a half-microsecond tie (ns % 1000 == 500), by 1 us.
TEST(CaptureStamp, NodeStampArithmetic) {
    uint64_t x = 88172645463325252ull;         // xorshift64: a fixed spread of nanosecond fractions
    long n = 0, gsc_row_ulp = 0, epoch_split = 0;
    std::vector<uint32_t> edge = {0u, 1u, 499u, 500u, 501u, 21999999u, 22000000u, 22000001u, 999999999u, 999999500u};
    for (int32_t sec = 2000; sec <= 3000; ++sec) {
        std::vector<uint32_t> fr = edge;
        for (int j = 0; j < 200; ++j) {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            fr.push_back(static_cast<uint32_t>(x % 1000000000ull));
        }
        for (uint32_t nsec : fr) {
            const Stamp img{sec, nsec};
            ++n;
            const double t_det = det_t_cap(img);
            const int64_t ns_gsc = gsc_stamp_ns(img);
            const double t_gsc = gsc_t_cap(ns_gsc);
            ASSERT_EQ(ns_of(stamp_of(t_det)), ns_gsc) << sec << "." << nsec;
            ASSERT_LE(std::fabs(t_det - t_gsc), 1e-9) << sec << "." << nsec;
            // the detector: frame t_cap (time_of(header(t_cap).stamp)) == row t_cap, bit for bit
            const double det_frame = time_of(stamp_of(t_det));
            ASSERT_EQ(std::memcmp(&det_frame, &t_det, sizeof t_det), 0) << sec << "." << nsec;
            // GSC: its frame stamp is the detector's, bit for bit; its row within 1 ns of both
            const double gsc_frame = time_of(gsc_header(ns_gsc));
            ASSERT_EQ(std::memcmp(&gsc_frame, &t_det, sizeof t_det), 0) << sec << "." << nsec;
            ASSERT_LE(std::fabs(gsc_frame - t_gsc), 1e-9);
            if (t_gsc != gsc_frame) ++gsc_row_ulp;
            const int64_t ep_row = static_cast<int64_t>(std::nearbyint(t_gsc * 1e6));
            const int64_t ep_frame = static_cast<int64_t>(std::nearbyint(gsc_frame * 1e6));
            if (ep_row != ep_frame) {
                ++epoch_split;
                ASSERT_EQ(ns_gsc % 1000, 500) << sec << "." << nsec;
                ASSERT_EQ(std::llabs(ep_row - ep_frame), 1);
            }
        }
    }
    std::printf("[capture_stamp] %ld stamps: GSC row t_cap 1 ulp off its frame's in %ld; the us epoch split in %ld (ns%%1000 == 500 ties)\n",
                n, gsc_row_ulp, epoch_split);
}
