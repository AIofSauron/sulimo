// sim_node -- the topic-level simulator (stage R3 of docs/architecture/cpp-port-and-ros2.md): it
// REPLACES the FC link and the camera, it does not fool them. It publishes what fc_link publishes
// (/fc/imu, /fc/attitude, /fc/altitude, /fc/status, /fc/rc, /fc/battery, /fc/link), consumes
// /cmd/sticks, and emulates Betaflight in ANGLE mode with a scripted pilot on the transmitter:
//
//   plant     `plant:=auto` (the default): the quadcopter when the bundle carries one
//             (sim.plant: a run with --drone and a tools/ros2/plant/<drone>.yaml), else the toy.
//             quad: native/sim/quad_plant.hpp, a rigid body with four rotors flown by Betaflight
//             4.4's ANGLE mode with the drone's FC gains, stepped at 1 kHz; a gate's frame is
//             solid, and a strike is an event (`strike`) after which its motors stop.
//             toy: a rigid body in NED/FRD. ANGLE mode: roll and pitch follow the stick x the level
//             limit through a first-order lag; yaw rate is the stick through the FC's rate curve;
//             thrust is g x (throttle / hover throttle)^exp along body -z, with a linear drag.
//             On the ground it does not sink. (seqlib/fakes.py's FakeLink is the same thrust law
//             on the vertical axis only; this one moves in three.) The regression cases fly it.
//   fc        `fc:=model` (the default): the FC above is this node's (the quad's hand-written
//             Betaflight, or the toy's lag). `fc:=betaflight`: a real Betaflight 4.4.3, its SITL
//             build (tools/betaflight/), flies the quadcopter: this node sends it the plant's IMU
//             and pose each step and takes its motor outputs (native/sim/bf_sitl.hpp), plays the
//             pilot's radio on its receiver port as CRSF, and publishes no /fc/* topic and takes
//             no /cmd/sticks -- the real fc_link_node talks MSP to the SITL (tcp:127.0.0.1:5762).
//             No faults (they act on this node's link). sim.launch.py fc:=betaflight starts all three.
//             `lockstep:=true` (with plant_file:=, the SITL of build_sitl.sh --lockstep): one state packet is one
//             tick of Betaflight's 8 kHz gyro, and this node is the clock: it steps the plant and the SITL tick by
//             tick, `time_scale` x real time at most, and publishes the plant's time as /clock (the graph runs
//             use_sim_time). A stall of the host stops the whole graph's time instead of starving the FC. This
//             node is then also the FC link -- fc_link's own cores on the plant's clock: PollSched's polls, TxCore's
//             RC stream as MSP_SET_RAW_RC, the codec, fc_topics.hpp's /fc/* -- and fc_link_node does not run.
//   radio     ARM on AUX1, MSP OVERRIDE on AUX5, as the fake FC: with override on, the channels
//             in the mask are the Jetson's sticks, the rest the pilot's (centred, throttle low).
//   pilot     seqlib.fakes.FakePilot's scripts (`pilot` parameter: normal, handback, ...), each
//             rule fired once per entry into a phase (/seq/phase).
//   sensors   the IMU as the FC's raw counts in board axes with its at-rest and motors-running
//             noise, the attitude as Betaflight reports it (pitch nose-down positive), the
//             barometer, a 4S pack.
//   vision    `vision:=map`: the map's openings seen from the TRUE pose, 30 Hz, 1 % range noise,
//             0.1 s late, as /vision/sightings (seqlib.fakes.FakeMapGateSource, from the truth
//             instead of the estimate, so the estimator is really closed-loop here).
//             `vision:=corners` (sim only, 2026-10-14): the eight corners of every gate projected
//             from the TRUE pose through a drone's calibrated camera (`camera_file`, the mount's tilt
//             `camera_tilt_deg`, the detector's tap `camera_tap_width`), the ones outside the picture
//             or behind a nearer gate's members dropped, `corner_noise_px` of noise, and the STACK'S
//             PnP on them (native/sim/corner_sensor.hpp): `vision_fps` frames a second, delivered
//             `vision_latency_s` after their capture; /sim/corner_views says what each frame saw.
//             `vision:=none`: none (a camera and the detector node provide them: Gazebo).
//   truth     /sim/truth (EstimatorState layout) for a viewer and for Gazebo's pose.
//   motors    /sim/motors (fc:=betaflight), every 1 ms step: t on the sim clock, the SITL's four
//             outputs 0..1, the true body rates FRD rad/s, the four thrusts N (FR RR RL FL).
//   truth     /sim/truth (EstimatorState layout; w_body = the body rates, FRD rad/s, which the camera
//             stage moves the picture with over its rolling shutter and exposure) for a viewer and for
//             Gazebo's pose, `truth_hz` a second (50); /sim/plant (Float64MultiArray, `plant_hz`, 0 =
//             off): the quad's state, its four thrusts against their ceiling, the sticks it flew.
//   stream    the RC stream is fc_link's own transmitter core (fl::TxCore): the clamp, the
//             stale-command neutralise and the stall guard behave as on the serial link.
//   faults    `fault:=kind:phase:after_s[:seconds|key]`, the regression cases' faults
//             (tools/replay/cases.yaml): link_loss (the link's fatal error from then on),
//             link_silent (no reply for `seconds`), stall (the control loop blocks: the
//             sequencer's test hook), key (the operator's key).
#include <deque>
#include <map>
#include <random>

#include "aigp_msgs/msg/estimator_state.hpp"
#include "aigp_msgs/msg/fc_altitude.hpp"
#include "aigp_msgs/msg/fc_attitude.hpp"
#include "aigp_msgs/msg/fc_battery.hpp"
#include "aigp_msgs/msg/fc_link.hpp"
#include "aigp_msgs/msg/fc_rc.hpp"
#include "aigp_msgs/msg/fc_status.hpp"
#include "aigp_msgs/msg/imu_sample.hpp"
#include "aigp_msgs/msg/phase_event.hpp"
#include "aigp_msgs/msg/sighting_array.hpp"
#include "aigp_msgs/msg/stick_command.hpp"
#include "aigp_nodes/common.hpp"
#include "aigp_nodes/fc_topics.hpp"
#include <rosgraph_msgs/msg/clock.hpp>
#include <std_msgs/msg/float64.hpp>
#include <std_msgs/msg/float64_multi_array.hpp>
#include <std_msgs/msg/string.hpp>

#include "aigp_msgs/msg/sequencer_status.hpp"
#include "aigp_nodes/rate_level.hpp"
#include "control/control_core.hpp"
#include "fc_link/fc_link_core.hpp"
#include "sim/bf_sitl.hpp"
#include "sim/plant.hpp"
#include "sim/plant_file.hpp"
#include "sim/corner_sensor.hpp"
#include "sim/disturbance.hpp"
#include "sim/quad_plant.hpp"
#include "sim/sensors/imu.hpp"

using namespace aigp;
using std::placeholders::_1;

namespace {

const double G = 9.80665, ACC_1G = 512.0, GYRO_PER_DPS = 16.4, PI = 3.141592653589793;
const double QUAD_DT = 0.001;                         // s: the quadcopter's step, whatever the timer's
const double RADIO_HZ = 150.0;                        // fc:=betaflight: the CRSF frames to its receiver (CRSF 150 Hz)
const double LOCKSTEP_DT = 1.0 / 8000.0;              // lockstep:=true: one tick of Betaflight's gyro (gyro_hz 8 kHz)
const double LOCKSTEP_LINK_S = 0.010;                 // lockstep:=true: the radio link's delay the SITL lacks (open_lockstep)
const double POLL_TIMEOUT_S = 0.05;                   // lockstep:=true: a poll's reply timeout (fc_link_node's PollThread)

double num(const YAML::Node& n, const char* key) { return n[key].as<double>(); }

// the bundle's sim.plant (tools/ros2/bundle.py _plant) as the plant's own structs
aigp::sim::Airframe airframe_of(const YAML::Node& a) {
    aigp::sim::Airframe af;
    af.mass_kg = num(a, "mass_kg"), af.arm_m = num(a, "arm_m");
    af.ixx = num(a, "ixx"), af.iyy = num(a, "iyy"), af.izz = num(a, "izz");
    af.yaw_torque_m = num(a, "yaw_torque_m"), af.rot_damping = num(a, "rot_damping");
    af.twr = num(a, "twr"), af.radius_m = num(a, "radius_m");
    af.hover_throttle = num(a, "hover_throttle"), af.thrust_exp = num(a, "thrust_exp");
    af.v_ref = num(a, "v_ref"), af.v_exp = num(a, "v_exp"), af.motor_tau_s = num(a, "motor_tau_s");
    af.drag_kq = num(a, "drag_kq"), af.drag_dz = num(a, "drag_dz");
    af.drag_kl = a["drag_kl"] ? num(a, "drag_kl") : 0.0;          // bundles before 2026-10-14 carry none
    af.cells = a["cells"].as<int>();
    af.cell_v_rest = num(a, "cell_v_rest"), af.cell_v_empty = num(a, "cell_v_empty");
    af.r_int = num(a, "r_int"), af.i_hover = num(a, "i_hover"), af.i_idle = num(a, "i_idle");
    af.capacity_ah = num(a, "capacity_ah");
    if (a["rpm_hover"]) af.rpm_hover = num(a, "rpm_hover");     // only Betaflight's dynamic idle reads it
    return af;
}

aigp::sim::Betaflight betaflight_of(const YAML::Node& f) {
    aigp::sim::Betaflight fc;
    fc.level_limit_deg = num(f, "level_limit_deg"), fc.level_strength = num(f, "level_strength");
    for (size_t k = 0; k < 3; ++k) {
        fc.p[k] = f["p"][k].as<double>();
        fc.i[k] = f["i"][k].as<double>();
        fc.d[k] = f["d"][k].as<double>();
    }
    fc.min_check = num(f, "min_check"), fc.idle = num(f, "idle");
    fc.yaw_rc_rate = num(f, "yaw_rc_rate"), fc.yaw_srate = num(f, "yaw_srate"), fc.yaw_expo = num(f, "yaw_expo");
    // Betaflight 4.4.3's throttle path and mixer (quad_plant.hpp, 2026-10-14 evening): a bundle without a term
    // flies it off, the plant it was made for
    auto opt = [&f](const char* key, double& x) {
        if (f[key]) x = num(f, key);
    };
    auto flag = [&f](const char* key, bool& x) {
        if (f[key]) x = f[key].as<bool>();
    };
    flag("throttle_curve", fc.throttle_curve), opt("thr_mid", fc.thr_mid), opt("thr_expo", fc.thr_expo);
    opt("thrust_linear", fc.thrust_linear);
    opt("tpa_rate", fc.tpa_rate), opt("tpa_breakpoint", fc.tpa_breakpoint), flag("tpa_pd", fc.tpa_pd);
    flag("airmode", fc.airmode), opt("airmode_start_pct", fc.airmode_start_pct);
    opt("dyn_idle_min_rpm", fc.dyn_idle_min_rpm), opt("dyn_idle_p", fc.dyn_idle_p), opt("dyn_idle_i", fc.dyn_idle_i);
    opt("dyn_idle_d", fc.dyn_idle_d), opt("dyn_idle_max_increase", fc.dyn_idle_max_increase);
    return fc;
}

// The bundle's sim.plant.realism (quad_plant.hpp Realism, 2026-10-16): every key optional, every term off unless the bundle
// switches it on; a key the plant does not read throws at construction (the simulator's PREFLIGHT)
aigp::sim::Realism realism_of(const YAML::Node& r) {
    aigp::sim::Realism x;
    if (!r || r.IsNull()) return x;
    std::map<std::string, double*> num_keys = {
        {"rotor_drag_exp", &x.rotor_drag_exp}, {"rotor_height_m", &x.rotor_height_m}, {"prop_radius_m", &x.prop_radius_m},
        {"air_density", &x.air_density}, {"blade_solidity", &x.blade_solidity}, {"lift_slope", &x.lift_slope},
        {"inflow_gain", &x.inflow_gain}, {"vortex_ring_depth", &x.vortex_ring_depth}, {"inflow_min", &x.inflow_min},
        {"inflow_max", &x.inflow_max}, {"ground_gain", &x.ground_gain}, {"spool_down_ratio", &x.spool_down_ratio},
        {"rotor_inertia_kgm2", &x.rotor_inertia_kgm2}, {"rc_setpoint_hz", &x.rc_setpoint_hz}, {"rc_throttle_hz", &x.rc_throttle_hz},
        {"gyro_lpf1_hz", &x.gyro_lpf1_hz}, {"gyro_lpf2_hz", &x.gyro_lpf2_hz}, {"dterm_lpf1_min_hz", &x.dterm_lpf1_min_hz},
        {"dterm_lpf1_max_hz", &x.dterm_lpf1_max_hz}, {"dterm_lpf1_expo", &x.dterm_lpf1_expo}, {"dterm_lpf2_hz", &x.dterm_lpf2_hz},
        {"iterm_relax_cutoff_hz", &x.iterm_relax_cutoff_hz}, {"iterm_relax_threshold_dps", &x.iterm_relax_threshold_dps},
        {"boost_gain", &x.boost_gain}, {"boost_cutoff_hz", &x.boost_cutoff_hz}};
    std::map<std::string, bool*> flag_keys = {
        {"rotor_drag", &x.rotor_drag}, {"inflow", &x.inflow}, {"ground_effect", &x.ground_effect}, {"spool", &x.spool},
        {"rotor_inertia", &x.rotor_inertia}, {"rc_smoothing", &x.rc_smoothing}, {"fc_filters", &x.fc_filters},
        {"iterm_relax", &x.iterm_relax}, {"throttle_boost", &x.throttle_boost}};
    for (const auto& kv : r) {
        const std::string k = kv.first.as<std::string>();
        if (num_keys.count(k)) *num_keys[k] = kv.second.as<double>();
        else if (flag_keys.count(k)) *flag_keys[k] = kv.second.as<bool>();
        else throw std::runtime_error("sim: plant realism has a key the plant does not read: " + k);
    }
    return x;
}

// A named set of measured disturbances from the bundle's sim.plant.disturbance_sets (the plant file's), or none when the
// name is empty: every term off, the simulator as it was. An unknown set, or a key the reader does not know, throws at
// construction (the simulator's PREFLIGHT), never a silent no-op.
aigp::sim::DisturbanceCfg disturbance_of(const YAML::Node& bundle, const std::string& name) {
    aigp::sim::DisturbanceCfg c;
    if (name.empty()) return c;
    const YAML::Node pl = bundle["sim"]["plant"];
    const YAML::Node sets = pl && !pl.IsNull() ? pl["disturbance_sets"] : YAML::Node();
    if (!sets || !sets[name]) {
        std::string have;
        if (sets)
            for (const auto& kv : sets) have += (have.empty() ? "" : ", ") + kv.first.as<std::string>();
        throw std::runtime_error("sim: disturbance:=" + name + ": the bundle's plant file has the sets [" + have + "]");
    }
    const YAML::Node d = sets[name];
    auto vec = [&d](const char* key, double* out, size_t n) {
        if (!d[key]) return;
        if (!d[key].IsSequence() || d[key].size() != n)
            throw std::runtime_error(std::string("sim: disturbance set: ") + key + " is " + std::to_string(n) + " numbers");
        for (size_t k = 0; k < n; ++k) out[k] = d[key][k].as<double>();
    };
    auto one = [&d](const char* key, double& x) {
        if (d[key]) x = d[key].as<double>();
    };
    static const char* const known[] = {"source",          "note",           "stick_delay_s",         "push_ned",
                                        "force_sigma_ned", "force_tau_s",    "level_sigma_deg",       "level_tau_s",
                                        "imu_delay_mean_s", "imu_hz",        "fc_attitude_noise_tenths", "imu_gyro_noise_counts",
                                        "imu_acc_noise_counts"};
    for (const auto& kv : d) {
        const std::string k = kv.first.as<std::string>();
        bool ok = false;
        for (const char* n : known) ok = ok || k == n;
        if (!ok) throw std::runtime_error("sim: disturbance set " + name + " has a key the simulator does not read: " + k);
    }
    one("stick_delay_s", c.stick_delay_s), one("imu_delay_mean_s", c.imu_delay_mean_s), one("imu_hz", c.imu_hz);
    one("fc_attitude_noise_tenths", c.att_noise_tenths);
    vec("push_ned", c.push_ned.data(), 3), vec("force_sigma_ned", c.force_sigma.data(), 3), vec("force_tau_s", c.force_tau_s.data(), 3);
    vec("level_sigma_deg", c.level_sigma_deg.data(), 2), vec("level_tau_s", c.level_tau_s.data(), 2);
    vec("imu_gyro_noise_counts", c.gyro_noise_counts.data(), 3), vec("imu_acc_noise_counts", c.acc_noise_counts.data(), 3);
    return c;
}

struct Rule {
    std::string phase;
    double delay;
    std::string action;
};

std::vector<Rule> pilot_script(const std::string& name) {
    using R = std::vector<Rule>;
    if (name == "none") return {};
    if (name == "normal")
        return R{{"WAIT_ARM", 1.0, "arm"}, {"ARMED_IDLE", 1.0, "override_on"}, {"WAIT_DISARM", 1.0, "disarm"},
                 {"WAIT_DISARM", 1.0, "override_off"}};
    if (name == "handback")
        return R{{"WAIT_ARM", 1.0, "arm"}, {"ARMED_IDLE", 1.0, "override_on"}, {"HOVER", 0.5, "override_off"},
                 {"HANDBACK", 2.0, "disarm"}};
    if (name == "disarm_mid")
        return R{{"WAIT_ARM", 1.0, "arm"}, {"ARMED_IDLE", 1.0, "override_on"}, {"HOVER", 0.5, "disarm"},
                 {"HOVER", 0.5, "override_off"}};
    if (name == "manual") return R{{"PREFLIGHT", 0.5, "arm"}, {"ARMED_IDLE", 3.0, "disarm"}};
    if (name == "handback_reengage")
        return R{{"WAIT_ARM", 1.0, "arm"}, {"ARMED_IDLE", 1.0, "override_on"}, {"HOVER", 0.5, "override_off"},
                 {"HANDBACK", 1.0, "override_on"}, {"WAIT_DISARM", 1.0, "disarm"}, {"WAIT_DISARM", 1.0, "override_off"}};
    throw std::runtime_error("sim: no pilot script '" + name + "' (none, normal, handback, disarm_mid, manual, handback_reengage)");
}

}  // namespace

class SimNode : public rclcpp::Node {
   public:
    SimNode() : Node("gazebo_sim"), clock_(*this), events_(*this, clock_) {
        YAML::Node b = load_bundle(*this);
        const YAML::Node g = b["guidance"];
        const YAML::Node sm = b["sim"];
        // time_scale < 1 (gazebo.launch.py: the bundle's sim.real_time_factor): this node's clock runs at that fraction of
        // real time and is the graph's /clock; every other node runs with use_sim_time, Gazebo at the same factor
        time_scale_ = declare_parameter<double>("time_scale", 1.0);
        lockstep_ = declare_parameter<bool>("lockstep", false);
        if (lockstep_) {
            t0_ = clock_.now();
            clock_.drive(t0_);
            clock_pub_ = create_publisher<rosgraph_msgs::msg::Clock>("/clock", rclcpp::QoS(rclcpp::KeepLast(1)).best_effort());
            publish_clock();
        } else if (time_scale_ != 1.0) {
            clock_.set_scale(time_scale_);
            clock_pub_ = create_publisher<rosgraph_msgs::msg::Clock>("/clock", rclcpp::QoS(rclcpp::KeepLast(1)).best_effort());
            publish_clock();
            RCLCPP_INFO(get_logger(), "sim: the graph's clock (/clock) at %.3f x real time", time_scale_);
        }
        hover_throttle_ = declare_parameter<double>("hover_throttle", sm["hover_throttle"].as<double>());
        thrust_exp_ = declare_parameter<double>("thrust_map_exp", sm["thrust_map_exp"].as<double>());
        tilt_s_ = sm["tilt_s"].as<double>();
        level_limit_ = g["cfg"]["level_limit_deg"].as<double>() * PI / 180.0;
        att_tau_ = declare_parameter<double>("attitude_tau_s", 0.08);
        drag_ = declare_parameter<double>("drag", 0.35);
        mask_ = sm["mask"].as<int>();
        cells_ = std::max<long>(1, b["seq"]["cells_pinned"].as<long>());
        script_ = pilot_script(declare_parameter<std::string>("pilot", sm["pilot"].as<std::string>()));
        vision_ = declare_parameter<std::string>("vision", sm["vision"].as<std::string>());
        if (vision_ != "map" && vision_ != "none" && vision_ != "corners")
            throw std::runtime_error("sim: vision:=map|corners|none, not '" + vision_ + "'");
        vision_fps_ = declare_parameter<double>("vision_fps", 30.0);
        vision_latency_s_ = declare_parameter<double>("vision_latency_s", vision_ == "corners" ? 0.107 : 0.10);
        truth_dt_ = 1.0 / std::max(1.0, declare_parameter<double>("truth_hz", 50.0));
        const double plant_hz = declare_parameter<double>("plant_hz", 0.0);
        plant_dt_ = plant_hz > 0.0 ? 1.0 / plant_hz : 0.0;
        const std::vector<double> drop = declare_parameter<std::vector<double>>("vision_drop", vecd(sm["vision_drop"]));
        if (drop.size() == 2) drop_ = {drop[0], drop[1]};
        const std::vector<double> p0 = declare_parameter<std::vector<double>>("start_ned", {0.0, 0.0, 0.0});
        p_ = {p0[0], p0[1], p0[2]};
        yaw_ = declare_parameter<double>("start_yaw_deg", 0.0) * PI / 180.0;   // (the quad's start: below)
        const int seed = declare_parameter<int>("seed", 0);
        rng_.seed(static_cast<unsigned>(seed));
        // disturbances for the sim racing law's repeats (2026-10-14; each 0 = none, the flown sim): the
        // sticks reach the FC  late (the link's dead time beyond the graph's own), the FC's
        // level is off the truth by  (roll, pitch; ANGLE flies it, /fc/attitude reports it)
        // and a constant push  (m/s^2) acts on the body
        // `disturbance:=<set>` (2026-10-16) turns on a named set of measured disturbances from the plant file together;
        // an explicit stick_delay_s or push_ned that is not zero wins over the set's. Empty: none, the simulator as it was.
        disturbance_name_ = declare_parameter<std::string>("disturbance", "");
        aigp::sim::DisturbanceCfg dcfg = disturbance_of(b, disturbance_name_);
        stick_delay_s_ = declare_parameter<double>("stick_delay_s", 0.0);
        const std::vector<double> bias = declare_parameter<std::vector<double>>("fc_att_bias_deg", {0.0, 0.0});
        std::vector<double> push = declare_parameter<std::vector<double>>("push_ned", {0.0, 0.0, 0.0});
        if (bias.size() != 2 || push.size() != 3) throw std::runtime_error("sim: fc_att_bias_deg:=[r, p], push_ned:=[n, e, d]");
        if (stick_delay_s_ == 0.0) stick_delay_s_ = dcfg.stick_delay_s;
        if (push[0] == 0.0 && push[1] == 0.0 && push[2] == 0.0) push = {dcfg.push_ned[0], dcfg.push_ned[1], dcfg.push_ned[2]};
        dcfg.stick_delay_s = stick_delay_s_;
        dcfg.push_ned = {push[0], push[1], push[2]};
        att_bias_ = {bias[0] * PI / 180.0, bias[1] * PI / 180.0};
        att_bias_deg0_ = {bias[0], bias[1]};
        dist_active_ = dcfg.active();
        dist_ = std::make_unique<aigp::sim::Disturbance>(dcfg, static_cast<uint32_t>(seed) ^ 0x9e3779b9u);
        att_noise_tenths_ = dcfg.att_noise_tenths, gyro_noise_ = dcfg.gyro_noise_counts, acc_noise_ = dcfg.acc_noise_counts;
        imu_delay_mean_s_ = dcfg.imu_delay_mean_s;
        for (const auto& gt : b["est"]["gates"]) gates_.push_back({vec3(gt["p"]), vec3(gt["axis"])});
        if (vision_ == "corners") make_corner_sensor(b, sm);
        // the plant: the quadcopter when the bundle carries one (sim.plant), else the toy
        const std::string plant = declare_parameter<std::string>("plant", "auto");
        const YAML::Node pl = sm["plant"];
        const bool have_quad = pl && !pl.IsNull();
        if (plant != "auto" && plant != "quad" && plant != "toy") throw std::runtime_error("sim: plant:=auto|quad|toy");
        if (plant == "quad" && !have_quad)
            throw std::runtime_error("sim: plant:=quad, and the bundle has no sim.plant (--drone, with a tools/ros2/plant/<drone>.yaml)");
        if (have_quad && plant != "toy") {
            std::vector<aigp::sim::Gate> gates;
            for (const auto& gt : b["est"]["gates"]) {
                const std::array<double, 3> p = vec3(gt["p"]), ax = vec3(gt["axis"]);
                gates.push_back({gt["label"].as<std::string>(), aigp::sim::Vec3(p[0], p[1], p[2]),
                                 aigp::sim::Vec3(ax[0], ax[1], ax[2])});
            }
            aigp::sim::GateFrame frame;
            frame.outer = num(sm["gate"], "outer"), frame.inner = num(sm["gate"], "inner"), frame.depth = num(sm["gate"], "depth");
            aigp::sim::Betaflight bf = betaflight_of(pl["fc"]);
            bf.att_bias_deg = {bias[0], bias[1]};
            quad_ = std::make_unique<aigp::sim::QuadPlant>(airframe_of(pl["airframe"]), bf, gates, frame, realism_of(pl["realism"]));
            quad_->set_push(aigp::sim::Vec3(push[0], push[1], push[2]));
            plant_desc_ = "quadcopter from " + pl["file"].as<std::string>() + " and " + pl["dump"].as<std::string>();
        }
        // fc:=betaflight: a real Betaflight (its SITL) flies the quadcopter, and the real
        // fc_link_node talks MSP to it (sim.launch.py / gazebo.launch.py start both)
        const std::string fc_mode = declare_parameter<std::string>("fc", "model");
        if (fc_mode != "model" && fc_mode != "betaflight") throw std::runtime_error("sim: fc:=model|betaflight");
        // plant_file: the first-principles plant (native/sim/plant.hpp) and its sensors, from the drone's
        // plant file (tools/ros2/plant/<drone>_plant.yaml); it has no FC of its own, so fc:=betaflight
        const std::string plant_file = declare_parameter<std::string>("plant_file", "");
        if (!plant_file.empty()) {
            if (fc_mode != "betaflight") throw std::runtime_error("sim: plant_file:= is the first-principles plant, flown only by fc:=betaflight");
            if (!quad_) throw std::runtime_error("sim: plant_file:= takes the gates and frame from sim.plant (--drone)");
            aigp::sim::PlantParams prm;
            aigp::sim::SensorParams sens;
            std::string err;
            if (!aigp::sim::read_plant_file(plant_file, prm, err, &sens)) throw std::runtime_error("sim: " + err);
            std::vector<aigp::sim::Gate> gates;
            for (const auto& gt : b["est"]["gates"]) {
                const std::array<double, 3> p = vec3(gt["p"]), ax = vec3(gt["axis"]);
                gates.push_back({gt["label"].as<std::string>(), aigp::sim::Vec3(p[0], p[1], p[2]), aigp::sim::Vec3(ax[0], ax[1], ax[2])});
            }
            aigp::sim::GateFrame frame;
            frame.outer = num(sm["gate"], "outer"), frame.inner = num(sm["gate"], "inner"), frame.depth = num(sm["gate"], "depth");
            fp_ = std::make_unique<aigp::sim::Plant>(prm, gates, frame);
            sens.imu.seed = static_cast<uint64_t>(get_parameter("seed").as_int()) + 1;
            imu_ = std::make_unique<aigp::sim::Imu>(sens.imu);
            // the real gyro's errors beyond the chip's datasheet noise (imu.hpp MspGyro), on what Betaflight's gyro is given: the FC's own
            // filters and attitude then carry them as on the drone, and so does /fc/imu, which is the FC's gyro as MSP reports it
            sens.msp_gyro.seed = sens.imu.seed;
            sens.msp_gyro.omega_ref = fp_->hover_omega();
            if (sens.msp_gyro.on()) msp_gyro_ = std::make_unique<aigp::sim::MspGyro>(sens.msp_gyro);
            current_scale_ = sens.current_scale;
            plant_desc_ = "first-principles quadcopter from " + plant_file;
        }
        if (fc_mode == "betaflight") {
            if (!quad_) throw std::runtime_error("sim: fc:=betaflight flies the quadcopter: the bundle needs sim.plant (--drone)");
            bf_ = std::make_unique<aigp::sim::BetaflightSitl>(declare_parameter<std::string>("sitl_host", "127.0.0.1"),
                                                              declare_parameter<int>("sitl_state_port", 9003),
                                                              declare_parameter<int>("sitl_motor_port", 9002),
                                                              declare_parameter<int>("sitl_rx_port", 5767));
            // the real FC applies its dump's throttle chain whatever the model FC's terms say (QuadPlant::thrust_of_output)
            const YAML::Node ch = pl["sitl_chain"];
            quad_->set_sitl_chain(num(ch, "thr_mid"), num(ch, "thr_expo"), num(ch, "thrust_linear"));
            plant_desc_ += ", flown by Betaflight's SITL";
        }
        for (const auto& kv : b["fc"]["poll_hz"]) hz_[kv.first.as<std::string>()] = kv.second.as<double>();
        if (dcfg.imu_hz > 0.0) hz_["imu"] = dcfg.imu_hz;
        // this FC's rateprofile 0 (onboard/fc_config dump): BETAFLIGHT rates 55/55/57, super 75/75/70
        rc_tuning_ = {55, 0, 75, 75, 70, 0, 54, 68, 0x72, 0x06, 0, 57, 55, 0, 0, 100, 0xCE, 0x07, 0xCE, 0x07, 0xCE, 0x07, 0};
        yaw_curve_ = ctl::RateCurve(57.0, 70.0, 0.0, ctl::SETPOINT_RATE_LIMIT);
        radio_.assign(16, 1000);
        radio_[0] = radio_[1] = radio_[3] = 1500;      // AETR: roll, pitch, throttle (low), yaw
        radio_[4 + 3] = 1800;                          // ANGLE on AUX4, always

        if (lockstep_) link_pub_ = create_publisher<aigp_msgs::msg::FcLink>("/fc/link", qos_latest());
        if (!bf_) {                                    // with a real FC these are fc_link_node's
            imu_pub_ = create_publisher<aigp_msgs::msg::ImuSample>("/fc/imu", qos_sensor());
            att_pub_ = create_publisher<aigp_msgs::msg::FcAttitude>("/fc/attitude", qos_sensor());
            alt_pub_ = create_publisher<aigp_msgs::msg::FcAltitude>("/fc/altitude", qos_latest());
            status_pub_ = create_publisher<aigp_msgs::msg::FcStatus>("/fc/status", qos_latest());
            rc_pub_ = create_publisher<aigp_msgs::msg::FcRc>("/fc/rc", qos_latest());
            bat_pub_ = create_publisher<aigp_msgs::msg::FcBattery>("/fc/battery", qos_latest());
            link_pub_ = create_publisher<aigp_msgs::msg::FcLink>("/fc/link", qos_latest());
        }
        truth_pub_ = create_publisher<aigp_msgs::msg::EstimatorState>("/sim/truth", qos_latest());
        motors_pub_ = create_publisher<std_msgs::msg::Float64MultiArray>("/sim/motors", rclcpp::QoS(1000));
        plant_pub_ = create_publisher<std_msgs::msg::Float64MultiArray>("/sim/plant", qos_log());
        views_pub_ = create_publisher<std_msgs::msg::Float64MultiArray>("/sim/corner_views", qos_log());
        sight_pub_ = create_publisher<aigp_msgs::msg::SightingArray>("/vision/sightings", qos_sightings());
        key_pub_ = create_publisher<std_msgs::msg::String>("/seq/key", qos_command());
        stall_pub_ = create_publisher<std_msgs::msg::Float64>("/seq/test/stall", qos_command());
        const YAML::Node fc = b["fc"];
        tx_ = std::make_unique<aigp::fc_link::TxCore>(fc["rc_hz"].as<double>(), 8, fc["max_throttle"].as<double>(), 1.0,
                                                      fc["cmd_timeout_s"].as<double>(), aigp::fc_link::IDX_AUX1);
        stall_s_ = fc["stall_s"].as<double>();
        guard_throttle_ = fc["guard_throttle"].as<double>();
        tx_->set_control(clock_.now(), 0.0, 0.0, 0.0, 0.0);
        if (lockstep_) open_lockstep(b, fc);
        rate_level_ = std::make_unique<RateLevel>(b["guidance"]["law"]);       // as fc_link_node's
        rate_level_->throttle = guard_throttle_;
        rate_level_->set_tuning(rc_tuning_);
        if (rate_level_->rate) tx_->level = [this](double now) { return (*rate_level_)(now); };
        // fault:=kind:phase:after_s[:seconds|key]
        const std::string fault = declare_parameter<std::string>("fault", "");
        if (!fault.empty()) {
            std::vector<std::string> f;
            size_t i = 0;
            for (size_t j; (j = fault.find(':', i)) != std::string::npos; i = j + 1) f.push_back(fault.substr(i, j - i));
            f.push_back(fault.substr(i));
            if (f.size() < 3) throw std::runtime_error("sim: fault:=kind:phase:after_s[:seconds|key]");
            fault_kind_ = f[0];
            fault_phase_ = f[1];
            fault_after_ = std::stod(f[2]);
            if (f.size() > 3) fault_arg_ = f[3];
            if (bf_) throw std::runtime_error("sim: fault:= acts on the simulated FC link; with fc:=betaflight the link is real");
        }
        if (!bf_ || lockstep_) status_sub_ = create_subscription<aigp_msgs::msg::SequencerStatus>(
            "/seq/status", qos_command(), [this](aigp_msgs::msg::SequencerStatus::SharedPtr m) {
                const bool open = m->phase != "DONE" && m->phase != "WAIT_CLOSE" && m->phase != "HANDBACK";
                tx_->guard_state(m->airborne, open);
                rate_level_->throttle = m->phase == "LAND" ? tx_->last_throttle() : m->u_hover > 0.0 ? m->u_hover : guard_throttle_;
                if (open && !guard_open_) {
                    guard_gen_ = tx_->guard_start(stall_s_, guard_throttle_);
                    stall_warned_ = false;
                    guard_next_ = clock_.now() + aigp::fc_link::TxCore::GUARD_PERIOD_S;
                }
                guard_open_ = open;
            });
        if (!bf_ || lockstep_)                         // else the Jetson's sticks go to the FC over fc_link_node's MSP
            cmd_sub_ = create_subscription<aigp_msgs::msg::StickCommand>("/cmd/sticks", qos_latest(), std::bind(&SimNode::on_cmd, this, _1));
        seq_sub_ = create_subscription<aigp_msgs::msg::PhaseEvent>(
            "/seq/phase", qos_events(), [this](aigp_msgs::msg::PhaseEvent::SharedPtr m) {
                phase_ = m->phase;
                t_phase_ = time_of(m->header.stamp);
                ++phase_entry_;
            });
        if (quad_) quad_->reset(aigp::sim::Vec3(p_[0], p_[1], p_[2]), yaw_);
        if (fp_) fp_->reset(aigp::sim::Vec3(p_[0], p_[1], p_[2]), yaw_);
        t_last_ = t_open_ = clock_.now();
        timer_ = create_wall_timer(std::chrono::milliseconds(1), std::bind(&SimNode::step, this));
        if (fp_)
            RCLCPP_INFO(get_logger(), "sim: %s; hover %.0f rpm at duty %.3f, pilot script of %zu rules, vision %s, %zu openings",
                        plant_desc_.c_str(), fp_->hover_omega() * 60.0 / (2.0 * PI), fp_->hover_duty(), script_.size(), vision_.c_str(),
                        gates_.size());
        else if (quad_)
            RCLCPP_INFO(get_logger(), "sim: %s; ceiling %.1f N a motor, pilot script of %zu rules, vision %s, %zu openings",
                        plant_desc_.c_str(), quad_->motor_ceiling_n(), script_.size(), vision_.c_str(), gates_.size());
        else
            RCLCPP_INFO(get_logger(), "sim: toy plant, hover throttle %.3f, level limit %.0f deg, pilot script of %zu rules, vision %s, %zu openings",
                        hover_throttle_, level_limit_ * 180.0 / PI, script_.size(), vision_.c_str(), gates_.size());
    }

   private:
    struct Gate {
        std::array<double, 3> p, axis;
    };

    double noise(double sigma) { return sigma > 0.0 ? std::normal_distribution<double>(0.0, sigma)(rng_) : 0.0; }
    bool override_on() const { return radio_[4 + 4] >= 1700; }

    void on_cmd(aigp_msgs::msg::StickCommand::SharedPtr m) {
        tx_->beat(time_of(m->header.stamp));       // the stall guard's beat, as fc_link_node's
        try {
            tx_->set_control(clock_.now(), m->roll, m->pitch, m->yaw, m->throttle);
        } catch (const std::exception&) {          // a NaN stick: the setpoint stays, the stale rule neutralises
        }
    }

    // The transmitter's stream (TxThread's loop on the sim's clock): the guard's check, then the frame
    void stream(double now) {
        if (guard_gen_ && guard_next_ <= now) {
            const int r = tx_->guard_tick(guard_gen_, now);
            if (r < 0) guard_gen_ = 0;
            else guard_next_ = std::max(guard_next_ + aigp::fc_link::TxCore::GUARD_PERIOD_S, now);
            if (r > 0 && !stall_warned_) {           // once a guard, as the sequence's warn_once
                stall_warned_ = true;
                events_("warn", "control loop stalled: streaming level + descend");
            }
        }
        if (now < next_rc_) return;
        next_rc_ = std::max(next_rc_ + tx_->period, now);
        const aigp::fc_link::TxCore::Out out = tx_->frame(now);
        tx_->note_sent();
        if (fc_port_) {                                // lockstep: the frame goes to the SITL as fc_link sends it
            aigp::fc_link::Bytes p;
            for (int c : out.rc) p.push_back(static_cast<uint8_t>(c & 0xFF)), p.push_back(static_cast<uint8_t>(c >> 8));
            rc_q_.emplace_back(now + stick_delay_s_, aigp::fc_link::encode_v1(aigp::fc_link::MSP_SET_RAW_RC, p));
            frames_ = tx_->frames_sent;
            return;
        }
        std::vector<int> frame(16, 1000);
        for (size_t i = 0; i < out.rc.size() && i < 16; ++i) frame[i] = out.rc[i];
        if (stick_delay_s_ > 0.0) delayed_.emplace_back(now + stick_delay_s_, frame);
        else msp_ = frame;
        frames_ = tx_->frames_sent;
    }

    static std::string gtext(double x) {
        char b[32];
        std::snprintf(b, sizeof b, "%g", x);
        return b;
    }

    void fault(double now) {
        if (fault_kind_.empty() || fault_fired_ || phase_ != fault_phase_ || now - t_phase_ < fault_after_) return;
        fault_fired_ = true;
        std::string what = fault_kind_ + " in " + fault_phase_ + " after " + gtext(fault_after_) + " s";
        if (fault_kind_ == "link_loss") {
            dead_ = true;
        } else if (fault_kind_ == "link_silent") {
            silent_until_ = now + std::stod(fault_arg_);
            what += " for " + gtext(std::stod(fault_arg_)) + " s";
        } else if (fault_kind_ == "stall") {
            std_msgs::msg::Float64 m;
            m.data = std::stod(fault_arg_);
            stall_pub_->publish(m);
            what += " for " + gtext(m.data) + " s";
        } else if (fault_kind_ == "key") {
            std_msgs::msg::String m;
            m.data = fault_arg_;
            key_pub_->publish(m);
            what += ", key '" + fault_arg_ + "'";
        }
        events_("fault", what);
    }

    // rcData in receiver order: the radio, with the channels in the mask from the last MSP frame
    // while the override switch is on (however old the frame is)
    // the delayed frames due by now become the FC's (stick_delay_s)
    void delay_frames(double now) {
        while (!delayed_.empty() && delayed_.front().first <= now) {
            msp_ = delayed_.front().second;
            delayed_.pop_front();
        }
    }

    std::vector<int> raw_rc() const {
        std::vector<int> raw = radio_;
        if (msp_ && override_on())
            for (int r = 0; r < 16; ++r)
                if (mask_ & (1 << r)) raw[static_cast<size_t>(r)] = (*msp_)[static_cast<size_t>(r)];
        return raw;
    }

    void pilot(double now) {
        for (size_t i = 0; i < script_.size(); ++i) {
            const Rule& r = script_[i];
            const std::pair<size_t, long> key{i, phase_entry_};
            if (r.phase != phase_ || now - t_phase_ < r.delay || fired_.count(key)) continue;
            fired_.insert(key);
            if (r.action == "arm") radio_[4] = 1800;
            else if (r.action == "disarm") radio_[4] = 1000;
            else if (r.action == "override_on") radio_[4 + 4] = 1800;
            else if (r.action == "override_off") radio_[4 + 4] = 1000;
            RCLCPP_INFO(get_logger(), "pilot: %s (%s + %.1f s)", r.action.c_str(), r.phase.c_str(), r.delay);
        }
    }

    void publish_clock() {
        rosgraph_msgs::msg::Clock c;
        c.clock = stamp_of(clock_.now());
        clock_pub_->publish(c);
    }

    void step() {
        if (lockstep_) return step_lockstep();
        if (clock_pub_) publish_clock();
        const double now = clock_.now();
        const double dt = std::min(now - t_last_, 0.02);
        t_last_ = now;
        if (dt <= 0) return;
        if (!disturbance_name_.empty() && !disturbance_said_) {
            disturbance_said_ = true;
            const aigp::sim::DisturbanceCfg& c = dist_->cfg();
            events_("sim_disturbance",
                    disturbance_name_ + ": stick delay " + gtext(stick_delay_s_) + " s, push " + gtext(c.push_ned[0]) + "," + gtext(c.push_ned[1]) + "," +
                        gtext(c.push_ned[2]) + " m/s2, force OU sigma " + gtext(c.force_sigma[0]) + "," + gtext(c.force_sigma[1]) + "," +
                        gtext(c.force_sigma[2]) + ", level OU sigma " + gtext(c.level_sigma_deg[0]) + "," + gtext(c.level_sigma_deg[1]) +
                        " deg, IMU delay mean " + gtext(imu_delay_mean_s_) + " s, attitude noise " + gtext(att_noise_tenths_) + " tenths, gyro noise " +
                        gtext(gyro_noise_[0]) + "," + gtext(gyro_noise_[1]) + "," + gtext(gyro_noise_[2]) + " counts");
        }
        if (bf_) {                                     // the real FC: fc_link_node publishes /fc/*
            pilot(now);
            step_betaflight(now, dt);
            publish_truth(now);
            if (vision_ == "map") sightings(now);
            return;
        }
        pilot(now);
        fault(now);
        stream(now);
        delay_frames(now);
        const std::vector<int> raw = raw_rc();
        // arming: ARM high with the throttle low; disarmed the moment it goes low
        const bool arm_hi = raw[4] >= 1600;
        if (arm_hi && !armed_ && raw[2] <= 1050) armed_ = true;
        else if (!arm_hi && armed_) armed_ = false;

        const double thr = (raw[2] - 1000) / 1000.0;
        const double sr = (raw[0] - 1500) / 500.0, sp = (raw[1] - 1500) / 500.0, sy = (raw[3] - 1500) / 500.0;
        if (quad_ && dist_active_) {
            dist_->step(dt);
            quad_->set_push(dist_->push());
            const std::array<double, 2> lv = dist_->level_deg();
            quad_->set_att_bias_deg(att_bias_deg0_[0] + lv[0], att_bias_deg0_[1] + lv[1]);
            att_bias_ = {(att_bias_deg0_[0] + lv[0]) * PI / 180.0, (att_bias_deg0_[1] + lv[1]) * PI / 180.0};
        }
        if (quad_) step_quad(dt, sr, sp, sy, thr);
        else step_toy(dt, sr, sp, sy, thr);

        if (dead_ || now < silent_until_) {
            // the link is lost, or the FC is not answering: nothing but the link's own state
            if (now >= next_link_) {
                next_link_ = now + 0.2;
                link_state(now);
            }
        } else {
            publish(now);
        }
        if (vision_ == "map") sightings(now);
        else if (vision_ == "corners") corner_sightings(now);
    }

    // The quadcopter: fixed 1 ms steps over the timer's interval, its state mirrored into the
    // fields the topics are made from
    void step_quad(double dt, double sr, double sp, double sy, double thr) {
        aigp::sim::Sticks s;
        s.roll = sr, s.pitch = sp, s.yaw = sy, s.throttle = thr, s.armed = armed_;
        last_sticks_ = {sr, sp, sy, thr};
        quad_acc_ += dt;
        while (quad_acc_ >= QUAD_DT) {
            quad_->step(QUAD_DT, s);
            quad_acc_ -= QUAD_DT;
        }
        mirror_quad();
    }

    // fc:=betaflight. The real FC (its SITL) flies the quadcopter: each 1 ms step takes its
    // newest motor outputs and sends it the plant's IMU and pose (the SITL's gyro and PID run on
    // those packets); the pilot's radio goes to its receiver as CRSF. Armed is what the motors
    // say: Betaflight stops them disarmed.
    void step_betaflight(double now, double dt) {
        if (now >= next_radio_) {
            next_radio_ = std::max(next_radio_ + 1.0 / RADIO_HZ, now);
            if (bf_->send_rc(radio_) && !radio_said_) {
                radio_said_ = true;
                RCLCPP_INFO(get_logger(), "sim: the radio is on Betaflight's receiver port (CRSF at %.0f Hz)", RADIO_HZ);
            }
        }
        quad_acc_ += dt;
        while (quad_acc_ >= QUAD_DT) {
            bf_->motors(motors_);
            armed_ = motors_[0] > 0.0 || motors_[1] > 0.0 || motors_[2] > 0.0 || motors_[3] > 0.0;
            quad_acc_ -= QUAD_DT;
            sim_t_ += QUAD_DT;
            std_msgs::msg::Float64MultiArray m;
            if (fp_) {   // the first-principles plant, its IMU as the chip gives it to Betaflight
                fp_->step(QUAD_DT, motors_, armed_);
                aigp::sim::ImuSample s = imu_->step(QUAD_DT, fp_->specific_force_body(), fp_->body().w, fp_->omega());
                if (msp_gyro_) {
                    const bool pad = armed_ && fp_->on_ground();
                    s.gyro_rads = msp_gyro_->step(QUAD_DT, s.gyro_rads, mean_omega(), pad);
                    s.acc_mss += msp_gyro_->pad_acc(QUAD_DT, mean_omega(), pad);
                }
                bf_->send_fdm(aigp::sim::fdm_of(*fp_, sim_t_, s, current_scale_));
                const auto& w = fp_->body().w;
                const auto& f = fp_->thrust();
                m.data = {now - quad_acc_, motors_[0], motors_[1], motors_[2], motors_[3], w.x(), w.y(), w.z(), f[0], f[1], f[2], f[3]};
            } else {
                quad_->step_motors(QUAD_DT, motors_, armed_);
                bf_->send_state(*quad_, sim_t_);
                const auto& w = quad_->w();
                const auto& f = quad_->thrust();
                m.data = {now - quad_acc_, motors_[0], motors_[1], motors_[2], motors_[3], w.x(), w.y(), w.z(), f[0], f[1], f[2], f[3]};
            }
            motors_pub_->publish(m);
        }
        if (bf_->packets_in() > 0 && !motors_said_) {
            motors_said_ = true;
            RCLCPP_INFO(get_logger(), "sim: Betaflight's motor outputs are arriving");
        }
        mirror_quad();
    }

    // lockstep:=true. The SITL boots on the real clock and answers there until the first state packet: its ports,
    // its mode names and rate profile, its gyro's calibration are had before the plant's clock starts (as
    // lockstep_fly), then the polls are fc_link's on that clock
    void open_lockstep(const YAML::Node& b, const YAML::Node& fc) {
        if (!fp_) throw std::runtime_error("sim: lockstep:=true flies the first-principles plant (plant_file:=)");
        // the drone's sticks reach its FC 40 ms after the stack sent them (0185, sim/tools/link.py's fit); this
        // link has none of the drone's own, so some is added: link.py read 18 ms with none (0059), 53 with 22 (0060)
        if (stick_delay_s_ == 0.0) stick_delay_s_ = LOCKSTEP_LINK_S;
        const int uart = static_cast<int>(declare_parameter<int>("sitl_uart", 2));
        msp_uart_ = static_cast<size_t>(uart - 1);
        fc_port_ = std::make_unique<aigp::sim::SitlSerial>(get_parameter("sitl_host").as_string(), 5760 + uart);
        for (int k = 0; k < 100 && !(bf_->connect_radio() && fc_port_->connect()); ++k)
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        if (!bf_->radio_connected() || !fc_port_->connect())
            throw std::runtime_error("sim: lockstep: the SITL's serial ports did not answer (the lockstep build, sitl_setup.py --lockstep?)");
        fc_ = std::make_unique<FcTopics>(*this);
        std::map<int, std::string> names;
        for (const auto& kv : fc["box_names"]) names[kv.first.as<int>()] = kv.second.as<std::string>();
        fc_->set_boxes(request_rt(aigp::fc_link::MSP_BOXIDS), names);
        rc_tuning_ = request_rt(aigp::fc_link::MSP_RC_TUNING);
        rx_map_ = request_rt(aigp::fc_link::MSP_RX_MAP);
        bool calibrated = false;                                  // MSP_STATUS_EX's arming flags without CALIBRATING
        for (int k = 0; k < 100 && !calibrated; ++k) {
            const aigp::fc_link::Bytes p = request_rt(150);
            calibrated = p.size() >= 16 && p.size() >= 16u + p[15] + 5u &&
                         !((p[16 + p[15] + 1] | p[16 + p[15] + 2] << 8 | p[16 + p[15] + 3] << 16 | static_cast<uint32_t>(p[16 + p[15] + 4]) << 24) &
                           (1u << 12));
            if (!calibrated) std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
        if (!calibrated) throw std::runtime_error("sim: lockstep: the SITL's gyro never finished calibrating");
        std::vector<std::pair<std::string, int>> streams;
        std::vector<double> hz;
        bool imu_fill = false;
        for (int i = 0; i < 6; ++i) {
            const double h = fc["poll_hz"][FC_STREAMS[i]].as<double>();
            if (i == 0) imu_fill = h <= 0;
            if (h > 0) streams.emplace_back(FC_STREAMS[i], FC_STREAM_CMDS[i]), hz.push_back(h), poll_names_.push_back(FC_STREAMS[i]);
        }
        sched_ = std::make_unique<aigp::fc_link::PollSched>(streams, hz, imu_fill);
        (void)b;
        RCLCPP_INFO(get_logger(), "sim: lockstep: the plant's clock at %.2f x real time at most, Betaflight's gyro at %.0f Hz, %zu modes",
                    time_scale_, 1.0 / LOCKSTEP_DT, fc_->boxes.size());
    }

    // one MSP request on the real clock (before the lockstep starts): its reply's payload, empty if none came
    aigp::fc_link::Bytes request_rt(int cmd) {
        fc_port_->send(aigp::fc_link::encode_v1(cmd, {}));
        for (int k = 0; k < 20; ++k) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            const std::vector<uint8_t> in = fc_port_->read(0);
            for (const aigp::fc_link::Frame& f : dec_.feed(in.data(), in.size()))
                if (f.cmd == cmd) return f.payload;
        }
        return {};
    }

    // The wall timer's call: the plant and the SITL stepped tick by tick up to `time_scale` x the real time since
    // the last call (at most 20 ms of it: a stalled host stops the clock), then the clock and the plant's topics
    void step_lockstep() {
        const double wall = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
        const double budget = wall_last_ > 0.0 ? std::min((wall - wall_last_) * time_scale_, 0.02) : 0.0;
        wall_last_ = wall;
        const double target = sim_t_ + budget;
        while (sim_t_ + LOCKSTEP_DT <= target + 1e-9) tick_lockstep();
        const double now = t0_ + sim_t_;
        clock_.drive(now);
        publish_clock();
        pilot(now);
        mirror_quad();
        publish_truth(now);
        if (vision_ == "map") sightings(now);
        if (now >= next_link_) {
            next_link_ = now + 0.2;
            aigp_msgs::msg::FcLink l;
            l.header = header(now);
            l.open = true;
            l.ticks = ticks_;
            l.timeouts = poll_timeouts_;
            while (!imu_win_.empty() && imu_win_.front() < now - 2.0) imu_win_.pop_front();
            l.imu_hz = static_cast<double>(imu_win_.size()) / 2.0;
            for (int v : tx_->snapshot()) l.rc_sent.push_back(static_cast<uint16_t>(v));
            l.frames_sent = frames_;
            l.rc_tuning = rc_tuning_;
            l.rx_map = rx_map_;
            l.boxes = fc_->boxes;
            link_pub_->publish(l);
        }
    }

    // One tick of Betaflight's gyro: this tick's radio, RC frame and poll go before its state packet (the tick
    // delivers them), the plant steps on the tick's motors, and the replies the SITL sent in it are read
    void tick_lockstep() {
        const double now = t0_ + sim_t_;
        clock_.drive(now);
        if (now >= next_radio_) {
            next_radio_ = std::max(next_radio_ + 1.0 / RADIO_HZ, now);
            bf_->send_rc(radio_);
        }
        stream(now);
        while (!rc_q_.empty() && rc_q_.front().first <= now) {     // the link's delay (stick_delay_s)
            fc_port_->send(rc_q_.front().second);
            rc_q_.pop_front();
        }
        if (poll_cmd_ >= 0 && now - poll_sent_ > POLL_TIMEOUT_S) {   // PollThread's reply_timeout
            ++poll_timeouts_;
            poll_cmd_ = -1;
        }
        if (poll_cmd_ < 0) {
            const aigp::fc_link::PollSched::Pick pk = sched_->pick(now);
            if (pk.index != -2) {
                poll_cmd_ = pk.index < 0 ? aigp::fc_link::MSP_RAW_IMU : sched_->streams()[static_cast<size_t>(pk.index)].cmd;
                poll_index_ = pk.index;
                poll_sent_ = now;
                fc_port_->send(aigp::fc_link::encode_v1(poll_cmd_, {}));
            }
        }
        std::array<double, 8> sent{}, by_sitl{};
        sent[msp_uart_] = static_cast<double>(fc_port_->sent());
        aigp::sim::ImuSample s = imu_->step(LOCKSTEP_DT, fp_->specific_force_body(), fp_->body().w, fp_->omega());
        if (msp_gyro_) {
            const bool pad = armed_ && fp_->on_ground();
            s.gyro_rads = msp_gyro_->step(LOCKSTEP_DT, s.gyro_rads, mean_omega(), pad);
            s.acc_mss += msp_gyro_->pad_acc(LOCKSTEP_DT, mean_omega(), pad);
        }
        if (!bf_->exchange(aigp::sim::fdm_of(*fp_, sim_t_, s, current_scale_), sent, motors_, by_sitl)) {
            if (missed_++ % 1000 == 0) RCLCPP_WARN(get_logger(), "sim: lockstep: the SITL did not answer a tick (%ld)", missed_);
        }
        armed_ = motors_[0] > 0.0 || motors_[1] > 0.0 || motors_[2] > 0.0 || motors_[3] > 0.0;
        fp_->step(LOCKSTEP_DT, motors_, armed_);
        sim_t_ += LOCKSTEP_DT;
        const double t = t0_ + sim_t_;
        const std::vector<uint8_t> in = fc_port_->read(std::lround(by_sitl[msp_uart_]));
        for (const aigp::fc_link::Frame& f : dec_.feed(in.data(), in.size())) {
            if (f.cmd != poll_cmd_) continue;                       // MSP_SET_RAW_RC's acknowledgements
            if (f.ok) {
                const std::string name = poll_index_ < 0 ? "imu" : poll_names_[static_cast<size_t>(poll_index_)];
                fc_->publish(name, f.payload, t, poll_sent_);
                if (name == "attitude") {
                    const aigp::fc_link::FcAttitude at = aigp::fc_link::decode_attitude(f.payload);
                    rate_level_->set_attitude(t, at.roll_deg, at.pitch_deg);
                }
                if (name == "imu") imu_win_.push_back(t);
                ++ticks_;
            }
            poll_cmd_ = -1;
        }
        if (++tick_n_ % 8 == 0) {                                   // /sim/motors every 1 ms, as the real-time path
            std_msgs::msg::Float64MultiArray m;
            const auto& w = fp_->body().w;
            const auto& f = fp_->thrust();
            m.data = {t, motors_[0], motors_[1], motors_[2], motors_[3], w.x(), w.y(), w.z(), f[0], f[1], f[2], f[3]};
            motors_pub_->publish(m);
        }
    }

    void mirror_quad() {
        if (fp_) {
            const aigp::sim::BodyState& s = fp_->body();
            const aigp::sim::Vec3 a = s.q.toRotationMatrix() * fp_->specific_force_body() + aigp::sim::Vec3(0.0, 0.0, G);
            for (int k = 0; k < 3; ++k) {
                p_[static_cast<size_t>(k)] = s.p(k);
                v_[static_cast<size_t>(k)] = s.v(k);
                a_[static_cast<size_t>(k)] = a(k);
            }
            const aigp::sim::Vec3 e = fp_->rpy();
            roll_ = e.x(), pitch_ = e.y(), yaw_ = e.z();
            if (fp_->struck() && !strike_said_) {
                strike_said_ = true;
                events_("strike", fp_->strike());
                RCLCPP_WARN(get_logger(), "sim: STRIKE %s: the motors stop", fp_->strike().c_str());
            }
            return;
        }
        for (int k = 0; k < 3; ++k) {
            p_[static_cast<size_t>(k)] = quad_->p()(k);
            v_[static_cast<size_t>(k)] = quad_->v()(k);
            a_[static_cast<size_t>(k)] = quad_->a()(k);
        }
        const aigp::sim::Vec3 e = quad_->rpy();
        roll_ = e.x(), pitch_ = e.y(), yaw_ = e.z();
        if (quad_->struck() && !strike_said_) {
            strike_said_ = true;
            events_("strike", quad_->strike());
            RCLCPP_WARN(get_logger(), "sim: STRIKE %s: the motors stop", quad_->strike().c_str());
        }
    }

    void step_toy(double dt, double sr, double sp, double sy, double thr) {
        const bool on_ground = p_[2] >= 0.0;
        // ANGLE mode: the attitude loop is the FC's. Stick right = roll right; stick forward
        // (positive) = nose down = negative aerospace pitch; yaw is a rate through the curve.
        const bool powered = armed_ && thr > 0.08;
        if (powered && !(on_ground && thr < hover_throttle_ * 0.9)) {
            const double k = std::min(1.0, dt / att_tau_);
            roll_rate_ = (sr * level_limit_ - roll_) * k / dt;
            pitch_rate_ = (-sp * level_limit_ - pitch_) * k / dt;
            roll_ += roll_rate_ * dt;
            pitch_ += pitch_rate_ * dt;
            yaw_rate_ = yaw_curve_.rate_dps(sy) * PI / 180.0;
            yaw_ += yaw_rate_ * dt;
        } else {
            roll_rate_ = -0.1 * roll_ / dt;
            pitch_rate_ = -0.1 * pitch_ / dt;
            roll_ *= 0.9;
            pitch_ *= 0.9;
            yaw_rate_ = 0.0;
        }
        const double cr = std::cos(roll_), srl = std::sin(roll_), cp = std::cos(pitch_), spt = std::sin(pitch_);
        const double cy = std::cos(yaw_), syw = std::sin(yaw_);
        // body -z in NED (ZYX): the thrust direction
        const std::array<double, 3> up_b{-(cr * spt * cy + srl * syw), -(cr * spt * syw - srl * cy), -(cr * cp)};
        std::array<double, 3> a{0.0, 0.0, 0.0};
        double T = 0.0;
        if (powered) {
            T = G * std::pow(thr / hover_throttle_, thrust_exp_);
            for (int k = 0; k < 3; ++k) a[k] = up_b[k] * T - drag_ * v_[k];
            a[2] += G;
        } else if (!on_ground) {
            a = {-drag_ * v_[0], -drag_ * v_[1], G - drag_ * v_[2]};
        }
        if (on_ground && a[2] > 0.0) {                 // it does not sink into the pad
            a = {0.0, 0.0, 0.0};
            v_ = {0.0, 0.0, 0.0};
        }
        for (int k = 0; k < 3; ++k) {
            v_[k] += a[k] * dt;
            p_[k] += v_[k] * dt;
        }
        if (p_[2] > 0.0) p_[2] = 0.0;
        a_ = a;
    }

    bool due(const char* name, double now) {
        auto it = hz_.find(name);
        const double hz = it == hz_.end() ? 0.0 : it->second;
        if (hz <= 0.0) return false;
        double& next = next_[name];
        if (now < next) return false;
        next = std::max(next + 1.0 / hz, now - 1.0 / hz);
        return true;
    }

    void publish(double now) {
        // the IMU samples held back by imu_delay_mean_s arrive, in order, with the stamp of their arrival
        while (!imu_q_.empty() && imu_q_.front().first <= now) {
            aigp_msgs::msg::ImuSample late = imu_q_.front().second;
            imu_q_.pop_front();
            late.header = header(now, FRAME_BODY);
            imu_pub_->publish(late);
            ++ticks_;
            ++imu_n_;
        }
        const double cr = std::cos(roll_), sr = std::sin(roll_), cp = std::cos(pitch_), sp = std::sin(pitch_);
        const double cy = std::cos(yaw_), sy = std::sin(yaw_);
        if (due("imu", now)) {
            // the specific force f = a - g in the body (FRD), then the FC board's axes (x forward,
            // y left, z up) in counts
            const std::array<double, 3> f{a_[0], a_[1], a_[2] - G};
            const double fx = cp * cy * f[0] + cp * sy * f[1] - sp * f[2];
            const double fy = (sr * sp * cy - cr * sy) * f[0] + (sr * sp * sy + cr * cy) * f[1] + sr * cp * f[2];
            const double fz = (cr * sp * cy + sr * sy) * f[0] + (cr * sp * sy - sr * cy) * f[1] + cr * cp * f[2];
            const std::array<double, 3> vib_a = armed_ ? acc_noise_ : std::array<double, 3>{1.5, 1.5, 1.5};
            const std::array<double, 3> vib_w = armed_ ? gyro_noise_ : std::array<double, 3>{0.8, 0.8, 0.8};
            const double rect = armed_ ? 0.12 : 0.0;   // the vibration rectification in z, m/s2
            aigp_msgs::msg::ImuSample m;
            m.header = header(now, FRAME_BODY);
            m.t_sent = now - 0.001;
            m.acc_counts = {static_cast<int16_t>(fx / G * ACC_1G + noise(vib_a[0])), static_cast<int16_t>(-fy / G * ACC_1G + noise(vib_a[1])),
                            static_cast<int16_t>((-fz - rect) / G * ACC_1G + noise(vib_a[2]))};
            // the body rates (the quad's own; the toy's from its Euler rates, ZYX), deg/s; the
            // board's y and z are FRD's negated
            const double k = 180.0 / PI * GYRO_PER_DPS;
            const double pb = quad_ ? quad_->w().x() : roll_rate_ - yaw_rate_ * sp,
                         qb = quad_ ? quad_->w().y() : pitch_rate_ * cr + yaw_rate_ * sr * cp,
                         rb = quad_ ? quad_->w().z() : -pitch_rate_ * sr + yaw_rate_ * cr * cp;
            m.gyro_counts = {static_cast<int16_t>(pb * k + noise(vib_w[0])), static_cast<int16_t>(-qb * k + noise(vib_w[1])),
                             static_cast<int16_t>(-rb * k + noise(vib_w[2]))};
            if (imu_delay_mean_s_ > 0.0) {
                // late, and never before the sample ahead of it: a queue on the link, so a long wait is followed by a burst
                const double at = std::max(now + dist_->imu_delay_s(), imu_last_release_ + 1e-6);
                imu_last_release_ = at;
                imu_q_.emplace_back(at, m);
            } else {
                imu_pub_->publish(m);
                ++ticks_;
                ++imu_n_;
            }
        }
        if (due("attitude", now)) {
            aigp_msgs::msg::FcAttitude m;
            m.header = header(now, FRAME_BODY);
            // Betaflight: tenths of a degree; roll right +, pitch nose-DOWN +
            // --fake-tilt-s: the drone sits tilted on the pad for the first seconds (PREFLIGHT's `level`)
            m.roll_deg = std::trunc((roll_ + att_bias_[0]) * 1800.0 / PI + noise(att_noise_tenths_) + (now - t_open_ < tilt_s_ ? 200.0 : 0.0)) / 10.0;
            m.pitch_deg = std::trunc(-(pitch_ + att_bias_[1]) * 1800.0 / PI + noise(att_noise_tenths_)) / 10.0;
            m.yaw_deg = std::trunc(std::fmod(yaw_ * 180.0 / PI + 360.0, 360.0));
            att_pub_->publish(m);
            rate_level_->set_attitude(now, m.roll_deg, m.pitch_deg);
            ++ticks_;
        }
        if (due("altitude", now)) {
            aigp_msgs::msg::FcAltitude m;
            m.header = header(now);
            m.alt_m = std::trunc(-p_[2] * 100.0) / 100.0;
            m.vario_mps = std::trunc(-v_[2] * 100.0) / 100.0;
            alt_pub_->publish(m);
            ++ticks_;
        }
        if (due("status", now)) {
            aigp_msgs::msg::FcStatus m;
            m.header = header(now);
            m.armed = armed_;
            m.mode_flags = (armed_ ? 1u : 0u) | 2u | (override_on() ? 8u : 0u);
            m.sensor_flags = 1 | 2 | 32;               // ACC | BARO | GYRO
            m.pid_profile = 2;
            if (armed_) m.modes_active.push_back("ARM");
            m.modes_active.push_back("ANGLE");
            if (override_on()) m.modes_active.push_back("MSP OVERRIDE");
            status_pub_->publish(m);
            ++ticks_;
            link_state(now);
        }
        if (due("rc", now)) {
            const std::vector<int> raw = raw_rc();
            aigp_msgs::msg::FcRc m;
            m.header = header(now);
            m.channels = {static_cast<uint16_t>(raw[0]), static_cast<uint16_t>(raw[1]), static_cast<uint16_t>(raw[3]),
                          static_cast<uint16_t>(raw[2])};      // function order: roll, pitch, yaw, throttle
            for (size_t k = 4; k < raw.size(); ++k) m.channels.push_back(static_cast<uint16_t>(raw[k]));
            rc_pub_->publish(m);
            ++ticks_;
        }
        if (due("battery", now)) {
            aigp_msgs::msg::FcBattery m;
            m.header = header(now);
            if (quad_) {                               // the quad's pack: rest voltage less the sag
                m.voltage_v = std::trunc(quad_->voltage() * 100.0) / 100.0;
                m.amps = std::trunc(quad_->current() * 100.0) / 100.0;
                m.mah = static_cast<int>(quad_->used_mah());
            } else {
                m.voltage_v = 4.1 * static_cast<double>(cells_);
                m.amps = 5.12;
                m.mah = 350;
            }
            bat_pub_->publish(m);
            ++ticks_;
        }
        publish_truth(now);
    }

    void publish_truth(double now) {
        if (now >= next_truth_) {
            next_truth_ = now + truth_dt_;
            aigp_msgs::msg::EstimatorState m;
            m.header = header(now, FRAME_WORLD);
            m.p = p_;
            m.v = v_;
            m.rpy = {roll_, pitch_, yaw_};
            {
                // the attitude quaternion (FRD to NED, ZYX): half angles
                const double hr = std::cos(roll_ / 2), gr = std::sin(roll_ / 2), hp = std::cos(pitch_ / 2), gp = std::sin(pitch_ / 2);
                const double hy = std::cos(yaw_ / 2), gy = std::sin(yaw_ / 2);
                m.q = {hr * hp * hy + gr * gp * gy, gr * hp * hy - hr * gp * gy, hr * gp * hy + gr * hp * gy, hr * hp * gy - gr * gp * hy};
            }
            if (fp_) {                                 // the first-principles plant flies (plant_file:=)
                const auto& w = fp_->body().w;
                m.w_body = {w.x(), w.y(), w.z()};
            } else if (quad_) {
                m.w_body = {quad_->w().x(), quad_->w().y(), quad_->w().z()};
            } else {
                const double cr = std::cos(roll_), sr = std::sin(roll_), cp = std::cos(pitch_), sp = std::sin(pitch_);
                m.w_body = {roll_rate_ - yaw_rate_ * sp, pitch_rate_ * cr + yaw_rate_ * sr * cp, -pitch_rate_ * sr + yaw_rate_ * cr * cp};
            }
            m.armed = armed_;
            truth_pub_->publish(m);
        }
        if (plant_dt_ > 0.0 && quad_ && now >= next_plant_) {
            next_plant_ = now + plant_dt_;
            // t, p(3), v(3), q wxyz(4), w body(3), thrust FR RR RL FL(4), the motor ceiling, the sticks
            // roll pitch yaw throttle(4), armed, struck: 25 values. Under plant_file:= the first-principles plant
            // flies (quad_ only carries the gates): its state, and NaN for the ceiling it does not have
            std_msgs::msg::Float64MultiArray d;
            const Eigen::Quaterniond q = fp_ ? fp_->body().q : quad_->q();
            const aigp::sim::Vec3 w = fp_ ? fp_->body().w : quad_->w();
            d.data = {now, p_[0], p_[1], p_[2], v_[0], v_[1], v_[2], q.w(), q.x(), q.y(), q.z(), w.x(), w.y(), w.z()};
            for (double t : fp_ ? fp_->thrust() : quad_->thrust()) d.data.push_back(t);
            d.data.push_back(fp_ ? std::nan("") : quad_->motor_ceiling_n());
            for (double x : last_sticks_) d.data.push_back(x);
            d.data.push_back(armed_ ? 1.0 : 0.0);
            d.data.push_back((fp_ ? fp_->struck() : quad_->struck()) ? 1.0 : 0.0);
            plant_pub_->publish(d);
        }
    }

    void link_state(double now) {
        aigp_msgs::msg::FcLink l;
        l.header = header(now);
        l.open = true;
        if (dead_) l.error = "OSError: fault: link lost";
        l.ticks = ticks_;
        l.imu_hz = (dead_ || now < silent_until_) ? 0.0 : hz_["imu"];
        if (msp_) l.rc_sent.assign(msp_->begin(), msp_->end());
        l.frames_sent = frames_;
        l.rc_tuning = rc_tuning_;
        l.rx_map = rx_map_;
        l.boxes = {"ARM", "ANGLE", "HORIZON", "MSP OVERRIDE", "BEEPER"};
        link_pub_->publish(l);
    }

    // The map's openings seen from the true pose (seqlib.fakes.FakeMapGateSource's rule)
    void sightings(double now) {
        while (!queue_.empty() && queue_.front().first <= now) {
            sight_pub_->publish(queue_.front().second);
            queue_.pop_front();
        }
        if (now < next_frame_) return;
        next_frame_ = std::max(next_frame_ + 1.0 / vision_fps_, now - 1.0 / vision_fps_);
        const bool out = drop_ && phase_ == "COURSE" && now - t_phase_ >= drop_->first && now - t_phase_ < drop_->second;
        const double cr = std::cos(roll_), sr = std::sin(roll_), cp = std::cos(pitch_), sp = std::sin(pitch_);
        const double cy = std::cos(yaw_), sy = std::sin(yaw_);
        // R^T (NED to body), ZYX
        const double R[3][3] = {{cp * cy, cp * sy, -sp},
                                {sr * sp * cy - cr * sy, sr * sp * sy + cr * cy, sr * cp},
                                {cr * sp * cy + sr * sy, cr * sp * sy - sr * cy, cr * cp}};
        aigp_msgs::msg::SightingArray arr;
        arr.header = header(now, FRAME_BODY);
        arr.frame = static_cast<int32_t>(n_frames_);
        arr.det_ms = 0.0;
        for (size_t i = 0; i < gates_.size() && !out; ++i) {
            const Gate& gt = gates_[i];
            const std::array<double, 3> d{gt.p[0] - p_[0], gt.p[1] - p_[1], gt.p[2] - p_[2]};
            std::array<double, 3> rel{}, n{};
            const double side = ((p_[0] - gt.p[0]) * gt.axis[0] + (p_[1] - gt.p[1]) * gt.axis[1] + (p_[2] - gt.p[2]) * gt.axis[2]) > 0 ? 1.0 : -1.0;
            for (int r = 0; r < 3; ++r) {
                rel[r] = R[r][0] * d[0] + R[r][1] * d[1] + R[r][2] * d[2];
                n[r] = side * (R[r][0] * gt.axis[0] + R[r][1] * gt.axis[1] + R[r][2] * gt.axis[2]);   // toward the drone
            }
            const double range = std::sqrt(rel[0] * rel[0] + rel[1] * rel[1] + rel[2] * rel[2]);
            if (rel[0] <= 0.3 || range > 25.0 || std::fabs(std::atan2(rel[1], rel[0])) > 35.0 * PI / 180.0) continue;
            aigp_msgs::msg::Sighting s;
            s.t_cap = now;
            s.frame = static_cast<int32_t>(n_frames_);
            s.det = static_cast<int32_t>(i);
            for (int r = 0; r < 3; ++r) s.pos_body[r] = rel[r] + noise(1.0) * 0.01 * range;
            s.has_normal = true;
            s.normal_body = n;
            s.range_trusted = true;
            s.range_sigma_m = std::nan("");
            s.reproj_px = 0.5;
            s.area_px = 2.0e6 / std::max(range * range, 1.0);
            s.method = "fake";
            arr.sightings.push_back(s);
        }
        ++n_frames_;
        if (!arr.sightings.empty()) queue_.emplace_back(now + vision_latency_s_, arr);
    }

    // vision:=corners: the drone's calibrated camera (camera_intrinsics.json, scaled to the tap) and
    // the map's gates as the plant's frames
    void make_corner_sensor(const YAML::Node& b, const YAML::Node& sm) {
        const std::string file = declare_parameter<std::string>("camera_file", "");
        if (file.empty()) throw std::runtime_error("sim: vision:=corners needs camera_file:= (calibration/<drone>/camera_intrinsics.json)");
        const YAML::Node c = YAML::LoadFile(file);
        const double tap = declare_parameter<double>("camera_tap_width", 960.0);
        const double w0 = c["image_width"].as<double>(), sc = tap > 0.0 ? tap / w0 : 1.0;
        aigp::sim::CornerSensorCfg cfg;
        cfg.cam.fx = c["camera_matrix"][0][0].as<double>() * sc;
        cfg.cam.cx = c["camera_matrix"][0][2].as<double>() * sc;
        cfg.cam.fy = c["camera_matrix"][1][1].as<double>() * sc;
        cfg.cam.cy = c["camera_matrix"][1][2].as<double>() * sc;
        cfg.cam.width = static_cast<int>(std::lround(w0 * sc));
        cfg.cam.height = static_cast<int>(std::lround(c["image_height"].as<double>() * sc));
        for (const auto& d : c["distortion_coefficients"][0]) cfg.cam.dist.push_back(d.as<double>());
        const double file_tilt = c["camera_tilt_deg"] ? c["camera_tilt_deg"].as<double>() : 0.0;
        const double tilt = declare_parameter<double>("camera_tilt_deg", std::nan(""));
        cfg.cam.tilt_deg = std::isfinite(tilt) ? tilt : file_tilt;
        if (c["camera_offset_body_m"])
            for (int k = 0; k < 3; ++k) cfg.cam.offset_body(k) = c["camera_offset_body_m"][k].as<double>();
        cfg.noise_px = declare_parameter<double>("corner_noise_px", 0.4);
        cfg.occlusion = declare_parameter<bool>("corner_occlusion", true);
        cfg.far_publish_max_range_m = declare_parameter<double>("corner_far_m", 18.0);
        // the detector's normal-tilt rule, |normal z| in the BODY frame (observe.cpp max_gate_normal_tilt_z
        // 0.45): a what-if knob; above 1 it never fires (the map fusion's own levelled test stays)
        cfg.max_normal_tilt_z = declare_parameter<double>("corner_normal_tilt_z", 0.45);
        // --gate-upright for the corner camera: body (the flown rule) | level (gate_upright.py)
        const std::string upr = declare_parameter<std::string>("corner_upright", "body");
        if (upr != "body" && upr != "level")
            throw std::runtime_error("sim_node: corner_upright must be body or level, not '" + upr + "'");
        cfg.upright_level = upr == "level";
        std::vector<aigp::sim::Gate> gates;
        for (const auto& gt : b["est"]["gates"]) {
            const std::array<double, 3> p = vec3(gt["p"]), ax = vec3(gt["axis"]);
            gates.push_back({gt["label"].as<std::string>(), aigp::sim::Vec3(p[0], p[1], p[2]), aigp::sim::Vec3(ax[0], ax[1], ax[2])});
        }
        aigp::sim::GateFrame frame;
        frame.outer = num(sm["gate"], "outer"), frame.inner = num(sm["gate"], "inner"), frame.depth = num(sm["gate"], "depth");
        corners_ = std::make_unique<aigp::sim::CornerSensor>(cfg, gates, frame);
        RCLCPP_INFO(get_logger(), "sim: corner camera %s at %dx%d, fx %.1f, tilt %+.1f deg up, lever arm (%.3f, %.3f, %.3f) m, noise %.2f px, "
                    "%.0f fps, %.0f ms late, occlusion %s", file.c_str(), cfg.cam.width, cfg.cam.height, cfg.cam.fx, cfg.cam.tilt_deg,
                    cfg.cam.offset_body.x(), cfg.cam.offset_body.y(), cfg.cam.offset_body.z(), cfg.noise_px, vision_fps_,
                    vision_latency_s_ * 1e3, cfg.occlusion ? "on" : "off");
    }

    // vision:=corners: one frame of the corner camera at the plant's true pose, now
    void corner_sightings(double now) {
        while (!queue_.empty() && queue_.front().first <= now) {
            sight_pub_->publish(queue_.front().second);
            queue_.pop_front();
        }
        if (now < next_frame_) return;
        next_frame_ = std::max(next_frame_ + 1.0 / vision_fps_, now - 1.0 / vision_fps_);
        const bool out = drop_ && phase_ == "COURSE" && now - t_phase_ >= drop_->first && now - t_phase_ < drop_->second;
        Eigen::Quaterniond q;
        if (quad_) q = quad_->q();
        else q = Eigen::AngleAxisd(yaw_, Eigen::Vector3d::UnitZ()) * Eigen::AngleAxisd(pitch_, Eigen::Vector3d::UnitY()) *
                 Eigen::AngleAxisd(roll_, Eigen::Vector3d::UnitX());
        const aigp::sim::Vec3 p(p_[0], p_[1], p_[2]);
        const aigp::sim::CornerFrame f = corners_->measure(p, q, rng_);
        aigp_msgs::msg::SightingArray arr;
        arr.header = header(now, FRAME_BODY);
        arr.frame = static_cast<int32_t>(n_frames_);
        arr.det_ms = 0.0;
        arr.has_level_rp = true;
        arr.level_rp = {roll_, pitch_};
        int det = 0;
        if (!out) {
            for (const aigp::sim::CornerSighting& c : f.sightings) {
                aigp_msgs::msg::Sighting s;
                s.t_cap = now;
                s.frame = static_cast<int32_t>(n_frames_);
                s.det = det++;
                s.pos_body = {c.pos_body.x(), c.pos_body.y(), c.pos_body.z()};
                s.has_normal = c.has_normal;
                if (c.has_normal) s.normal_body = {c.normal_body.x(), c.normal_body.y(), c.normal_body.z()};
                s.range_trusted = c.range_trusted;
                s.range_sigma_m = c.range_sigma_m;
                s.reproj_px = c.reproj_px;
                s.area_px = c.area_px;
                s.method = c.method;
                s.opening_center = c.opening_center;
                arr.sightings.push_back(s);
            }
        }
        // the views: t_cap, the frame, dropped, then per gate in front of the camera (14 each): gate, range,
        // u, v, centre in the picture, size px, roll deg, az deg, el deg, outer seen, inner seen, hidden, used, published
        std_msgs::msg::Float64MultiArray vm;
        vm.data = {now, static_cast<double>(n_frames_), out ? 1.0 : 0.0};
        for (const aigp::sim::GateView& v : f.views)
            vm.data.insert(vm.data.end(), {static_cast<double>(v.gate), v.range_m, v.u, v.v, v.centre_in_image ? 1.0 : 0.0, v.size_px,
                                           v.roll_deg, v.az_deg, v.el_deg, static_cast<double>(v.n_outer), static_cast<double>(v.n_inner),
                                           static_cast<double>(v.n_hidden), static_cast<double>(v.used), static_cast<double>(v.published)});
        views_pub_->publish(vm);
        ++n_frames_;
        queue_.emplace_back(now + vision_latency_s_, arr);   // empty frames too, as the detector node publishes them
    }

    SessionClock clock_;
    EventPub events_;
    double time_scale_ = 1.0;
    rclcpp::Publisher<rosgraph_msgs::msg::Clock>::SharedPtr clock_pub_;
    std::unique_ptr<aigp::fc_link::TxCore> tx_;
    std::unique_ptr<RateLevel> rate_level_;
    double stall_s_ = 0.0, guard_throttle_ = 0.0, guard_next_ = 0.0, next_rc_ = 0.0, next_link_ = 0.0;
    long guard_gen_ = 0, stalls_seen_ = 0;
    bool guard_open_ = false, fault_fired_ = false, dead_ = false, stall_warned_ = false;
    double fault_after_ = 0.0, silent_until_ = 0.0;
    std::string fault_kind_, fault_phase_, fault_arg_;
    rclcpp::Publisher<std_msgs::msg::String>::SharedPtr key_pub_;
    rclcpp::Publisher<std_msgs::msg::Float64>::SharedPtr stall_pub_;
    rclcpp::Subscription<aigp_msgs::msg::SequencerStatus>::SharedPtr status_sub_;
    double hover_throttle_, thrust_exp_, level_limit_, att_tau_, drag_;
    int mask_;
    long cells_;
    std::vector<Rule> script_;
    std::set<std::pair<size_t, long>> fired_;
    std::string vision_, phase_ = "SETUP";
    double t_phase_ = 0.0;
    long phase_entry_ = 0;
    std::optional<std::pair<double, double>> drop_;
    std::vector<Gate> gates_;
    std::map<std::string, double> hz_, next_;
    std::vector<uint8_t> rc_tuning_, rx_map_{0, 1, 3, 2, 4, 5, 6, 7};     // AETR1234
    ctl::RateCurve yaw_curve_;
    std::mt19937 rng_;
    // the radio and the FC
    std::vector<int> radio_;
    std::optional<std::vector<int>> msp_;
    double stick_delay_s_ = 0.0;
    std::deque<std::pair<double, std::vector<int>>> delayed_;
    std::array<double, 2> att_bias_{0.0, 0.0};
    // the measured disturbances (sim/disturbance.hpp): off by default
    std::string disturbance_name_;
    std::unique_ptr<aigp::sim::Disturbance> dist_;
    bool dist_active_ = false;
    std::array<double, 2> att_bias_deg0_{0.0, 0.0};
    double att_noise_tenths_ = 2.0, imu_delay_mean_s_ = 0.0, imu_last_release_ = 0.0;
    std::array<double, 3> gyro_noise_{8.0, 8.0, 8.0}, acc_noise_{5.0, 5.0, 5.0};
    std::deque<std::pair<double, aigp_msgs::msg::ImuSample>> imu_q_;
    bool disturbance_said_ = false;
    bool armed_ = false;
    long frames_ = 0, ticks_ = 0, imu_n_ = 0, n_frames_ = 0;
    // the plant: the quad's (when the bundle carries one) mirrored here each step, or the toy's own
    std::unique_ptr<aigp::sim::QuadPlant> quad_;
    std::unique_ptr<aigp::sim::BetaflightSitl> bf_;    // fc:=betaflight
    std::unique_ptr<aigp::sim::Plant> fp_;             // plant_file:=, the first-principles plant (fc:=betaflight)
    std::unique_ptr<aigp::sim::Imu> imu_;
    std::unique_ptr<aigp::sim::MspGyro> msp_gyro_;     // the plant file's gyro errors, when it has them
    double mean_omega() const {                         // the rotors' mean speed, rad/s (nothing spins disarmed)
        double w = 0.0;
        for (double o : fp_->omega()) w += 0.25 * o;
        return w;
    }
    // lockstep:=true: the plant's clock, the SITL's MSP port and fc_link's poller on it
    bool lockstep_ = false;
    double t0_ = 0.0, wall_last_ = 0.0, poll_sent_ = 0.0;
    std::unique_ptr<aigp::sim::SitlSerial> fc_port_;
    size_t msp_uart_ = 1;
    aigp::fc_link::Decoder dec_;
    std::unique_ptr<FcTopics> fc_;
    std::unique_ptr<aigp::fc_link::PollSched> sched_;
    std::vector<std::string> poll_names_;
    int poll_cmd_ = -1, poll_index_ = 0;
    long poll_timeouts_ = 0, missed_ = 0, tick_n_ = 0;
    std::deque<double> imu_win_;
    std::deque<std::pair<double, aigp::fc_link::Bytes>> rc_q_;
    double current_scale_ = 1.0;
    std::array<double, 4> motors_{};
    double sim_t_ = 0.0, next_radio_ = 0.0;
    bool radio_said_ = false, motors_said_ = false;
    std::string plant_desc_;
    double quad_acc_ = 0.0;
    bool strike_said_ = false;
    std::array<double, 3> p_{}, v_{}, a_{};
    double roll_ = 0.0, pitch_ = 0.0, yaw_ = 0.0, yaw_rate_ = 0.0, roll_rate_ = 0.0, pitch_rate_ = 0.0;
    double tilt_s_ = 0.0, t_open_ = 0.0;
    double t_last_ = 0.0, next_truth_ = 0.0, next_frame_ = 0.0;
    std::deque<std::pair<double, aigp_msgs::msg::SightingArray>> queue_;
    std::unique_ptr<aigp::sim::CornerSensor> corners_;
    double vision_fps_ = 30.0, vision_latency_s_ = 0.10, truth_dt_ = 0.02, plant_dt_ = 0.0, next_plant_ = 0.0;
    std::array<double, 4> last_sticks_{0.0, 0.0, 0.0, 0.0};
    rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr plant_pub_, views_pub_;

    rclcpp::Publisher<aigp_msgs::msg::ImuSample>::SharedPtr imu_pub_;
    rclcpp::Publisher<aigp_msgs::msg::FcAttitude>::SharedPtr att_pub_;
    rclcpp::Publisher<aigp_msgs::msg::FcAltitude>::SharedPtr alt_pub_;
    rclcpp::Publisher<aigp_msgs::msg::FcStatus>::SharedPtr status_pub_;
    rclcpp::Publisher<aigp_msgs::msg::FcRc>::SharedPtr rc_pub_;
    rclcpp::Publisher<aigp_msgs::msg::FcBattery>::SharedPtr bat_pub_;
    rclcpp::Publisher<aigp_msgs::msg::FcLink>::SharedPtr link_pub_;
    rclcpp::Publisher<aigp_msgs::msg::EstimatorState>::SharedPtr truth_pub_;
    rclcpp::Publisher<std_msgs::msg::Float64MultiArray>::SharedPtr motors_pub_;
    rclcpp::Publisher<aigp_msgs::msg::SightingArray>::SharedPtr sight_pub_;
    rclcpp::Subscription<aigp_msgs::msg::StickCommand>::SharedPtr cmd_sub_;
    rclcpp::Subscription<aigp_msgs::msg::PhaseEvent>::SharedPtr seq_sub_;
    rclcpp::TimerBase::SharedPtr timer_;
};

int main(int argc, char** argv) {
    aigp::init(argc, argv);
    rclcpp::spin(std::make_shared<SimNode>());
    rclcpp::shutdown();
    return 0;
}
