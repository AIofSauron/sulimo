// log_replay_node -- a recorded run's FC inputs in place of the FC link: the ROS graph's side of
// tools/replay (docs/testing/replay.md). It reads a flight.aigplog and publishes every fc_imu,
// fc_attitude, fc_altitude, fc_status, fc_rc and fc_battery record as the message fc_link would
// have published, at its recorded time moved onto this session's clock:
//
//     session time = t_start + (recorded time - rec_t0)
//
// `rec_t0` and `t_start` are parameters, shared with image_source_node (source:=mkv), so the
// recorded pictures and the recorded IMU stay on one clock. The pilot of the recording arms,
// gives the override and takes it back through the recorded status and RC: the sequencer follows
// the same pilot the flight had. Open loop: what the stack commands does not move the recorded
// drone, as in the Python replay.
//
// What the log does not carry about the FC comes from parameters (the replay case states them:
// tools/replay/cases.yaml): `box_ids` (MSP_BOXIDS), `rc_tuning` (MSP_RC_TUNING), `sensor_flags`,
// `pid_profile`. The RC stream is fc_link's transmitter core, so /fc/link carries the frame the
// stack is streaming (PREFLIGHT's echo check reads the recorded MSP_RC against it).
//
//   out   /fc/imu, /fc/attitude, /fc/altitude, /fc/status, /fc/rc, /fc/battery, /fc/link
//   in    /cmd/sticks
//
// Two recorders write these topics, with different fields: the flight stack (native/logging/topics.hpp: fc_imu t_sent ax..gz,
// fc_status armed mode_flags arming_disable_flags, fc_rc fn0..fnN, ...) and onboard/sysid_logger.py, the read-only logger of a
// piloted flight (every record leads with seq and rtt_ms; fc_imu acc_x..gyro_z + mag, fc_status armed modes flight_mode_flags ...,
// fc_rc roll_us pitch_us yaw_us throttle_us auxN_us, fc_battery voltage_v current_a mah_drawn, fc_altitude altitude_m vario_m_s).
// Each record is read BY FIELD NAME into the flight's layout (2026-11-25; before, the values were taken by position, which turned a
// sysid_logger run's seq / rtt into IMU counts and RC channels). A sysid_logger IMU sample's send time is its arrival less rtt_ms.
// A topic whose fields are neither is refused, by name.
//
// When the recording ends the link goes silent, as the Python replay's inputs run out. With
// `exit_at_end` (default true) the node ends the session `end_hold_s` later (/seq/end: the
// sequencer closes its run, as the Python replay's close_session does) and then ends itself, and
// the launch with it.
#include <deque>
#include <optional>

#include <rosgraph_msgs/msg/clock.hpp>

#include <std_msgs/msg/empty.hpp>

#include "aigp_msgs/msg/fc_altitude.hpp"
#include "aigp_msgs/msg/fc_attitude.hpp"
#include "aigp_msgs/msg/fc_battery.hpp"
#include "aigp_msgs/msg/fc_link.hpp"
#include "aigp_msgs/msg/fc_rc.hpp"
#include "aigp_msgs/msg/fc_status.hpp"
#include "aigp_msgs/msg/imu_sample.hpp"
#include "aigp_msgs/msg/stick_command.hpp"
#include "aigp_nodes/common.hpp"
#include "fc_link/fc_link_core.hpp"

using namespace aigp;
namespace msg = aigp_msgs::msg;
namespace fl = aigp::fc_link;

class LogReplayNode : public rclcpp::Node {
   public:
    LogReplayNode() : Node("log_replay"), clock_(*this), events_(*this, clock_) {
        const YAML::Node b = load_bundle(*this);
        const YAML::Node fc = b["fc"];
        const std::string path = declare_parameter<std::string>("log", "");
        if (path.empty()) throw std::runtime_error("log_replay: log:=<flight.aigplog>");
        rec_t0_ = declare_parameter<double>("rec_t0", -1.0);
        t_start_ = declare_parameter<double>("t_start", -1.0);
        exit_at_end_ = declare_parameter<bool>("exit_at_end", true);
        end_hold_s_ = declare_parameter<double>("end_hold_s", 3.0);
        // time_scale < 1 (replay.launch.py time_scale:=, 2026-11-11): this node's clock runs at that fraction of real time and is the
        // graph's /clock (every other node on use_sim_time), as sim_node's paced clock: the recording plays slower than it flew, so a
        // detector slower than the camera still sees every frame and no row goes stale (deterministic comparisons; not a flight mode)
        time_scale_ = declare_parameter<double>("time_scale", 1.0);
        if (time_scale_ != 1.0) {
            clock_.set_scale(time_scale_);
            clock_pub_ = create_publisher<rosgraph_msgs::msg::Clock>("/clock", rclcpp::QoS(rclcpp::KeepLast(1)).best_effort());
        }
        sensor_flags_ = static_cast<uint16_t>(declare_parameter<int>("sensor_flags", 35));
        pid_profile_ = static_cast<uint8_t>(declare_parameter<int>("pid_profile", 0));
        for (int64_t v : declare_parameter<std::vector<int64_t>>("rc_tuning", std::vector<int64_t>{})) rc_tuning_.push_back(static_cast<uint8_t>(v));
        std::map<int, std::string> names;
        for (const auto& kv : fc["box_names"]) names[kv.first.as<int>()] = kv.second.as<std::string>();
        for (int64_t id : declare_parameter<std::vector<int64_t>>("box_ids", std::vector<int64_t>{})) {
            auto it = names.find(static_cast<int>(id));
            boxes_.push_back(it == names.end() ? "BOX" + std::to_string(id) : it->second);
        }

        // the recording's FC records, in the file's order (they were written in time order)
        aigplog::LogReader reader(path, true);
        aigplog::Record r;
        while (reader.next(r)) {
            if (r.type != aigplog::Record::DATA || r.topic.rfind("fc_", 0) != 0) continue;
            const double t = static_cast<double>(r.timestamp_ns) * 1e-9;
            std::optional<std::vector<aigplog::Value>> v = canonical(r.topic, r.fields, r.values, t);
            if (v) recs_.push_back(Rec{t, r.topic, std::move(*v)});
        }
        if (recs_.empty()) throw std::runtime_error("log_replay: no fc_* records in " + path);
        std::stable_sort(recs_.begin(), recs_.end(), [](const Rec& a, const Rec& c) { return a.t < c.t; });
        if (rec_t0_ < 0) rec_t0_ = recs_.front().t;
        if (t_start_ < 0) t_start_ = clock_.now() + 1.0;
        while (next_ < recs_.size() && recs_[next_].t < rec_t0_) ++next_;

        imu_pub_ = create_publisher<msg::ImuSample>("/fc/imu", qos_sensor());
        att_pub_ = create_publisher<msg::FcAttitude>("/fc/attitude", qos_sensor());
        alt_pub_ = create_publisher<msg::FcAltitude>("/fc/altitude", qos_latest());
        status_pub_ = create_publisher<msg::FcStatus>("/fc/status", qos_latest());
        rc_pub_ = create_publisher<msg::FcRc>("/fc/rc", qos_latest());
        bat_pub_ = create_publisher<msg::FcBattery>("/fc/battery", qos_latest());
        link_pub_ = create_publisher<msg::FcLink>("/fc/link", qos_latest());
        stop_pub_ = create_publisher<std_msgs::msg::Empty>("/seq/end", qos_command());
        tx_ = std::make_unique<fl::TxCore>(fc["rc_hz"].as<double>(), 8, fc["max_throttle"].as<double>(), 1.0, fc["cmd_timeout_s"].as<double>(),
                                           fl::IDX_AUX1);
        tx_->set_control(clock_.now(), 0.0, 0.0, 0.0, 0.0);
        cmd_sub_ = create_subscription<msg::StickCommand>("/cmd/sticks", qos_latest(), [this](msg::StickCommand::SharedPtr m) {
            try {
                tx_->set_control(clock_.now(), m->roll, m->pitch, m->yaw, m->throttle);
            } catch (const std::exception&) {
            }
        });
        timer_ = create_wall_timer(std::chrono::milliseconds(1), [this] { step(); });
        RCLCPP_INFO(get_logger(), "log replay: %zu FC records over %.1f s from %s; recorded %.3f s plays at %.3f s", recs_.size(),
                    recs_.back().t - rec_t0_, path.c_str(), rec_t0_, t_start_);
    }

   private:
    struct Rec {
        double t;
        std::string topic;
        std::vector<aigplog::Value> v;
    };
    static double num(const aigplog::Value& v) {
        if (std::holds_alternative<double>(v)) return std::get<double>(v);
        if (std::holds_alternative<int64_t>(v)) return static_cast<double>(std::get<int64_t>(v));
        if (std::holds_alternative<bool>(v)) return std::get<bool>(v) ? 1.0 : 0.0;
        return 0.0;
    }
    static int64_t integer(const aigplog::Value& v) { return static_cast<int64_t>(num(v)); }

    // A record's values in the flight's layout (the emit() order), read by field name from either recorder; a topic emit() does
    // not publish (fc_motor, fc_esc, fc_gps of a sysid_logger run) as recorded. Throws on a topic whose fields it cannot place.
    static std::optional<std::vector<aigplog::Value>> canonical(const std::string& topic, const std::vector<std::string>& f,
                                                              const std::vector<aigplog::Value>& v, double t) {
        auto idx = [&](std::initializer_list<const char*> names) -> long {
            for (const char* n : names)
                for (size_t i = 0; i < f.size() && i < v.size(); ++i)
                    if (f[i] == n) return static_cast<long>(i);
            return -1;
        };
        auto pick = [&](std::initializer_list<std::initializer_list<const char*>> cols) {
            std::vector<aigplog::Value> out;
            for (const auto& names : cols) {
                const long i = idx(names);
                if (i < 0) {
                    std::string want;
                    for (const char* n : names) want += std::string(want.empty() ? "" : "|") + n;
                    std::string have;
                    for (const auto& x : f) have += (have.empty() ? "" : " ") + x;
                    throw std::runtime_error("log_replay: " + topic + " has no field " + want + " (fields: " + have + ")");
                }
                out.push_back(v[static_cast<size_t>(i)]);
            }
            return out;
        };
        if (topic == "fc_imu") {
            std::vector<aigplog::Value> out = pick({{"ax", "acc_x"}, {"ay", "acc_y"}, {"az", "acc_z"}, {"gx", "gyro_x"}, {"gy", "gyro_y"},
                                                    {"gz", "gyro_z"}});
            const long ts = idx({"t_sent"}), rtt = idx({"rtt_ms"});
            const double t_sent = ts >= 0 ? num(v[static_cast<size_t>(ts)]) : rtt >= 0 ? t - num(v[static_cast<size_t>(rtt)]) * 1e-3 : t;
            out.insert(out.begin(), aigplog::Value(t_sent));
            return out;
        }
        if (topic == "fc_attitude") return pick({{"roll_deg"}, {"pitch_deg"}, {"yaw_deg"}});
        if (topic == "fc_altitude") return pick({{"alt_m", "altitude_m"}, {"vario_mps", "vario_m_s"}});
        if (topic == "fc_status") {
            std::vector<aigplog::Value> out = pick({{"armed"}, {"mode_flags", "flight_mode_flags"}});
            const long a = idx({"arming_disable_flags"});
            const int64_t ad = a >= 0 ? integer(v[static_cast<size_t>(a)]) : 0;
            out.push_back(aigplog::Value(static_cast<int64_t>(ad < 0 ? 0 : ad)));     // sysid_logger: -1 where the reply had none
            return out;
        }
        if (topic == "fc_battery") return pick({{"voltage_v"}, {"amps", "current_a"}, {"mah", "mah_drawn"}});
        if (topic == "fc_rc") {
            // the channels in Betaflight's function order: fn0.. (flight) or roll_us pitch_us yaw_us throttle_us aux1_us.. (sysid_logger)
            std::vector<aigplog::Value> out;
            for (size_t i = 0; i < f.size() && i < v.size(); ++i) {
                const std::string& n = f[i];
                const bool fn = n.size() > 2 && n.rfind("fn", 0) == 0 && n.find_first_not_of("0123456789", 2) == std::string::npos;
                const bool us = n.size() > 3 && n.compare(n.size() - 3, 3, "_us") == 0;
                if (fn || us) out.push_back(v[i]);
            }
            if (out.size() < 4) throw std::runtime_error("log_replay: fc_rc has fewer than 4 channels (fn0.. or roll_us..)");
            return out;
        }
        return v;                                  // another fc_ topic: kept as recorded (emit() counts its tick and publishes nothing)
    }

    void step() {
        if (clock_pub_) {
            rosgraph_msgs::msg::Clock c;
            c.clock = stamp_of(clock_.now());
            clock_pub_->publish(c);
        }
        const double now = clock_.now();
        const double t_rec = rec_t0_ + (now - t_start_);
        while (next_ < recs_.size() && recs_[next_].t <= t_rec) {
            const Rec& r = recs_[next_++];
            emit(r, t_start_ + (r.t - rec_t0_));
        }
        if (now >= next_rc_) {                    // the transmitter's stream
            next_rc_ = std::max(next_rc_ + tx_->period, now);
            rc_sent_ = tx_->frame(now).rc;
            tx_->note_sent();
        }
        if (now >= next_link_) {
            next_link_ = now + 0.2;
            msg::FcLink l;
            l.header = header(now);
            l.open = true;
            l.ticks = ticks_;
            while (!rate_win_.empty() && rate_win_.front() < now - 2.0) rate_win_.pop_front();
            l.imu_hz = static_cast<double>(rate_win_.size()) / 2.0;
            for (int v : rc_sent_) l.rc_sent.push_back(static_cast<uint16_t>(v));
            l.frames_sent = tx_->frames_sent;
            l.rc_tuning = rc_tuning_;
            l.rx_map = {0, 1, 3, 2, 4, 5, 6, 7};       // AETR1234: no log carries it, and no flight was flown on another
            l.boxes = boxes_;
            link_pub_->publish(l);
        }
        if (next_ >= recs_.size()) {
            if (t_end_ < 0) {
                t_end_ = now;
                events_("info", "log replay: the recording has ended; the link is silent from here");
            } else if (exit_at_end_ && now - t_end_ > end_hold_s_ && !stop_sent_) {
                stop_sent_ = true;
                stop_pub_->publish(std_msgs::msg::Empty());
            } else if (exit_at_end_ && now - t_end_ > end_hold_s_ + 3.0) {
                rclcpp::shutdown();
            }
        }
    }

    void emit(const Rec& r, double t) {
        ++ticks_;
        if (r.topic == "fc_imu") {
            msg::ImuSample m;
            m.header = header(t, FRAME_BODY);
            m.t_sent = t - (r.t - num(r.v[0]));
            for (size_t i = 0; i < 3; ++i) {
                m.acc_counts[i] = static_cast<int16_t>(integer(r.v[1 + i]));
                m.gyro_counts[i] = static_cast<int16_t>(integer(r.v[4 + i]));
            }
            imu_pub_->publish(m);
            rate_win_.push_back(t);
        } else if (r.topic == "fc_attitude") {
            msg::FcAttitude m;
            m.header = header(t, FRAME_BODY);
            m.roll_deg = num(r.v[0]);
            m.pitch_deg = num(r.v[1]);
            m.yaw_deg = num(r.v[2]);
            att_pub_->publish(m);
        } else if (r.topic == "fc_altitude") {
            msg::FcAltitude m;
            m.header = header(t);
            m.alt_m = num(r.v[0]);
            m.vario_mps = num(r.v[1]);
            alt_pub_->publish(m);
        } else if (r.topic == "fc_status") {
            msg::FcStatus m;
            m.header = header(t);
            m.armed = integer(r.v[0]) != 0;
            m.mode_flags = static_cast<uint32_t>(integer(r.v[1]));
            m.arming_disable_flags = static_cast<uint32_t>(integer(r.v[2]));
            m.sensor_flags = sensor_flags_;
            m.pid_profile = pid_profile_;
            for (size_t i = 0; i < boxes_.size() && i < 32; ++i)
                if (m.mode_flags & (1u << i)) m.modes_active.push_back(boxes_[i]);
            m.arming_disable_reasons = fl::decode_arming_flags(m.arming_disable_flags);
            status_pub_->publish(m);
        } else if (r.topic == "fc_rc") {
            msg::FcRc m;
            m.header = header(t);
            for (const aigplog::Value& v : r.v) m.channels.push_back(static_cast<uint16_t>(integer(v)));
            rc_pub_->publish(m);
        } else if (r.topic == "fc_battery") {
            msg::FcBattery m;
            m.header = header(t);
            m.voltage_v = num(r.v[0]);
            m.amps = num(r.v[1]);
            m.mah = static_cast<int32_t>(integer(r.v[2]));
            bat_pub_->publish(m);
        }
    }

    SessionClock clock_;
    EventPub events_;
    std::vector<Rec> recs_;
    size_t next_ = 0;
    double rec_t0_ = 0.0, t_start_ = 0.0, next_rc_ = 0.0, next_link_ = 0.0, t_end_ = -1.0, end_hold_s_ = 6.0;
    bool exit_at_end_ = true, stop_sent_ = false;
    rclcpp::Publisher<std_msgs::msg::Empty>::SharedPtr stop_pub_;
    long ticks_ = 0;
    uint16_t sensor_flags_ = 0;
    uint8_t pid_profile_ = 0;
    std::vector<uint8_t> rc_tuning_;
    std::vector<std::string> boxes_;
    std::vector<int> rc_sent_;
    std::deque<double> rate_win_;
    std::unique_ptr<fl::TxCore> tx_;

    rclcpp::Publisher<msg::ImuSample>::SharedPtr imu_pub_;
    rclcpp::Publisher<msg::FcAttitude>::SharedPtr att_pub_;
    rclcpp::Publisher<msg::FcAltitude>::SharedPtr alt_pub_;
    rclcpp::Publisher<msg::FcStatus>::SharedPtr status_pub_;
    rclcpp::Publisher<msg::FcRc>::SharedPtr rc_pub_;
    rclcpp::Publisher<msg::FcBattery>::SharedPtr bat_pub_;
    rclcpp::Publisher<msg::FcLink>::SharedPtr link_pub_;
    rclcpp::Subscription<msg::StickCommand>::SharedPtr cmd_sub_;
    rclcpp::TimerBase::SharedPtr timer_;
    double time_scale_ = 1.0;
    rclcpp::Publisher<rosgraph_msgs::msg::Clock>::SharedPtr clock_pub_;
};

int main(int argc, char** argv) {
    aigp::init(argc, argv);
    rclcpp::spin(std::make_shared<LogReplayNode>());
    rclcpp::shutdown();
    return 0;
}
