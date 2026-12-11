// logger_node -- the run's files (module 7 of the design). It owns aigplog::FlightLog, the C++
// the Python process logs with under --native-log: the pre-roll ring, runs/NNNN_<name>/,
// flight.aigplog, events.txt, meta.json. Every other node only publishes.
//
//   in    /log/records     a record in the log's declared schema (est, cmd, alt, hover, course,
//                          mapgate, assoc, ...), from the node that computed it
//         /seq/events      every event: events.txt, the console, the `event` topic
//         /fc/imu, /fc/attitude, /fc/altitude, /fc/status, /fc/rc, /fc/battery, /camera/frames
//                          the typed streams, written as fc_imu, fc_attitude, ..., camera_frame
//         /seq/run         the sequencer opens and closes the run
// It also times the laps of a COURSE run from the `cmd` records' position (control/lap_timer.hpp): a `lap` event each.
//   out   /log/status      open, the run's directory, the free space, the age of the last
//                          record (PREFLIGHT's `logging` check)
//
// `sink` = aigplog (default) or rosbag2. With rosbag2 the run directory also gets bag/: every
// topic of the graph as its ROS message (rosbag2, sqlite3), with the same pre-roll.
// tools/ros2/bag_to_csv.py turns a bag into the csv/<topic>.csv files export_aigplog.py writes.
#include <mutex>
#include <deque>
#include <filesystem>

#include <rclcpp/generic_subscription.hpp>
#include <rclcpp/serialized_message.hpp>
#include <rosbag2_cpp/writer.hpp>

#include "aigp_msgs/msg/camera_frame.hpp"
#include "aigp_msgs/msg/fc_altitude.hpp"
#include "aigp_msgs/msg/fc_attitude.hpp"
#include "aigp_msgs/msg/fc_battery.hpp"
#include "aigp_msgs/msg/fc_rc.hpp"
#include "aigp_msgs/msg/fc_status.hpp"
#include "aigp_msgs/msg/imu_sample.hpp"
#include "aigp_msgs/msg/logger_status.hpp"
#include "aigp_msgs/msg/run_command.hpp"
#include "aigp_nodes/common.hpp"
#include "control/lap_timer.hpp"
#include "pyfmt.hpp"

using namespace aigp;
namespace msg = aigp_msgs::msg;
using aigplog::Value;

namespace {

struct BagTopic {
    const char* name;
    const char* type;
    int qos;                 // 0 sensor (best effort), 1 reliable, 2 events (transient local)
};
const BagTopic BAG_TOPICS[] = {
    {"/fc/imu", "aigp_msgs/msg/ImuSample", 0},           {"/fc/attitude", "aigp_msgs/msg/FcAttitude", 0},
    {"/fc/altitude", "aigp_msgs/msg/FcAltitude", 1},     {"/fc/status", "aigp_msgs/msg/FcStatus", 1},
    {"/fc/rc", "aigp_msgs/msg/FcRc", 1},                 {"/fc/battery", "aigp_msgs/msg/FcBattery", 1},
    {"/fc/link", "aigp_msgs/msg/FcLink", 1},             {"/est/state", "aigp_msgs/msg/EstimatorState", 1},
    {"/est/fusion", "aigp_msgs/msg/FusionStatus", 1},    {"/est/mapgate", "aigp_msgs/msg/MapGateResult", 1},
    {"/est/assoc", "aigp_msgs/msg/AssocStatus", 1},      {"/vision/sightings", "aigp_msgs/msg/SightingArray", 1},
    {"/camera/frames", "aigp_msgs/msg/CameraFrame", 1},  {"/cmd/sticks", "aigp_msgs/msg/StickCommand", 1},
    {"/seq/status", "aigp_msgs/msg/SequencerStatus", 1}, {"/seq/phase", "aigp_msgs/msg/PhaseEvent", 2},
    {"/seq/events", "aigp_msgs/msg/Event", 2},           {"/seq/cmd", "aigp_msgs/msg/Cmd", 1},
    {"/seq/guidance_cmd", "aigp_msgs/msg/GuidanceCommand", 1}, {"/seq/est_cmd", "aigp_msgs/msg/EstimatorCommand", 1},
    {"/seq/run", "aigp_msgs/msg/RunCommand", 1},         {"/guidance/status", "aigp_msgs/msg/GuidanceStatus", 1},
    {"/log/records", "aigp_msgs/msg/LogRecord", 1},      {"/sim/truth", "aigp_msgs/msg/EstimatorState", 1}, {"/est/filter_state", "aigp_msgs/msg/EstimatorState", 1},
    {"/sim/plant", "std_msgs/msg/Float64MultiArray", 1}, {"/sim/corner_views", "std_msgs/msg/Float64MultiArray", 1},
};

}  // namespace

class LoggerNode : public rclcpp::Node {
   public:
    std::string node_params_json_;
    std::mutex facts_mu_;
    std::vector<std::pair<std::string, std::string>> facts_;   // start-up facts of other nodes, held until a run opens
    LoggerNode() : Node("logger"), clock_(*this) {
        get_parameter("bundle", bundle_path_);
        const YAML::Node b = load_bundle(*this);
        get_parameter("bundle", bundle_path_);
        preroll_s_ = b["log"]["preroll_s"].as<double>();
        log_ = std::make_unique<aigplog::FlightLog>(b["log"]["runs_dir"].as<std::string>(), preroll_s_, true);
        log_->console = b["seq"]["console"].as<std::string>();
        for (const auto& a : b["argv"]) argv_.push_back(a.as<std::string>());
        aigp::BundleParams bp(*this, b, bundle_path_);
        bag_ = bp.get<std::string>("sink", "aigplog") == "rosbag2";
        node_params_json_ = bp.json();
        make_lap_timer(b);

        status_pub_ = create_publisher<msg::LoggerStatus>("/log/status", qos_latest());
        subs_.push_back(create_subscription<msg::LogRecord>("/log/records", qos_log(), [this](msg::LogRecord::SharedPtr m) {
            log_->pub(m->topic, m->fields, values_of(*m), time_of(m->header.stamp));
            ++records_;
            if (lap_timer_ && m->topic == "cmd") time_lap(*m);
        }));
        subs_.push_back(create_subscription<msg::Event>("/seq/events", qos_events(), [this](msg::Event::SharedPtr m) {
            if ((m->kind == "node_params" || m->kind == "engine_loaded") && !log_->is_open()) {
                // a node's start-up facts (its parameters, the engine it loaded) are published before the run opens: held, and written at its start
                std::lock_guard<std::mutex> lk(facts_mu_);
                facts_.push_back({m->kind, m->detail});
                return;
            }
            log_->event(time_of(m->header.stamp), m->kind, m->detail);
        }));
        subs_.push_back(create_subscription<msg::ImuSample>("/fc/imu", qos_sensor(), [this](msg::ImuSample::SharedPtr m) {
            put("fc_imu", {Value(m->t_sent), iv(m->acc_counts[0]), iv(m->acc_counts[1]), iv(m->acc_counts[2]), iv(m->gyro_counts[0]),
                           iv(m->gyro_counts[1]), iv(m->gyro_counts[2])}, m->header);
        }));
        subs_.push_back(create_subscription<msg::FcAttitude>("/fc/attitude", qos_sensor(), [this](msg::FcAttitude::SharedPtr m) {
            put("fc_attitude", {Value(m->roll_deg), Value(m->pitch_deg), Value(m->yaw_deg)}, m->header);
        }));
        subs_.push_back(create_subscription<msg::FcAltitude>("/fc/altitude", qos_latest(), [this](msg::FcAltitude::SharedPtr m) {
            put("fc_altitude", {Value(m->alt_m), Value(m->vario_mps)}, m->header);
        }));
        subs_.push_back(create_subscription<msg::FcStatus>("/fc/status", qos_latest(), [this](msg::FcStatus::SharedPtr m) {
            put("fc_status", {iv(m->armed ? 1 : 0), iv(m->mode_flags), iv(m->arming_disable_flags)}, m->header);
        }));
        subs_.push_back(create_subscription<msg::FcBattery>("/fc/battery", qos_latest(), [this](msg::FcBattery::SharedPtr m) {
            put("fc_battery", {Value(m->voltage_v), Value(m->amps), iv(m->mah)}, m->header);
        }));
        subs_.push_back(create_subscription<msg::FcRc>("/fc/rc", qos_latest(), [this](msg::FcRc::SharedPtr m) {
            std::vector<Value> v;
            for (uint16_t c : m->channels) v.push_back(iv(c));
            put("fc_rc", std::move(v), m->header);
        }));
        subs_.push_back(create_subscription<msg::CameraFrame>("/camera/frames", qos_log(), [this](msg::CameraFrame::SharedPtr m) {
            put("camera_frame", {iv(m->frame), iv(m->pts_ns), Value(m->t_handoff_s), Value(m->dt_ms), Value(m->latency_ms)}, m->header);
        }));
        subs_.push_back(create_subscription<msg::RunCommand>("/seq/run", qos_command(), [this](msg::RunCommand::SharedPtr m) {
            if (m->kind == msg::RunCommand::OPEN) open_run(*m);
            else if (m->kind == msg::RunCommand::CLOSE) {
                // the events the sequencer wrote just before reach the file first
                meta_ = m->meta_json;
                close_timer_ = create_wall_timer(std::chrono::milliseconds(250), [this] {
                    close_timer_->cancel();
                    close_run();
                });
            }
        }));
        if (bag_) {
            for (size_t i = 0; i < sizeof BAG_TOPICS / sizeof BAG_TOPICS[0]; ++i) {
                const BagTopic& t = BAG_TOPICS[i];
                rclcpp::QoS q = t.qos == 0 ? qos_sensor() : t.qos == 2 ? qos_events() : qos_log();
                subs_.push_back(create_generic_subscription(t.name, t.type, q, [this, i](std::shared_ptr<rclcpp::SerializedMessage> m) {
                    const double now = clock_.now();
                    if (writer_) {
                        writer_->write(m, BAG_TOPICS[i].name, BAG_TOPICS[i].type, rclcpp::Time(static_cast<int64_t>(now * 1e9)));
                    } else {
                        ring_.push_back({now, i, m});
                        while (!ring_.empty() && now - ring_.front().t > preroll_s_ + 1.0) ring_.pop_front();
                    }
                }));
            }
        }
        timer_ = create_wall_timer(std::chrono::milliseconds(200), [this] { publish_status(); });
        RCLCPP_INFO(get_logger(), "logger: runs in %s, pre-roll %.1f s, sink %s", log_->base_dir.c_str(), preroll_s_, bag_ ? "aigplog + rosbag2" : "aigplog");
    }

    ~LoggerNode() override {
        if (log_ && log_->is_open()) close_run();
    }

   private:
    static Value iv(long long x) { return Value(static_cast<int64_t>(x)); }

    void put(const char* topic, std::vector<Value> v, const std_msgs::msg::Header& h) {
        const std::vector<std::string> fields = aigplog::declared(topic, v.size()).fields;     // before v is moved from
        log_->pub(topic, fields, std::move(v), time_of(h.stamp));
        ++records_;
    }

    // the lap timer on the course's first gate; none (no lap events) when the run flies no course
    void make_lap_timer(const YAML::Node& b) {
        try {
            const YAML::Node g = b["guidance"]["course"]["gates"][0];
            ctl::LapTimer::P3 c, a;
            for (size_t i = 0; i < 3; ++i) {
                c[i] = g["opening_centre_ned"][i].as<double>();
                a[i] = g["through_axis_ned"][i].as<double>();
            }
            lap_timer_ = std::make_unique<ctl::LapTimer>(c, a);
        } catch (const std::exception&) {
        }
    }

    // a `cmd` record (the control tick): the lap that it completes, as an event
    void time_lap(const msg::LogRecord& m) {
        const std::vector<Value> v = values_of(m);
        ctl::LapTimer::P3 p{NAN, NAN, NAN};
        bool course = false;
        for (size_t i = 0; i < m.fields.size() && i < v.size(); ++i) {
            const std::string& f = m.fields[i];
            if (f == "phase") {
                const std::string* ph = std::get_if<std::string>(&v[i]);
                course = ph && *ph == "COURSE";
            } else if (f == "px" || f == "py" || f == "pz") {
                if (const double* x = std::get_if<double>(&v[i])) p[static_cast<size_t>(f[1] - 'x')] = *x;
            }
        }
        if (!course) {
            lap_timer_->reset();
            laps_ = 0;
            return;
        }
        const double t = time_of(m.header.stamp);
        if (const auto s = lap_timer_->at(t, p)) log_->event(t, "lap", std::to_string(++laps_) + ": " + pyfmt::fixed(*s, 2) + " s");
    }

    void open_run(const msg::RunCommand& m) {
        if (log_->is_open()) close_run();
        meta_.clear();
        const aigplog::FlightLog::Opened o = log_->open(m.name, m.t_from);
        try {
            std::filesystem::copy_file(bundle_path_, o.run_dir + "/bundle.json", std::filesystem::copy_options::overwrite_existing);
            // resolved_run.json: the launch's record of the whole resolution, written beside the bundle (aigp_launch_common.py write_resolved_run)
            const std::string rr = std::filesystem::path(bundle_path_).parent_path().string() + "/resolved_run.json";
            if (std::filesystem::exists(rr)) std::filesystem::copy_file(rr, o.run_dir + "/resolved_run.json", std::filesystem::copy_options::overwrite_existing);
            else log_->event(clock_.now(), "warn", "no resolved_run.json beside the bundle " + bundle_path_ + ": this run's resolution is only in bundle.json");
        } catch (const std::exception& ex) {
            log_->event(clock_.now(), "warn", std::string("bundle not copied into the run: ") + ex.what());
        }
        if (bag_) {
            try {
                writer_ = std::make_unique<rosbag2_cpp::Writer>();
                writer_->open(o.run_dir + "/bag");
                for (const Kept& k : ring_)
                    if (k.t >= m.t_from)
                        writer_->write(k.m, BAG_TOPICS[k.i].name, BAG_TOPICS[k.i].type, rclcpp::Time(static_cast<int64_t>(k.t * 1e9)));
            } catch (const std::exception& ex) {
                writer_.reset();
                log_->event(clock_.now(), "warn", std::string("rosbag2 sink not opened: ") + ex.what());
            }
            ring_.clear();
        }
        {
            std::lock_guard<std::mutex> lk(facts_mu_);
            for (const auto& kv : facts_) log_->event(clock_.now(), kv.first, kv.second);
            facts_.clear();
        }
        log_->event(clock_.now(), "node_params", node_params_json_);
        log_->event(clock_.now(), "logging_started", o.run_dir + ": pre-roll " + std::to_string(o.n) + " records over " + pyfmt::fixed(o.span, 1) + " s");
    }

    void close_run() {
        writer_.reset();
        auto res = log_->close();
        if (!res) return;
        std::string argv = "[";
        for (size_t i = 0; i < argv_.size(); ++i) argv += std::string(i ? ", " : "") + pyfmt::json_str(argv_[i]);
        argv += "]";
        const std::string json = std::string("{\"clock_note\": \"no RTC on the board: wall-clock times restart every boot; t_mono is real\", ") +
                                 "\"stack\": \"ros2\", \"argv\": " + argv + ", \"bundle\": \"bundle.json\", " +
                                 (meta_.empty() ? std::string() : meta_ + ", ") + "\"log\": " + res->second.json() + "}\n";
        aigplog::FlightLog::write_meta(res->first, json);
        uint64_t dropped = 0;
        for (const auto& kv : res->second.dropped) dropped += kv.second;
        std::printf("run saved: %s (%llu records, dropped %llu)\n", res->first.c_str(), static_cast<unsigned long long>(res->second.accepted),
                    static_cast<unsigned long long>(dropped));
        std::fflush(stdout);
        last_run_ = res->first;
        dropped_ += static_cast<long>(dropped);
    }

    void publish_status() {
        msg::LoggerStatus m;
        const double now = clock_.now();
        m.header = header(now);
        m.open = log_->is_open();
        m.run_dir = m.open ? log_->run_dir() : last_run_;
        m.base_dir = log_->base_dir;
        m.free_gb = log_->disk_free_gb();
        m.records = records_;
        m.dropped = dropped_;
        m.last_record_age_s = log_->last_pub_t ? now - *log_->last_pub_t : -1.0;
        status_pub_->publish(m);
    }

    struct Kept {
        double t;
        size_t i;
        std::shared_ptr<rclcpp::SerializedMessage> m;
    };

    SessionClock clock_;
    std::string bundle_path_, meta_, last_run_;
    std::vector<std::string> argv_;
    double preroll_s_ = 0.0;
    bool bag_ = false;
    long records_ = 0, dropped_ = 0;
    std::unique_ptr<ctl::LapTimer> lap_timer_;
    int laps_ = 0;
    std::unique_ptr<aigplog::FlightLog> log_;
    std::unique_ptr<rosbag2_cpp::Writer> writer_;
    std::deque<Kept> ring_;
    std::vector<rclcpp::SubscriptionBase::SharedPtr> subs_;
    rclcpp::Publisher<msg::LoggerStatus>::SharedPtr status_pub_;
    rclcpp::TimerBase::SharedPtr timer_, close_timer_;
};

int main(int argc, char** argv) {
    aigp::init(argc, argv);
    rclcpp::spin(std::make_shared<LoggerNode>());
    rclcpp::shutdown();
    return 0;
}
