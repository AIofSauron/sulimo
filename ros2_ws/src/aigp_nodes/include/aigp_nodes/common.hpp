// common.hpp -- what every AIGP node shares: the configuration bundle, the session clock, the
// QoS profiles and the frames (docs/architecture/cpp-port-and-ros2.md, "The ROS 2 node graph").
//
// Configuration. Python resolves every layer once (tools/ros2/bundle.py) and writes one file;
// each node takes its path as the parameter `bundle` and reads its own section. No node reads a
// YAML layer of the stack, a parameter file or an environment variable.
//
// Clock. Every stamp is on the session clock: the node clock when `use_sim_time` is set (a
// simulator or a bag drives /clock), else CLOCK_MONOTONIC -- the clock the stack has always
// stamped with, and the one the serial driver and the camera stamp their hardware events on.
//
// Frames. NED world (`map_ned`), FRD body (`base_link_frd`); nothing computes in ENU/FLU.
#pragma once

#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <ctime>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <pwd.h>
#include <unistd.h>

#include <rclcpp/rclcpp.hpp>
#include <yaml-cpp/yaml.h>

#include "aigp_nodes/bundle_params.hpp"
#include "aigp_msgs/msg/event.hpp"
#include "aigp_msgs/msg/log_record.hpp"
#include "detector/config_load.hpp"
#include "logging/topic_log.hpp"
#include "logging/topics.hpp"

namespace aigp {

// This user's home directory from the account database (getpwuid), never from $HOME: no node reads an environment variable.
// "" when the account has none.
inline std::string home_dir() {
    const struct passwd* pw = getpwuid(getuid());
    return pw && pw->pw_dir ? std::string(pw->pw_dir) : std::string();
}

inline const char* FRAME_WORLD = "map_ned";
inline const char* FRAME_BODY = "base_link_frd";

// ------------------------------------------------------------------- the bundle ---
inline YAML::Node load_bundle(rclcpp::Node& node) {
    const std::string path = node.declare_parameter<std::string>("bundle", "");
    if (path.empty()) throw std::runtime_error(std::string(node.get_name()) + ": the `bundle` parameter (tools/ros2/bundle.py's file) is not set");
    return YAML::LoadFile(path);
}

inline std::array<double, 3> vec3(const YAML::Node& n) {
    return {n[0].as<double>(), n[1].as<double>(), n[2].as<double>()};
}
inline std::vector<double> vecd(const YAML::Node& n) { return n.as<std::vector<double>>(); }
inline std::vector<std::array<double, 3>> rows3(const YAML::Node& n) {
    std::vector<std::array<double, 3>> out;
    out.reserve(n.size());
    for (const auto& r : n) out.push_back(vec3(r));
    return out;
}

// The accessor the detector's configuration loaders read through (native/detector/config_load.hpp)
struct YamlAcc {
    YAML::Node d;
    explicit YamlAcc(YAML::Node n) : d(std::move(n)) {}
    const YAML::Node at(const char* k) const {
        if (!d[k]) throw std::runtime_error(std::string("bundle: no key ") + k);
        return d[k];
    }
    double num(const char* k) const { return at(k).as<double>(); }
    int integer(const char* k) const { return at(k).as<int>(); }
    long lng(const char* k) const { return at(k).as<long>(); }
    bool flag(const char* k) const { return at(k).as<bool>(); }
    std::vector<double> vec(const char* k) const {
        std::vector<double> out;
        std::function<void(const YAML::Node&)> flat = [&](const YAML::Node& n) {
            if (n.IsSequence())
                for (const auto& x : n) flat(x);
            else
                out.push_back(n.as<double>());
        };
        flat(at(k));
        return out;
    }
    std::vector<std::vector<int>> ivecs(const char* k) const { return at(k).as<std::vector<std::vector<int>>>(); }
    gn_load::U8Mat u8mat(const char* k) const {
        const YAML::Node n = at(k);
        gn_load::U8Mat m;
        m.rows = static_cast<int>(n.size());
        m.cols = m.rows ? static_cast<int>(n[0].size()) : 0;
        for (const auto& row : n)
            for (const auto& x : row) m.data.push_back(static_cast<uint8_t>(x.as<int>()));
        return m;
    }
    bool has(const char* k) const { return d[k] && !d[k].IsNull(); }
    YamlAcc sub(const char* k) const { return YamlAcc(at(k)); }
};

// ---------------------------------------------------------------------- the clock ---
class SessionClock {
   public:
    explicit SessionClock(rclcpp::Node& node) : node_(node) {
        sim_ = node.get_parameter_or("use_sim_time", false);
        // On the graph's /clock (a paced simulator): the node clock reads 0 until the first /clock message, so a node that
        // takes a time in its constructor (the sequencer's session start, ...) would take 0. Wait for it here (rclcpp's
        // clock thread receives /clock before the node spins), at most 10 s.
        for (int i = 0; sim_ && i < 1000 && node_.get_clock()->now().nanoseconds() == 0; ++i)
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    double now() const {
        if (driven_) return t_driven_.load();
        if (sim_) return static_cast<double>(node_.get_clock()->now().nanoseconds()) * 1e-9;
        const double m = mono();
        return scale_ == 1.0 ? m : base_ + scale_ * (m - base_);
    }
    void sleep(double seconds) const {
        if (seconds <= 0) return;
        if (sim_) {
            node_.get_clock()->sleep_for(rclcpp::Duration::from_seconds(seconds));
        } else {
            std::this_thread::sleep_for(std::chrono::duration<double>(seconds / scale_));
        }
    }
    bool sim() const { return sim_; }
    // The simulator's paced clock (sim_node time_scale < 1, the gazebo launch's real_time_factor): this clock runs at
    // `s` x CLOCK_MONOTONIC from now on, and the node that owns it publishes it as /clock for the others (use_sim_time).
    // A slow detector then keeps its latency in the graph's time scaled by `s`, the whole graph synchronised.
    void set_scale(double s) {
        if (sim_ || !(s > 0.0)) throw std::runtime_error("SessionClock::set_scale: a positive scale, on a node without use_sim_time");
        base_ = mono();
        scale_ = s;
    }
    double scale() const { return scale_; }
    // The lockstep simulator (sim_node lockstep:=true): this clock reads `t` until the next drive, the plant's time,
    // which its owner publishes as /clock. Time stops when the plant does, for the whole graph.
    void drive(double t) {
        if (sim_) throw std::runtime_error("SessionClock::drive: on a node without use_sim_time");
        t_driven_ = t;
        driven_ = true;
    }

   private:
    static double mono() {
        timespec ts;
        clock_gettime(CLOCK_MONOTONIC, &ts);
        return static_cast<double>(ts.tv_sec) + static_cast<double>(ts.tv_nsec) * 1e-9;
    }
    rclcpp::Node& node_;
    bool sim_ = false;
    double scale_ = 1.0, base_ = 0.0;
    std::atomic<bool> driven_{false};
    std::atomic<double> t_driven_{0.0};
};

inline builtin_interfaces::msg::Time stamp_of(double t) {
    builtin_interfaces::msg::Time s;
    const double f = std::floor(t);
    s.sec = static_cast<int32_t>(f);
    s.nanosec = static_cast<uint32_t>(std::llround((t - f) * 1e9));
    if (s.nanosec >= 1000000000u) {
        s.sec += 1;
        s.nanosec -= 1000000000u;
    }
    return s;
}
inline double time_of(const builtin_interfaces::msg::Time& s) {
    return static_cast<double>(s.sec) + static_cast<double>(s.nanosec) * 1e-9;
}
inline int64_t ns_of(const builtin_interfaces::msg::Time& s) {
    return static_cast<int64_t>(s.sec) * 1000000000LL + static_cast<int64_t>(s.nanosec);
}
inline std_msgs::msg::Header header(double t, const char* frame = "") {
    std_msgs::msg::Header h;
    h.stamp = stamp_of(t);
    h.frame_id = frame;
    return h;
}

// ------------------------------------------------------------------------- QoS ---
// The design's table: high-rate sensor streams best effort (a late sample is worse than a lost
// one); commands and states reliable, the newest only; the events reliable and kept for a late
// subscriber. `log` is what the diagnostics records use: reliable, deep, so the logger and a bag
// see every one.
inline rclcpp::QoS qos_sensor() { return rclcpp::QoS(rclcpp::KeepLast(50)).best_effort(); }
inline rclcpp::QoS qos_image() { return rclcpp::QoS(rclcpp::KeepLast(1)).best_effort(); }
inline rclcpp::QoS qos_sightings() { return rclcpp::QoS(rclcpp::KeepLast(10)).reliable(); }
inline rclcpp::QoS qos_latest() { return rclcpp::QoS(rclcpp::KeepLast(1)).reliable(); }
inline rclcpp::QoS qos_command() { return rclcpp::QoS(rclcpp::KeepLast(20)).reliable(); }
inline rclcpp::QoS qos_status_latched() { return rclcpp::QoS(rclcpp::KeepLast(1)).reliable().transient_local(); }
inline rclcpp::QoS qos_events() { return rclcpp::QoS(rclcpp::KeepLast(100)).reliable().transient_local(); }
inline rclcpp::QoS qos_log() { return rclcpp::QoS(rclcpp::KeepLast(500)).reliable(); }

// ---------------------------------------------------------- records and events ---
// A record of the flight log in its declared schema, as a LogRecord message.
inline aigp_msgs::msg::LogRecord log_record(const std::string& topic, const std::vector<aigplog::Value>& values, double t) {
    aigp_msgs::msg::LogRecord m;
    m.header = header(t);
    m.topic = topic;
    aigplog::TopicSpec spec = aigplog::declared(topic, values.size());
    m.fields = spec.fields;
    for (const aigplog::Value& v : values) {
        switch (v.index()) {
            case 1:
                m.kinds.push_back(aigp_msgs::msg::LogRecord::KIND_BOOL);
                m.ints.push_back(std::get<bool>(v) ? 1 : 0);
                break;
            case 2:
                m.kinds.push_back(aigp_msgs::msg::LogRecord::KIND_INT);
                m.ints.push_back(std::get<int64_t>(v));
                break;
            case 3:
                m.kinds.push_back(aigp_msgs::msg::LogRecord::KIND_FLOAT);
                m.floats.push_back(std::get<double>(v));
                break;
            default:
                m.kinds.push_back(aigp_msgs::msg::LogRecord::KIND_TEXT);
                m.texts.push_back(v.index() == 4 ? std::get<std::string>(v) : std::string());
        }
    }
    return m;
}

inline std::vector<aigplog::Value> values_of(const aigp_msgs::msg::LogRecord& m) {
    std::vector<aigplog::Value> out;
    size_t fi = 0, ii = 0, ti = 0;
    for (uint8_t k : m.kinds) {
        if (k == aigp_msgs::msg::LogRecord::KIND_FLOAT) out.emplace_back(m.floats[fi++]);
        else if (k == aigp_msgs::msg::LogRecord::KIND_TEXT) out.emplace_back(m.texts[ti++]);
        else if (k == aigp_msgs::msg::LogRecord::KIND_BOOL) out.emplace_back(m.ints[ii++] != 0);
        else out.emplace_back(static_cast<int64_t>(m.ints[ii++]));
    }
    return out;
}

// The events of a node: published on /seq/events (the logger writes events.txt and the console).
class EventPub {
   public:
    EventPub(rclcpp::Node& node, const SessionClock& clock) : clock_(clock) {
        pub_ = node.create_publisher<aigp_msgs::msg::Event>("/seq/events", qos_events());
    }
    void operator()(const std::string& kind, const std::string& detail) const { at(clock_.now(), kind, detail); }
    void at(double t, const std::string& kind, const std::string& detail) const {
        aigp_msgs::msg::Event e;
        e.header = header(t);
        e.kind = kind;
        e.detail = detail;
        pub_->publish(e);
    }

   private:
    const SessionClock& clock_;
    rclcpp::Publisher<aigp_msgs::msg::Event>::SharedPtr pub_;
};

}  // namespace aigp
