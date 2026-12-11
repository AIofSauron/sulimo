// fc_topics.hpp -- the FC's replies as the graph's /fc/* topics: fc_link_node's, and sim_node's when it is
// the link to a lockstep SITL (fc:=betaflight lockstep:=true). Each reply is stamped `t`, when it arrived.
#pragma once

#include <map>
#include <string>
#include <vector>

#include "aigp_msgs/msg/fc_altitude.hpp"
#include "aigp_msgs/msg/fc_attitude.hpp"
#include "aigp_msgs/msg/fc_battery.hpp"
#include "aigp_msgs/msg/fc_rc.hpp"
#include "aigp_msgs/msg/fc_status.hpp"
#include "aigp_msgs/msg/imu_sample.hpp"
#include "aigp_nodes/common.hpp"
#include "fc_link/fc_link_core.hpp"

namespace aigp {

// Poller.CMDS: the streams, in order, and their MSP commands
inline const char* const FC_STREAMS[] = {"imu", "attitude", "altitude", "status", "rc", "battery"};
inline const int FC_STREAM_CMDS[] = {fc_link::MSP_RAW_IMU, fc_link::MSP_ATTITUDE, fc_link::MSP_ALTITUDE,
                                     fc_link::MSP_STATUS,  fc_link::MSP_RC,       fc_link::MSP_ANALOG};

struct FcTopics {
    rclcpp::Publisher<aigp_msgs::msg::ImuSample>::SharedPtr imu;
    rclcpp::Publisher<aigp_msgs::msg::FcAttitude>::SharedPtr att;
    rclcpp::Publisher<aigp_msgs::msg::FcAltitude>::SharedPtr alt;
    rclcpp::Publisher<aigp_msgs::msg::FcStatus>::SharedPtr status;
    rclcpp::Publisher<aigp_msgs::msg::FcRc>::SharedPtr rc;
    rclcpp::Publisher<aigp_msgs::msg::FcBattery>::SharedPtr bat;
    std::vector<std::string> boxes;              // the mode names in flight_mode_flags bit order (MSP_BOXIDS)
    int arm_bit = 0;

    explicit FcTopics(rclcpp::Node& n)
        : imu(n.create_publisher<aigp_msgs::msg::ImuSample>("/fc/imu", qos_sensor())),
          att(n.create_publisher<aigp_msgs::msg::FcAttitude>("/fc/attitude", qos_sensor())),
          alt(n.create_publisher<aigp_msgs::msg::FcAltitude>("/fc/altitude", qos_latest())),
          status(n.create_publisher<aigp_msgs::msg::FcStatus>("/fc/status", qos_latest())),
          rc(n.create_publisher<aigp_msgs::msg::FcRc>("/fc/rc", qos_latest())),
          bat(n.create_publisher<aigp_msgs::msg::FcBattery>("/fc/battery", qos_latest())) {}

    // MSP_BOXIDS' answer: the names, and the ARM box's bit (SerialLink::arm_bit: 0 when there is none)
    void set_boxes(const fc_link::Bytes& ids, const std::map<int, std::string>& names) {
        boxes.clear();
        arm_bit = 0;
        for (size_t k = 0; k < ids.size(); ++k) {
            auto it = names.find(ids[k]);
            boxes.push_back(it == names.end() ? "BOX" + std::to_string(ids[k]) : it->second);
            if (ids[k] == 0 && arm_bit == 0) arm_bit = static_cast<int>(k);
        }
    }

    void publish(const std::string& name, const fc_link::Bytes& payload, double t, double t_sent) {
        namespace msg = aigp_msgs::msg;
        if (name == "imu") {
            const fc_link::ImuSample s = fc_link::decode_imu(payload);
            msg::ImuSample m;
            m.header = header(t, FRAME_BODY);
            m.t_sent = t_sent;
            m.acc_counts = s.acc;
            m.gyro_counts = s.gyro;
            imu->publish(m);
        } else if (name == "attitude") {
            const fc_link::FcAttitude a = fc_link::decode_attitude(payload);
            msg::FcAttitude m;
            m.header = header(t, FRAME_BODY);
            m.roll_deg = a.roll_deg;
            m.pitch_deg = a.pitch_deg;
            m.yaw_deg = a.yaw_deg;
            att->publish(m);
        } else if (name == "altitude") {
            const fc_link::FcAltitude a = fc_link::decode_altitude(payload);
            msg::FcAltitude m;
            m.header = header(t);
            m.alt_m = a.alt_m;
            m.vario_mps = a.vario_mps;
            alt->publish(m);
        } else if (name == "status") {
            const fc_link::FcStatus s = fc_link::decode_status(payload, arm_bit);
            msg::FcStatus m;
            m.header = header(t);
            m.armed = s.armed;
            m.mode_flags = s.flight_mode_flags;
            m.arming_disable_flags = s.has_arming_disable ? s.arming_disable_flags : 0;
            m.sensor_flags = s.sensor_flags;
            m.pid_profile = s.pid_profile;
            for (size_t i = 0; i < boxes.size() && i < 32; ++i)
                if (s.flight_mode_flags & (1u << i)) m.modes_active.push_back(boxes[i]);
            if (s.has_arming_disable) m.arming_disable_reasons = fc_link::decode_arming_flags(s.arming_disable_flags);
            status->publish(m);
        } else if (name == "rc") {
            msg::FcRc m;
            m.header = header(t);
            m.channels = fc_link::decode_rc(payload);
            rc->publish(m);
        } else if (name == "battery") {
            const fc_link::FcBattery b = fc_link::decode_battery(payload);
            msg::FcBattery m;
            m.header = header(t);
            m.voltage_v = b.voltage_v;
            m.amps = b.amps;
            m.mah = b.mah;
            bat->publish(m);
        }
    }
};

}  // namespace aigp
