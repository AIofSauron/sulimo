// topics.hpp -- every topic of the flight log, declared once (hard spot 6 of the design,
// docs/architecture/cpp-port-and-ros2.md): the name, the fields in order and each field's kind.
// Until stage 5 a topic's schema was whatever the first pub(...) call happened to pass. These
// are the schemas the stack that flew 0185 wrote (its flight.aigplog and the regression
// baseline's runs), read back from the files; onboard/test_log_native.py holds the table to them.
//
// Kinds: f float64, i int64, t text, b bool. `fc_rc` has one int64 field per channel the FC
// reports (fn0..fnN-1): its width is the FC's, so it is declared by rule, not by list.
//
// Used by: the C++ nodes (they publish through the table), the Python face
// (seqlib/native_log.declared_topics returns it), the ROS messages (ros2_ws/src/
// aigp_msgs follow the same fields) and the bag-to-CSV exporter.
#pragma once

#include <string>
#include <vector>

#include "topic_log.hpp"

namespace aigplog {

struct TopicDecl {
    const char* name;
    const char* spec;        // "field:k field:k ..."
};

inline const std::vector<TopicDecl>& declared_topics() {
    static const std::vector<TopicDecl> T = {
        {"event", "kind:t detail:t"},
        {"fc_imu", "t_sent:f ax:i ay:i az:i gx:i gy:i gz:i"},
        {"fc_attitude", "roll_deg:f pitch_deg:f yaw_deg:f"},
        {"fc_altitude", "alt_m:f vario_mps:f"},
        {"fc_status", "armed:i mode_flags:i arming_disable_flags:i"},
        {"fc_battery", "voltage_v:f amps:f mah:i"},
        {"camera_frame", "frame:i pts_ns:i t_handoff_s:f dt_ms:f latency_ms:f"},
        {"est", "px:f py:f pz:f vx:f vy:f vz:f roll_deg:f pitch_deg:f yaw_deg:f sig_p:f at_rest:i armed:i sig_v:f "
                "ab_x:f ab_y:f ab_z:f wb_x_dps:f wb_y_dps:f wb_z_dps:f"},
        {"cmd", "phase:t stick_r:f stick_p:f stick_y:f throttle:f streaming:i override:i z_ref_up:f z_up:f vz_up:f "
                "px:f py:f pz:f sig_p:f tilt_deg:f armed:i u_hover:f v_bat:f"},
        {"alt", "z_ref_up:f z_up:f vz_ref_up:f vz_up:f alt_i:f i_active:i lifted:i u_min:f u_max:f throttle:f "
                "baro_raw_m:f"},
        {"hover", "wr_cmd:f wp_cmd:f wy_cmd:f wr_raw:f wp_raw:f wy_raw:f wr_meas:f wp_meas:f wy_meas:f roll_ref:f "
                  "pitch_ref:f yaw_ref:f roll:f pitch:f yaw:f a_n:f a_e:f err_n:f err_e:f alt_int:f tilt_deg:f "
                  "p_ref_n:f p_ref_e:f v_ref_n:f v_ref_e:f circle_cross:f circle_progress:f"},
        {"course", "s:f closest:f v_cmd:f cross_track:f remaining:f x_d_n:f x_d_e:f x_d_d:f a_cmd_n:f a_cmd_e:f "
                   "a_cmd_d:f thrust:f wr_cmd:f wp_cmd:f wy_cmd:f roll_des:f pitch_des:f yaw_ref:f roll:f pitch:f "
                   "yaw:f done:i crossing:i lap:i finished:i overshoot_m:f confidence:t a_int_n:f a_int_e:f "
                   "a_int_d:f hold:i"},
        {"mapgate", "t_cap:f status:t gate:t accepted:i bearing:i method:t range_m:f az_deg:f el_deg:f reproj_px:f "
                    "nis:f nis_f:f deweight:f sig_h:f n_hyp:i reloc:i det_ms:f offer_ms:f nx:f ny:f nz:f"},
        // --gate-detector learned only (flight_client/gate_net.py NETDET_FIELDS), one record per frame
        {"netdet", "t_cap:f frame:i used:t n_raw:i n_inst:i n_corners:i n_pose:i n_net_pub:i n_pub:i top_score:f "
                   "net_ms:f pose_ms:f fallback_ms:f engine:t"},
        {"assoc", "n_offered:i n_accepted:i n_bearing:i n_reloc:i lost_s:f sig_h:f n_hyp:i det_frames:i det_ms:f"},
        {"gate", "t_cap:f result:t accepted:i reason:t method:t stage:t height:i range_m:f az_deg:f el_deg:f nx:f "
                 "ny:f nz:f reproj_px:f nis_lm:f acc_lm:i nis_n:f acc_n:i rewound_ms:f det_ms:f"},
        {"anchor", "mode:t latched:i age_s:f height_age_s:f n_offered:i n_fused:i n_rejected:i n_partial:i "
                   "n_partial_lr:i p_L_n:f p_L_e:f p_L_d:f n_L_n:f n_L_e:f det_frames:i det_ms:f"},
        {"gatehold", "sub:t mode:t latched:i age_s:f p_ref_n:f p_ref_e:f p_ref_d:f yaw_ref:f err_n:f err_e:f "
                     "wr_cmd:f wp_cmd:f wy_cmd:f roll:f pitch:f yaw:f tilt_deg:f n_fused:i n_rejected:i land:i "
                     "settled:i hold_err:f blind_left_s:f"},
    };
    return T;
}

inline uint8_t kind_of_letter(char c) {
    switch (c) {
        case 'f': return K_FLOAT64;
        case 'i': return K_INT64;
        case 't': return K_TEXT;
        case 'b': return K_BOOL;
    }
    return K_NONE;
}

// the declaration as a spec (id 0); for fc_rc, `n_fields` channels. An undeclared name: empty fields.
inline TopicSpec declared(const std::string& name, size_t n_fields = 0) {
    TopicSpec s;
    s.name = name;
    if (name == "fc_rc") {
        for (size_t k = 0; k < n_fields; ++k) {
            s.fields.push_back("fn" + std::to_string(k));
            s.kinds.push_back(K_INT64);
        }
        return s;
    }
    for (const TopicDecl& d : declared_topics()) {
        if (name != d.name) continue;
        std::string spec = d.spec;
        size_t a = 0;
        while (a < spec.size()) {
            size_t b = spec.find(' ', a);
            if (b == std::string::npos) b = spec.size();
            size_t colon = spec.rfind(':', b);
            s.fields.push_back(spec.substr(a, colon - a));
            s.kinds.push_back(kind_of_letter(spec[colon + 1]));
            a = b + 1;
        }
        break;
    }
    return s;
}

}  // namespace aigplog
