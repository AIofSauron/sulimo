// A plant file: see plant_file.hpp.
#include "sim/plant_file.hpp"

#include <cstdlib>
#include <fstream>
#include <functional>
#include <map>

namespace aigp {
namespace sim {

namespace {

// each key, and the field it names
using Field = std::function<double&(PlantParams&)>;
const std::vector<std::pair<std::string, Field>>& fields() {
    static const std::vector<std::pair<std::string, Field>> f = {
        {"mass_kg", [](PlantParams& p) -> double& { return p.body.mass_kg; }},
        {"ixx", [](PlantParams& p) -> double& { return p.body.inertia(0, 0); }},
        {"iyy", [](PlantParams& p) -> double& { return p.body.inertia(1, 1); }},
        {"izz", [](PlantParams& p) -> double& { return p.body.inertia(2, 2); }},
        {"arm_m", [](PlantParams& p) -> double& { return p.arm_m; }},
        {"rotor_above_cg_m", [](PlantParams& p) -> double& { return p.rotor_above_cg_m; }},
        {"prop_diameter_m", [](PlantParams& p) -> double& { return p.prop.diameter_m; }},
        {"ct0", [](PlantParams& p) -> double& { return p.prop.ct0; }},
        {"cp0", [](PlantParams& p) -> double& { return p.prop.cp0; }},
        {"kv_rpm_per_v", [](PlantParams& p) -> double& { return p.motor.kv_rpm_per_v; }},
        {"winding_r_ohm", [](PlantParams& p) -> double& { return p.motor.r_ohm; }},
        {"no_load_a", [](PlantParams& p) -> double& { return p.motor.i0_a; }},
        {"rotor_inertia", [](PlantParams& p) -> double& { return p.motor.j_rotor; }},
        {"esc_eff", [](PlantParams& p) -> double& { return p.motor.esc_eff; }},
        {"drag_dx", [](PlantParams& p) -> double& { return p.aero.d_x; }},
        {"drag_dy", [](PlantParams& p) -> double& { return p.aero.d_y; }},
        {"drag_dz", [](PlantParams& p) -> double& { return p.aero.d_z; }},
        {"k_h", [](PlantParams& p) -> double& { return p.aero.k_h; }},
        {"body_cda_m2", [](PlantParams& p) -> double& { return p.aero.body_cda_m2; }},
        {"ground_kb", [](PlantParams& p) -> double& { return p.aero.ground_kb; }},
        {"capacity_ah", [](PlantParams& p) -> double& { return p.pack.capacity_ah; }},
        {"cell_v_rest", [](PlantParams& p) -> double& { return p.pack.cell_v_rest; }},
        {"pack_r0_ohm", [](PlantParams& p) -> double& { return p.pack.r0_ohm; }},
        {"pack_r1_ohm", [](PlantParams& p) -> double& { return p.pack.r1_ohm; }},
        {"pack_tau1_s", [](PlantParams& p) -> double& { return p.pack.tau1_s; }},
        {"avionics_a", [](PlantParams& p) -> double& { return p.avionics_a; }},
        {"air_density", [](PlantParams& p) -> double& { return p.rho; }},
        {"rotor_height_on_pad_m", [](PlantParams& p) -> double& { return p.rotor_height_on_pad_m; }},
        {"strike_radius_m", [](PlantParams& p) -> double& { return p.strike_radius_m; }},
    };
    return f;
}

// the sensors' keys: per-axis vectors, and the current meter's scale
using VecField = std::function<Eigen::Vector3d&(SensorParams&)>;
const std::vector<std::pair<std::string, VecField>>& vec_fields() {
    static const std::vector<std::pair<std::string, VecField>> f = {
        {"imu_gyro_noise_dps", [](SensorParams& s) -> Eigen::Vector3d& { return s.imu.gyro_noise_dps; }},
        {"imu_acc_noise_mss", [](SensorParams& s) -> Eigen::Vector3d& { return s.imu.acc_noise_mss; }},
        {"imu_gyro_bias_walk_dps", [](SensorParams& s) -> Eigen::Vector3d& { return s.imu.gyro_bias_walk_dps; }},
        {"imu_acc_bias_walk_mss", [](SensorParams& s) -> Eigen::Vector3d& { return s.imu.acc_bias_walk_mss; }},
        {"imu_vib_acc_1x_mss", [](SensorParams& s) -> Eigen::Vector3d& { return s.imu.vib_acc_1x_mss; }},
        {"imu_vib_acc_3x_mss", [](SensorParams& s) -> Eigen::Vector3d& { return s.imu.vib_acc_3x_mss; }},
        {"imu_vib_gyro_1x_dps", [](SensorParams& s) -> Eigen::Vector3d& { return s.imu.vib_gyro_1x_dps; }},
        {"imu_vib_gyro_3x_dps", [](SensorParams& s) -> Eigen::Vector3d& { return s.imu.vib_gyro_3x_dps; }},
        {"imu_msp_gyro_flight_noise_dps", [](SensorParams& s) -> Eigen::Vector3d& { return s.msp_gyro.flight_noise_dps; }},
        {"imu_msp_gyro_scale_err_max", [](SensorParams& s) -> Eigen::Vector3d& { return s.msp_gyro.scale_err_max; }},
        {"imu_msp_gyro_bias0_sigma_dps", [](SensorParams& s) -> Eigen::Vector3d& { return s.msp_gyro.bias0_sigma_dps; }},
        {"imu_msp_gyro_bias_walk_dps", [](SensorParams& s) -> Eigen::Vector3d& { return s.msp_gyro.bias_walk_dps; }},
        {"imu_msp_gyro_bias_walk_flight_dps", [](SensorParams& s) -> Eigen::Vector3d& { return s.msp_gyro.bias_walk_flight_dps; }},
        {"imu_msp_pad_gyro_floor_dps", [](SensorParams& s) -> Eigen::Vector3d& { return s.msp_gyro.pad_gyro_floor_dps; }},
        {"imu_msp_pad_gyro_slope_dps", [](SensorParams& s) -> Eigen::Vector3d& { return s.msp_gyro.pad_gyro_slope_dps; }},
        {"imu_msp_pad_acc_floor_mss", [](SensorParams& s) -> Eigen::Vector3d& { return s.msp_gyro.pad_acc_floor_mss; }},
        {"imu_msp_pad_acc_slope_mss", [](SensorParams& s) -> Eigen::Vector3d& { return s.msp_gyro.pad_acc_slope_mss; }},
    };
    return f;
}

std::string trim(const std::string& s) {
    const size_t a = s.find_first_not_of(" \t\r"), b = s.find_last_not_of(" \t\r");
    return a == std::string::npos ? "" : s.substr(a, b - a + 1);
}

}  // namespace

const std::vector<std::string>& plant_file_keys() {
    static const std::vector<std::string> k = [] {
        std::vector<std::string> v;
        for (const auto& f : fields()) v.push_back(f.first);
        return v;
    }();
    return k;
}

bool plant_param(const PlantParams& p, const std::string& key, double& value) {
    for (const auto& f : fields())
        if (f.first == key) {
            PlantParams q = p;
            value = f.second(q);
            return true;
        }
    return false;
}

bool set_plant_param(PlantParams& p, const std::string& key, double value) {
    for (const auto& f : fields())
        if (f.first == key) {
            f.second(p) = value;
            return true;
        }
    return false;
}

bool read_plant_file(const std::string& path, PlantParams& p, std::string& err, SensorParams* sensors) {
    SensorParams ignored;
    SensorParams& sp = sensors ? *sensors : ignored;
    std::ifstream in(path);
    if (!in) {
        err = "cannot read " + path;
        return false;
    }
    std::string line;
    for (int n = 1; std::getline(in, line); ++n) {
        const size_t hash = line.find('#');
        const std::string body = trim(hash == std::string::npos ? line : line.substr(0, hash));
        if (body.empty()) continue;
        const size_t colon = body.find(':');
        if (colon == std::string::npos) {
            err = path + ":" + std::to_string(n) + ": not `key: value`";
            return false;
        }
        const std::string key = trim(body.substr(0, colon)), val = trim(body.substr(colon + 1));
        bool vector_key = false;
        for (const auto& f : vec_fields()) {
            if (f.first != key) continue;
            vector_key = true;
            Eigen::Vector3d v;
            const char* q = val.c_str();
            for (int k = 0; k < 3; ++k) {
                char* e = nullptr;
                v(k) = std::strtod(q, &e);
                if (e == q) {
                    err = path + ":" + std::to_string(n) + ": " + key + " is not `x, y, z`";
                    return false;
                }
                q = e;
                while (*q == ' ' || *q == ',') ++q;
            }
            f.second(sp) = v;
        }
        if (vector_key) continue;
        if (key == "current_meter_scale" || key == "imu_aaf_hz") {
            char* e = nullptr;
            const double x = std::strtod(val.c_str(), &e);
            if (val.empty() || e != val.c_str() + val.size()) {
                err = path + ":" + std::to_string(n) + ": " + key + " is not a number";
                return false;
            }
            (key == "current_meter_scale" ? sp.current_scale : sp.imu.aaf_hz) = x;
            continue;
        }
        char* end = nullptr;
        const double x = std::strtod(val.c_str(), &end);
        if (val.empty() || end != val.c_str() + val.size()) {
            err = path + ":" + std::to_string(n) + ": " + key + " is not a number";
            return false;
        }
        if (!set_plant_param(p, key, x)) {
            err = path + ":" + std::to_string(n) + ": no such key " + key;
            return false;
        }
    }
    return true;
}

}  // namespace sim
}  // namespace aigp
