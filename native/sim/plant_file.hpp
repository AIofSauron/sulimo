// A plant file (tools/ros2/plant/<drone>_plant.yaml): the first-principles plant's parameters, and its
// sensors', as flat `key: value  # source; range` lines (docs/architecture/simulator.md §6 gives each
// its source and range). A sensor's per-axis value is `x, y, z` (body FRD). A key not named keeps its
// default; an unknown key is an error, so a misspelling never passes silently. Plain YAML, read
// without a YAML library (the lockstep tools have none).
#pragma once

#include <string>
#include <vector>

#include "sim/plant.hpp"
#include "sim/sensors/imu.hpp"

namespace aigp {
namespace sim {

// what the sensors add (native/sim/sensors/imu.hpp), and the FC's current meter against the truth
struct SensorParams {
    ImuParams imu;
    MspGyroParams msp_gyro;    // the MSP link's gyro errors (imu.hpp); off unless the file has the keys
    double current_scale = 1.0;
};

// the plant's keys, in the order the file lists them
const std::vector<std::string>& plant_file_keys();
// the value of `key` in `p`, and setting it (false: no such key)
bool plant_param(const PlantParams& p, const std::string& key, double& value);
bool set_plant_param(PlantParams& p, const std::string& key, double value);
// read `path` over `p` (and its sensor keys over `sensors`; without it they are not read, but still
// known); false with `err` set on an unknown key or an unreadable value
bool read_plant_file(const std::string& path, PlantParams& p, std::string& err, SensorParams* sensors = nullptr);

}  // namespace sim
}  // namespace aigp
