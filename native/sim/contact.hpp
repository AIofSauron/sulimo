// The gates' frames as solids (docs/architecture/simulator.md §3.6): four members round each
// opening, as tools/ros2/gazebo_world.py draws them; a sphere of the prop circle touching one is a
// strike. Shared by the quadcopter plants.
#pragma once

#include <string>
#include <vector>

#include <Eigen/Dense>

namespace aigp {
namespace sim {

// One gate: its opening's centre and through-axis (NED, as the map), and the frame's size.
struct Gate {
    std::string label;
    Eigen::Vector3d p, axis;             // the axis is used horizontal and normalised
};
struct GateFrame {
    double outer = 2.69875, inner = 1.4986, depth = 0.10;
};

// "gate <label> <member>" for the first member the sphere (centre `p` NED, radius `r`) touches,
// "" when it touches none
std::string gate_member_touched(const std::vector<Gate>& gates, const GateFrame& frame, const Eigen::Vector3d& p, double r);

}  // namespace sim
}  // namespace aigp
