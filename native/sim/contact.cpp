// The gates' frames as solids: see contact.hpp.
#include "sim/contact.hpp"

namespace aigp {
namespace sim {

std::string gate_member_touched(const std::vector<Gate>& gates, const GateFrame& frame, const Eigen::Vector3d& p, double r) {
    using Vec3 = Eigen::Vector3d;
    const double wm = (frame.outer - frame.inner) / 2.0, off = frame.inner / 2.0 + wm / 2.0;
    struct Member {
        const char* name;
        Vec3 c, half;
    };
    // in the gate's frame: x along the through-axis, y to the left of travel, z up
    const Member members[4] = {{"top bar", Vec3(0.0, 0.0, off), Vec3(frame.depth / 2, frame.outer / 2, wm / 2)},
                               {"bottom bar", Vec3(0.0, 0.0, -off), Vec3(frame.depth / 2, frame.outer / 2, wm / 2)},
                               {"left post", Vec3(0.0, off, 0.0), Vec3(frame.depth / 2, wm / 2, frame.inner / 2)},
                               {"right post", Vec3(0.0, -off, 0.0), Vec3(frame.depth / 2, wm / 2, frame.inner / 2)}};
    const Vec3 up(0.0, 0.0, -1.0);
    for (const Gate& g : gates) {
        const Vec3 rel = p - g.p;
        if (rel.norm() > frame.outer + r) continue;
        const Vec3 axis = Vec3(g.axis.x(), g.axis.y(), 0.0).normalized();
        const Vec3 left = up.cross(axis);
        const Vec3 loc(rel.dot(axis), rel.dot(left), rel.dot(up));
        for (const Member& m : members) {
            const Vec3 gap = ((loc - m.c).cwiseAbs() - m.half).cwiseMax(0.0);
            if (gap.norm() < r) return "gate " + g.label + " " + m.name;
        }
    }
    return "";
}

}  // namespace sim
}  // namespace aigp
