// stack_rigid_load.hpp -- stack::StageConfig from a dictionary of resolved values (the accessor idiom of
// native/detector/config_load.hpp): the `stack_rigid` dict tools/ros2/vision_cfg.py and gate_nine_stage.stage_dict
// build from the Python parameters, so the pybind binding and the ROS detector node read it one way.
#pragma once

#include <stdexcept>
#include <vector>

#include "stack_rigid.hpp"

namespace gv2_load {

template <class A>
gv2::stack::Config stack_solver_from(const A& a) {
    gv2::stack::Config c;
    c.sigma_quad = a.num("sigma_quad");
    c.sigma_line = a.num("sigma_line");
    c.sigma_net = a.num("sigma_net");
    c.sigma_other = a.num("sigma_other");
    c.unconfirmed_scale = a.num("unconfirmed_scale");
    c.huber_px = a.num("huber_px");
    c.outlier_sigma = a.num("outlier_sigma");
    c.max_drop = a.integer("max_drop");
    c.min_distinct = a.integer("min_distinct");
    c.min_per_set = a.integer("min_per_set");
    c.iters = a.integer("iters");
    c.max_rms_px = a.num("max_rms_px");
    c.max_max_px = a.num("max_max_px");
    c.max_range_sigma_frac = a.num("max_range_sigma_frac");
    c.tilt_max = a.num("tilt_max");
    c.up_cos_min = a.num("up_cos_min");
    c.ambiguity_ratio = a.num("ambiguity_ratio");
    c.x_overlap_min = a.num("x_overlap_min");
    c.dedup_px = a.num("dedup_px");
    c.max_sets = a.integer("max_sets");
    c.pair_iou_max = a.num("pair_iou_max");
    const std::vector<double> gf = a.vec("gate_px_fixed"), gr = a.vec("gate_frac");
    if (gf.size() != 3 || gr.size() != 3) throw std::invalid_argument("stack_rigid: gate_px_fixed and gate_frac are three numbers");
    for (int i = 0; i < 3; i++) {
        c.gate_px_fixed[i] = gf[static_cast<size_t>(i)];
        c.gate_frac[i] = gr[static_cast<size_t>(i)];
    }
    return c;
}

template <class A>
gv2::stack::StageConfig stack_stage_from(const A& a) {
    gv2::stack::StageConfig c;
    c.enabled = a.flag("enabled");
    c.suppress = a.flag("suppress");
    c.solver = stack_solver_from(a.sub("solver"));
    return c;
}

}  // namespace gv2_load
