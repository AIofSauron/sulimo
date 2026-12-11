// frame_driver_load.hpp -- gv2::DriverConfig from a dictionary of resolved values: the `detector`
// dict tools/ros2/vision_cfg.py builds from the Python modules (the dicts the flown bindings are
// handed, side by side). A template over the accessor (native/detector/config_load.hpp says what
// one is), so the pybind binding and the ROS detector node read the one dict the one way.
#pragma once

#include <stdexcept>
#include <string>
#include <vector>

#include "config_load_v2.hpp"
#include "frame_driver.hpp"
#include "stack_rigid_load.hpp"

namespace gv2_load {

template <class A>
V2CoreConfig core_config_from(const A& a) {     // gate_v2_native.config(K, dist, w, h, ...)
    V2CoreConfig c;
    const std::vector<double> K = a.vec("K");
    if (K.size() != 9) throw std::invalid_argument("v2 core: K is 3x3");
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) c.K(i, j) = K[static_cast<size_t>(3 * i + j)];
    if (a.has("dist")) {
        std::vector<double> d = a.vec("dist");
        c.dist = cv::Mat(1, static_cast<int>(d.size()), CV_64F, d.data()).clone();
    }
    c.mask = mask_config_from(a.sub("mask"));
    c.segment = segment_config_from(a.sub("segment"));
    c.corners = corner_config_from(a.sub("corners"));
    c.verdict = verdict_config_from(a.sub("verdict"));
    c.localize = localize_config_from(a.sub("localize"));
    c.speed = with_threads(speed_config_from(a), a);
    return c;
}

// pose_cov.hpp's Config from the `pose_cov` dictionary (tools/ros2/vision_cfg.py / pose_uncertainty.native_config): the camera
// and gate geometry, and one sub-dictionary per corner-noise kind ("classical", "v2", "net": the model's numbers; "partial")
template <class M>
void noise_model_from(const M& a, pc::NoiseModel& m) {
    m.net = a.flag("net");
    m.floor_px = a.num("floor_px");
    m.size_frac = a.num("size_frac");
    m.common_mode_px = a.num("common_mode_px");
    m.inner_scale = a.num("inner_scale");
    m.resid_gain = a.num("resid_gain");
    m.blur_gain = a.has("blur_gain") ? a.num("blur_gain") : 0.0;
    m.inner_only_scale = a.has("inner_only_scale") ? a.num("inner_only_scale") : 1.0;
    m.conf_gain_px = a.has("conf_gain_px") ? a.num("conf_gain_px") : 0.0;
    m.conf_missing = a.has("conf_missing") ? a.num("conf_missing") : 0.5;
}

template <class A>
pc::Config pose_cov_config_from(const A& a) {
    pc::Config c;
    const std::vector<double> K = a.vec("K");
    if (K.size() != 9) throw std::invalid_argument("pose_cov: K is 3x3");
    for (int i = 0; i < 3; i++)
        for (int j = 0; j < 3; j++) c.K(i, j) = K[static_cast<size_t>(3 * i + j)];
    if (a.has("dist")) {
        std::vector<double> d = a.vec("dist");
        c.dist = cv::Mat(1, static_cast<int>(d.size()), CV_64F, d.data()).clone();
    }
    c.tilt_rad = a.num("tilt_rad");
    const std::vector<double> off = a.vec("offset_body_m");
    if (off.size() != 3) throw std::invalid_argument("pose_cov: offset_body_m is 3 numbers");
    for (int i = 0; i < 3; i++) c.offset[i] = off[static_cast<size_t>(i)];
    c.frame_scale = a.num("frame_scale");
    c.outer_half_m = a.num("outer_half_m");
    c.inner_half_m = a.num("inner_half_m");
    c.birge_prior_dof = a.num("birge_prior_dof");
    c.min_corners = a.integer("min_corners");
    c.max_gap_frac = a.num("max_gap_frac");
    for (const char* k : {"classical", "v2", "net"}) {
        if (!a.has(k)) continue;
        pc::NoiseModel m;
        noise_model_from(a.sub(k), m);
        (std::string(k) == "classical" ? c.classical : std::string(k) == "v2" ? c.v2 : c.net) = m;
    }
    if (a.has("bearing")) {
        pc::BearingModel b;
        b.near_sigma_m = a.sub("bearing").num("near_sigma_m");
        b.range_frac = a.sub("bearing").num("range_frac");
        b.along_sigma_m = a.sub("bearing").num("along_sigma_m");
        c.bearing = b;
    }
    if (a.has("partial")) {
        pc::PartialModel p;
        p.across_px = a.sub("partial").num("across_px");
        p.bias_frac = a.sub("partial").num("bias_frac");
        p.normal_sigma_deg = a.sub("partial").num("normal_sigma_deg");
        c.partial = p;
    }
    return c;
}

template <class A>
DriverConfig driver_config_from(const A& a) {
    DriverConfig c;
    c.detect = core_config_from(a.sub("detect"));
    c.judge = core_config_from(a.sub("judge"));
    c.filter = core_config_from(a.sub("filter"));
    c.judge_shares_detect = a.flag("judge_shares_detect");
    c.publish = publish_config_from(a.sub("publish"));
    c.frame = frame_config_from(a.sub("frame"));
    c.classical = gn_load::config_from(a.sub("classical"));
    c.inst = gn_load::inst_from(a.vec("inst"));
    c.v2_observe_budget_ms = a.num("v2_observe_budget_ms");
    c.gpu = a.flag("gpu");
    // DET_RS_CORRECT / DET_RS_READOUT_MS (vision_cfg.build); a bundle made before them has neither
    if (a.has("rs_correct")) c.rs_correct = a.flag("rs_correct");
    if (a.has("rs_readout_s")) c.rs_readout_s = a.num("rs_readout_s");
    // DET_V3_STACKED_RIGID (stack_rigid_load.hpp); a bundle made before it has none, and the stage stays off
    if (a.has("stack_rigid")) c.stack = stack_stage_from(a.sub("stack_rigid"));
    if (a.has("pose_cov")) c.pose_cov = pose_cov_config_from(a.sub("pose_cov"));
    return c;
}

}  // namespace gv2_load
